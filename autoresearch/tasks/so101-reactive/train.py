"""Train a reactive SO-101 policy with FastTD3 within the time budget, and save it for eval.py. Editable.

FastTD3 (Seo et al. 2025, arXiv 2505.22642; github.com/younggyoseo/FastTD3), following its reference code: a
deterministic tanh actor explored with Gaussian noise whose scale is drawn per world (and redrawn each episode), a
replay buffer on the GPU, large batches, several critic updates per environment step with a delayed actor update,
n-step returns, twin distributional (C51) critics with clipped double Q, no target actor, AdamW, mixed precision.
The critics see the "critic" observation (asymmetric); the actor sees "policy" only.

Where this differs from the reference code, and why:
- The environment returns the next episode's first observation when an episode ends, not the last one of the old
  episode. A terminated transition needs no next observation. A time-out bootstraps from the observation before its
  last step instead (the same approximation the PPO baseline made).
- The buffer stores no next observations: the next observation is the next entry of the same world, and sampled
  windows never reach the write position.
- Stored actions are clamped to the action bounds, as the environment applies them.
- Delta actions: the actor's output moves the joint targets, target = previous target + `delta_scale` * output (the
  previous target is in the observation). With absolute targets, one step's action barely changes the outcome (the
  next step's replaces it), so the critic's gradient with respect to the action was mostly error and the actor
  parked the arm at its joint limits. The critic and the buffer see the actor's output, not the target.

Contract with eval.py: write `$AR_OUT_DIR/policy.pt`, and define `load_policy(path, device)` returning an object with
`act(observation)` (the "policy" observation, [n, 54] -> actions [n, 6]) and `reset(env_ids)`. Train within
`$AR_TIME_BUDGET` seconds of training-loop time; the harness kills the step at the task's timeout.
"""

from __future__ import annotations

import os
import time
from dataclasses import asdict, dataclass

import env as task_env
import torch
import torch.nn.functional as F
from torch import Tensor, nn

SCENARIO_NAMES = ("roll", "tip", "wobble", "still")
# The previous joint targets within the "policy" observation (after joint positions and velocities).
PREVIOUS_ACTION = slice(2 * task_env.ACTION_DIM, 3 * task_env.ACTION_DIM)
GRIPPER_POSITION = slice(3 * task_env.ACTION_DIM, 3 * task_env.ACTION_DIM + 3)
# The exact object state opens the privileged part of the critic observation: position, velocity, angular velocity,
# z and x axes.
EXACT_OBJECT_STATE = 15
QUIET_NOISE = 0.02  # worlds exploring with less noise than this show how the actor itself is doing


def joint_targets(observation: Tensor, delta: Tensor, delta_scale: float) -> Tensor:
    return (observation[:, PREVIOUS_ACTION] + delta_scale * delta).clamp(-1.0, 1.0)


@dataclass
class Config:
    num_envs: int = 16384  # the simulator steps 4x the worlds in ~2.5x the time
    buffer_steps: int = 1024  # per world
    batch_size: int = 32768
    learning_starts: int = 10  # environment steps before the first update
    updates_per_step: int = 4
    policy_frequency: int = 2  # critic updates per actor update
    n_steps: int = 3
    gamma: float = 0.99
    tau: float = 0.1
    policy_noise: float = 0.001  # target policy smoothing
    noise_clip: float = 0.5
    std_min: float = 0.001  # exploration noise scale, drawn per world from U(std_min, std_max)
    std_max: float = 0.2
    delta_scale: float = 0.2  # joint target change per step for an actor output of 1 (targets span [-1, 1])
    num_atoms: int = 151
    v_min: float = -50.0
    v_max: float = 100.0
    critic_hidden: int = 1024  # layers of this width, a half and a quarter of it
    actor_hidden: int = 512
    actor_init_scale: float = 0.01
    actor_lr: float = 3e-4
    critic_lr: float = 3e-4
    weight_decay: float = 0.1
    clipped_double_q: bool = True
    # Not in the reference: the actor loss adds this times the mean squared output (the joint targets' change). An
    # untrained critic's gradient otherwise runs every target into its bound within a few hundred updates, where
    # clamping absorbs the exploration noise and nothing more is learned.
    output_penalty: float = 1.0
    # Weight of the actor's auxiliary prediction of the exact object state (it observes a delayed one); 0: off.
    aux_coef: float = 1.0
    amp: bool = True


class EmpiricalNorm(nn.Module):
    """Running mean and standard deviation, as the reference's EmpiricalNormalization (eps added to the std)."""

    def __init__(self, dim: int, eps: float = 1e-2):
        super().__init__()
        self.eps = eps
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("var", torch.ones(dim))
        self.register_buffer("count", torch.zeros(()))

    @torch.no_grad()
    def update(self, x: Tensor) -> None:
        batch_count = x.shape[0]
        total = self.count + batch_count
        delta = x.mean(0) - self.mean
        self.mean += delta * batch_count / total
        self.var = (
            self.var * self.count + x.var(0, unbiased=False) * batch_count + delta**2 * self.count * batch_count / total
        ) / total
        self.count = total

    def forward(self, x: Tensor) -> Tensor:
        return (x - self.mean) / (self.var.sqrt() + self.eps)


def trunk(inputs: int, hidden: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(inputs, hidden),
        nn.ReLU(),
        nn.Linear(hidden, hidden // 2),
        nn.ReLU(),
        nn.Linear(hidden // 2, hidden // 4),
        nn.ReLU(),
    )


class Actor(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, config: Config):
        super().__init__()
        self.norm = EmpiricalNorm(obs_dim)
        self.trunk = trunk(obs_dim, config.actor_hidden)
        self.mu = nn.Linear(config.actor_hidden // 4, act_dim)
        nn.init.normal_(self.mu.weight, 0.0, config.actor_init_scale)
        nn.init.zeros_(self.mu.bias)
        self.aux_head = nn.Linear(config.actor_hidden // 4, EXACT_OBJECT_STATE)

    def forward(self, normalised_observation: Tensor) -> Tensor:
        return torch.tanh(self.mu(self.trunk(normalised_observation)))

    def forward_with_aux(self, normalised_observation: Tensor) -> tuple[Tensor, Tensor]:
        features = self.trunk(normalised_observation)
        return torch.tanh(self.mu(features)), self.aux_head(features)


class Critic(nn.Module):
    """Twin distributional Q networks over a fixed support of returns."""

    def __init__(self, obs_dim: int, act_dim: int, config: Config):
        super().__init__()
        self.q1 = nn.Sequential(
            trunk(obs_dim + act_dim, config.critic_hidden), nn.Linear(config.critic_hidden // 4, config.num_atoms)
        )
        self.q2 = nn.Sequential(
            trunk(obs_dim + act_dim, config.critic_hidden), nn.Linear(config.critic_hidden // 4, config.num_atoms)
        )
        self.register_buffer("support", torch.linspace(config.v_min, config.v_max, config.num_atoms))
        self.v_min, self.v_max, self.num_atoms = config.v_min, config.v_max, config.num_atoms

    def forward(self, observation: Tensor, action: Tensor) -> tuple[Tensor, Tensor]:
        x = torch.cat([observation, action], dim=-1)
        return self.q1(x), self.q2(x)

    def value(self, probabilities: Tensor) -> Tensor:
        return (probabilities * self.support).sum(-1)

    def project(self, logits: Tensor, reward: Tensor, bootstrap: Tensor, discount: Tensor) -> Tensor:
        """The distribution of reward + bootstrap * discount * Z, with Z ~ softmax(logits), on the support (C51)."""
        delta_z = (self.v_max - self.v_min) / (self.num_atoms - 1)
        target = (reward[:, None] + (bootstrap * discount)[:, None] * self.support).clamp(self.v_min, self.v_max)
        position = (target - self.v_min) / delta_z
        lower = position.floor().long()
        upper = position.ceil().long()
        on_atom = lower == upper
        lower = torch.where(on_atom & (lower > 0), lower - 1, lower)
        upper = torch.where(on_atom & (lower == 0) & (upper == 0), upper + 1, upper)
        probabilities = F.softmax(logits.float(), dim=-1)
        projected = torch.zeros_like(probabilities)
        projected.scatter_add_(1, lower, probabilities * (upper.float() - position))
        projected.scatter_add_(1, upper, probabilities * (position - lower.float()))
        return projected


class Policy:
    """The deterministic actor, for eval.py."""

    def __init__(self, actor: Actor, delta_scale: float):
        self.actor = actor.eval()
        self.delta_scale = delta_scale

    @torch.no_grad()
    def act(self, observation: Tensor) -> Tensor:
        return joint_targets(observation, self.actor(self.actor.norm(observation)), self.delta_scale)

    def reset(self, env_ids: Tensor) -> None:
        pass


def load_policy(path: str, device: torch.device) -> Policy:
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    config = Config(**checkpoint["config"])
    actor = Actor(checkpoint["obs_dim"], checkpoint["act_dim"], config)
    actor.load_state_dict(checkpoint["actor"])
    return Policy(actor.to(device), config.delta_scale)


@dataclass
class Batch:
    observation: Tensor
    privileged: Tensor
    action: Tensor
    reward: Tensor  # the n-step discounted reward sum
    bootstrap: Tensor  # 1 where the return continues past the window with the next state's value
    discount: Tensor  # gamma ** (steps summed)
    next_observation: Tensor
    next_privileged: Tensor


class ReplayBuffer:
    """A ring of the last `capacity` steps of every world, [step, world, ...], on the GPU."""

    def __init__(self, config: Config, obs_dim: int, privileged_dim: int, act_dim: int, device: torch.device):
        self.capacity, self.num_envs, self.n_steps, self.gamma = (
            config.buffer_steps,
            config.num_envs,
            config.n_steps,
            config.gamma,
        )
        shape = (self.capacity, self.num_envs)
        self.observation = torch.zeros(*shape, obs_dim, device=device)
        self.privileged = torch.zeros(*shape, privileged_dim, device=device)
        self.action = torch.zeros(*shape, act_dim, device=device)
        self.reward = torch.zeros(shape, device=device)
        self.done = torch.zeros(shape, dtype=torch.bool, device=device)
        self.truncated = torch.zeros(shape, dtype=torch.bool, device=device)
        self.written = 0
        self.device = device
        self.offsets = torch.arange(self.n_steps, device=device)
        self.discounts = self.gamma**self.offsets

    def add(
        self, observation: Tensor, privileged: Tensor, action: Tensor, reward: Tensor, done: Tensor, truncated: Tensor
    ) -> None:
        slot = self.written % self.capacity
        self.observation[slot], self.privileged[slot], self.action[slot] = observation, privileged, action
        self.reward[slot], self.done[slot], self.truncated[slot] = reward, done, truncated
        self.written += 1

    def sample(self, batch_size: int) -> Batch:
        size = min(self.written, self.capacity)
        oldest = self.written - size
        # A window of n steps plus the entry after it (the next observation) must have been written.
        start = oldest + torch.randint(0, size - self.n_steps, (batch_size,), device=self.device)
        world = torch.randint(0, self.num_envs, (batch_size,), device=self.device)
        steps = (start[:, None] + self.offsets) % self.capacity  # [batch, n]
        worlds = world[:, None].expand(-1, self.n_steps)
        done = self.done[steps, worlds]
        # Rewards count up to and including the step that ends the episode.
        ended_before = torch.cat([torch.zeros_like(done[:, :1]), done[:, :-1]], dim=1)
        alive = torch.cumprod((~ended_before).float(), dim=1)
        reward = (self.reward[steps, worlds] * alive * self.discounts).sum(1)
        last = (alive.sum(1) - 1).long()  # the window's last counted step
        last_step = steps.gather(1, last[:, None]).squeeze(1)
        last_done = self.done[last_step, world]
        # Time-outs bootstrap, from the observation before their last step (see the module docstring).
        bootstrap = (~last_done | self.truncated[last_step, world]).float()
        next_step = torch.where(last_done, last_step, (last_step + 1) % self.capacity)
        first_step = steps[:, 0]
        return Batch(
            observation=self.observation[first_step, world],
            privileged=self.privileged[first_step, world],
            action=self.action[first_step, world],
            reward=reward,
            bootstrap=bootstrap,
            discount=self.gamma ** alive.sum(1),
            next_observation=self.observation[next_step, world],
            next_privileged=self.privileged[next_step, world],
        )


def train(config: Config, budget_s: float, seed: int, out_dir: str) -> None:
    torch.manual_seed(seed)
    device = task_env.device()
    env = task_env.make_env(config.num_envs, seed)
    obs_dim = env.spec.observations["policy"].shape[0]
    privileged_dim = env.spec.observations["critic"].shape[0] - obs_dim
    act_dim = task_env.ACTION_DIM
    actor = Actor(obs_dim, act_dim, config).to(device)
    critic = Critic(obs_dim + privileged_dim, act_dim, config).to(device)
    critic_target = Critic(obs_dim + privileged_dim, act_dim, config).to(device)
    critic_target.load_state_dict(critic.state_dict())
    privileged_norm = EmpiricalNorm(privileged_dim).to(device)
    actor_optimizer = torch.optim.AdamW(actor.parameters(), lr=config.actor_lr, weight_decay=config.weight_decay)
    critic_optimizer = torch.optim.AdamW(critic.parameters(), lr=config.critic_lr, weight_decay=config.weight_decay)
    buffer = ReplayBuffer(config, obs_dim, privileged_dim, act_dim, device)
    amp = config.amp and device.type == "cuda"

    def autocast() -> torch.autocast:
        return torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp)

    def critic_inputs(observation: Tensor, privileged: Tensor) -> Tensor:
        return torch.cat([actor.norm(observation), privileged_norm(privileged)], dim=-1)

    def update_critic(batch: Batch) -> Tensor:
        with torch.no_grad(), autocast():
            noise = (torch.randn_like(batch.action) * config.policy_noise).clamp(-config.noise_clip, config.noise_clip)
            next_action = (actor(actor.norm(batch.next_observation)) + noise).clamp(-1.0, 1.0)
            next_logits_1, next_logits_2 = critic_target(
                critic_inputs(batch.next_observation, batch.next_privileged), next_action
            )
            target_1 = critic_target.project(next_logits_1, batch.reward, batch.bootstrap, batch.discount)
            target_2 = critic_target.project(next_logits_2, batch.reward, batch.bootstrap, batch.discount)
            if config.clipped_double_q:
                first_lower = critic_target.value(target_1) < critic_target.value(target_2)
                target_1 = target_2 = torch.where(first_lower[:, None], target_1, target_2)
        with autocast():
            logits_1, logits_2 = critic(critic_inputs(batch.observation, batch.privileged), batch.action)
        loss = (
            -(target_1 * F.log_softmax(logits_1.float(), dim=-1)).sum(-1).mean()
            - (target_2 * F.log_softmax(logits_2.float(), dim=-1)).sum(-1).mean()
        )
        critic_optimizer.zero_grad(set_to_none=True)
        loss.backward()
        critic_optimizer.step()
        return loss.detach()

    def update_actor(batch: Batch) -> Tensor:
        inputs = critic_inputs(batch.observation, batch.privileged)
        with autocast():
            action, aux_prediction = actor.forward_with_aux(actor.norm(batch.observation))
            logits_1, logits_2 = critic(inputs, action)
        value_1 = critic.value(F.softmax(logits_1.float(), dim=-1))
        value_2 = critic.value(F.softmax(logits_2.float(), dim=-1))
        value = torch.minimum(value_1, value_2) if config.clipped_double_q else (value_1 + value_2) / 2
        loss = -value.mean() + config.output_penalty * action.float().pow(2).mean()
        if config.aux_coef > 0:
            exact_state = inputs[:, obs_dim : obs_dim + EXACT_OBJECT_STATE]
            loss = loss + config.aux_coef * (aux_prediction.float() - exact_state).pow(2).mean()
        actor_optimizer.zero_grad(set_to_none=True)
        loss.backward()
        actor_optimizer.step()
        return value.mean().detach()

    @torch.no_grad()
    def soft_update() -> None:
        for target_parameter, parameter in zip(critic_target.parameters(), critic.parameters(), strict=True):
            target_parameter.lerp_(parameter, config.tau)

    def save_policy(path: str) -> None:
        torch.save(
            {"actor": actor.state_dict(), "config": asdict(config), "obs_dim": obs_dim, "act_dim": act_dim}, path
        )

    checkpoint_minutes = max(1, int(float(os.environ.get("AR_CHECKPOINT_MIN", "10"))))
    checkpoint_dir = os.path.join(out_dir, "checkpoints")
    os.makedirs(checkpoint_dir, exist_ok=True)
    last_checkpoint_minute = 0

    def draw_noise_scales() -> Tensor:
        return torch.rand(config.num_envs, 1, device=device) * (config.std_max - config.std_min) + config.std_min

    observation_dict = env.reset(seed=seed)
    observation, privileged = observation_dict["policy"], observation_dict["critic"][:, obs_dim:]
    noise_scales = draw_noise_scales()
    episode_success: list[Tensor] = []
    episode_scenario: list[Tensor] = []
    episode_quiet: list[Tensor] = []
    critic_loss = mean_value = torch.zeros((), device=device)
    updates = 0
    sim_seconds = update_seconds = 0.0
    last_log = start = time.perf_counter()
    step = 0
    while time.perf_counter() - start < budget_s:
        step += 1
        with torch.no_grad():
            actor.norm.update(observation)
            privileged_norm.update(privileged)
            with autocast():
                mean_action = actor(actor.norm(observation))
            action = (mean_action.float() + torch.randn_like(mean_action, dtype=torch.float32) * noise_scales).clamp(
                -1.0, 1.0
            )
            step_start = time.perf_counter()
            result = env.step(joint_targets(observation, action, config.delta_scale))
            sim_seconds += time.perf_counter() - step_start
            done = result.terminated | result.truncated
            buffer.add(observation, privileged, action, result.reward, done, result.truncated)
            if "episode" in result.info:
                episode_success.append(result.info["episode"]["success"])
                episode_scenario.append(result.info["episode"]["scenario"])
                episode_quiet.append(noise_scales[done, 0] < QUIET_NOISE)
            noise_scales = torch.where(done[:, None], draw_noise_scales(), noise_scales)
            observation, privileged = result.obs["policy"], result.obs["critic"][:, obs_dim:]

        update_start = time.perf_counter()
        if step > config.learning_starts:
            for i in range(config.updates_per_step):
                batch = buffer.sample(config.batch_size)
                critic_loss = update_critic(batch)
                if i % config.policy_frequency == config.policy_frequency - 1:
                    mean_value = update_actor(batch)
                soft_update()
                updates += 1
            if not torch.isfinite(critic_loss):
                raise FloatingPointError("non-finite critic loss")
        update_seconds += time.perf_counter() - update_start

        now = time.perf_counter()
        if now - last_log > 120 and episode_success:
            last_log = now
            success, scenario = torch.cat(episode_success), torch.cat(episode_scenario).long()
            quiet = torch.cat(episode_quiet)
            per_scenario = " ".join(
                f"{name} {success[scenario == index].mean().item():.3f}" for index, name in enumerate(SCENARIO_NAMES)
            )
            quiet_per_scenario = " ".join(
                f"{name} {success[quiet & (scenario == index)].mean().item():.3f}"
                for index, name in enumerate(SCENARIO_NAMES)
            )
            print(
                f"minutes {(now - start) / 60:.1f} env_steps {step} transitions {step * config.num_envs:,} "
                f"updates {updates} sim_s {sim_seconds:.0f} update_s {update_seconds:.0f} "
                f"critic_loss {critic_loss.item():.3f} q {mean_value.item():.2f} "
                f"|output| {mean_action.abs().mean().item():.2f} "
                f"targets {[round(x, 2) for x in observation[:, PREVIOUS_ACTION].mean(0).tolist()]} "
                f"gripper {[round(x, 2) for x in observation[:, GRIPPER_POSITION].mean(0).tolist()]} "
                f"quiet success: {quiet_per_scenario} "
                f"noisy success: {per_scenario}",
                flush=True,
            )
            episode_success.clear()
            episode_scenario.clear()
            episode_quiet.clear()
        # For the harness's learning curve: the policy so far, in policy.pt's format.
        minute = int((now - start) / 60 / checkpoint_minutes) * checkpoint_minutes
        if minute > last_checkpoint_minute:
            last_checkpoint_minute = minute
            save_policy(os.path.join(checkpoint_dir, f"policy_t{minute:03d}.pt"))
    env.close()
    save_policy(os.path.join(out_dir, "policy.pt"))
    print(f"trained {step} env steps, {updates} updates in {(time.perf_counter() - start) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    train(
        Config(),
        budget_s=float(os.environ.get("AR_TIME_BUDGET", "60")),
        seed=int(os.environ.get("AR_SEED", "0")),
        out_dir=os.environ.get("AR_OUT_DIR", "artifacts"),
    )
