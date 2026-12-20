"""Train a reactive SO-101 policy with FastSAC within the time budget, and save it for eval.py. Editable.

FastSAC as in holosoma (github.com/amazon-far/holosoma; Seo et al. 2025, arXiv 2512.01996), its whole-body-tracking
settings: 4,096 MuJoCo Warp worlds, a GPU replay buffer of 1,024 steps per world, 4 critic updates per environment
step on batches of 8,192 with an actor update every second one, a tanh-Gaussian actor (512-256-128, LayerNorm, SiLU,
std at most 1) on the "policy" observation, two distributional (C51) critics (768-384-192) on the "critic"
observation, each trained against its own target network and averaged for the actor, an auto-tuned temperature
starting at 0.001, AdamW (weight decay 0.001, betas 0.9/0.95), no gradient clipping.

What differs from the reference, and why:
- Actions here are already normalised joint targets in [-1, 1], so the action scale is 1. The reference measures
  entropy in its scaled action space (several units per joint), so its target entropy is restated per action
  dimension in ours (`target_entropy_per_dim`).
- Rewards are not scaled by the control step, so the value support is [-10, 100] instead of [-20, 20].
- The environment resets inside `step` and returns no final observation. Time-outs bootstrap from the observation
  before the step (20 ms earlier) in place of the one after it; terminations do not bootstrap.
- Observation statistics are updated from the rollout rather than from replay batches.
- No torch.compile, and float32 throughout (`amp` turns on the reference's bfloat16 autocast).

Contract with eval.py: write `$AR_OUT_DIR/policy.pt` (and a copy every `$AR_CHECKPOINT_MIN` minutes under
`checkpoints/`, for the harness's learning curve), and define `load_policy(path, device)` returning an object with
`act(observation)` (the "policy" observation, [n, 54] -> actions [n, 6]) and `reset(env_ids)`. Train within
`$AR_TIME_BUDGET` seconds of training-loop time; the harness kills the step at the task's timeout.
"""

from __future__ import annotations

import copy
import math
import os
import time
from dataclasses import asdict, dataclass

import env as task_env
import torch
import torch.nn.functional as F
from torch import Tensor, nn

NUM_SCENARIOS = 4
TIP = task_env.SCENARIOS.index("tip")
# The exact object state at the start of the critic observation's privileged part: position, velocity, angular
# velocity, z and x axes.
PRIVILEGED_STATE = 15
# Where the policy observation holds the previous action.
PREVIOUS_ACTION = slice(12, 18)
SCENARIO_NAMES = ("roll", "tip", "wobble", "still")


@dataclass
class Config:
    num_envs: int = 4096
    buffer_steps: int = 1024  # per world
    batch_size: int = 8192
    learning_starts: int = 10  # environment steps before the first update
    updates_per_step: int = 4
    policy_frequency: int = 2  # critic updates per actor update
    gamma: float = 0.98
    # Extra training penalty when a tipping object falls (the evaluated task's is 5 for every scenario).
    tip_fall_penalty: float = 0.0
    n_step: int = 3  # rewards summed before bootstrapping (the reference's `num_steps`, 1 there)
    tau: float = 0.05
    lr: float = 3e-4
    weight_decay: float = 0.001
    adam_betas: tuple[float, float] = (0.9, 0.95)
    actor_hidden: int = 512
    critic_hidden: int = 768
    num_q_networks: int = 2
    num_atoms: int = 251
    v_min: float = -10.0
    v_max: float = 100.0
    alpha_init: float = 0.001
    target_entropy_per_dim: float = -2.0
    log_std_min: float = -5.0
    log_std_max: float = 0.0
    # Weight of the actor's auxiliary prediction of the exact object state (it observes a delayed one); 0: off.
    aux_coef: float = 1.0
    autotune_alpha: bool = False
    # The actor and critic work in changes of the joint targets: the environment's action is the previous action
    # (from the observation) plus this times the actor's output in [-1, 1], so holding still is output 0 and the
    # critic sees target changes at unit scale. 0: the actor outputs the targets themselves (the reference).
    action_delta_scale: float = 0.05
    # Outputs smaller than this change nothing (the rest is rescaled to keep the full range), so "hold still" is a
    # region of the output, not a point the mean and its noise have to hit.
    action_dead_zone: float = 0.1
    # bfloat16 autocast rounds observations and actions to ~3 digits, coarser than the policy's action noise.
    amp: bool = True
    # Behaviour policy only (the critic's targets use the actor's own samples): Gaussian noise added to each world's
    # actions, its std drawn log-uniformly per episode from this range (FastTD3's mixed noise). (0, 0): off.
    exploration_std: tuple[float, float] = (0.0, 0.0)
    # The first worlds act on the actor's mean with no noise: their success is the deterministic policy's.
    deterministic_worlds: int = 256
    log_interval: int = 500  # environment steps


class RunningNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-2):
        super().__init__()
        self.eps = eps
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("var", torch.ones(dim))
        self.register_buffer("count", torch.tensor(0.0))

    @torch.no_grad()
    def update(self, x: Tensor) -> None:
        batch_mean, batch_var, batch_count = x.mean(0), x.var(0, unbiased=False), x.shape[0]
        delta, total = batch_mean - self.mean, self.count + batch_count
        self.mean += delta * batch_count / total
        self.var = (
            self.var * self.count + batch_var * batch_count + delta**2 * self.count * batch_count / total
        ) / total
        self.count = total

    def forward(self, x: Tensor) -> Tensor:
        return (x - self.mean) / (torch.sqrt(self.var) + self.eps)


def trunk(inputs: int, widths: tuple[int, ...]) -> nn.Sequential:
    layers: list[nn.Module] = []
    width = inputs
    for size in widths:
        layers += [nn.Linear(width, size), nn.LayerNorm(size), nn.SiLU()]
        width = size
    return nn.Sequential(*layers)


class Actor(nn.Module):
    """A tanh-squashed Gaussian policy on the normalised "policy" observation."""

    def __init__(self, obs_dim: int, act_dim: int, config: Config):
        super().__init__()
        hidden = config.actor_hidden
        self.log_std_min, self.log_std_max = config.log_std_min, config.log_std_max
        self.norm = RunningNorm(obs_dim)
        self.net = trunk(obs_dim, (hidden, hidden // 2, hidden // 4))
        self.mean_head = nn.Linear(hidden // 4, act_dim)
        self.log_std_head = nn.Linear(hidden // 4, act_dim)
        # For training only: the exact current object state (normalised) from the trunk's features.
        self.aux_head = nn.Linear(hidden // 4, PRIVILEGED_STATE)
        for head in (self.mean_head, self.log_std_head):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    def forward(self, normalised: Tensor) -> tuple[Tensor, Tensor]:
        """The Gaussian's mean and log std before squashing, in float32."""
        return self.heads(self.net(normalised))

    def heads(self, features: Tensor) -> tuple[Tensor, Tensor]:
        mean = self.mean_head(features).float()
        squashed = torch.tanh(self.log_std_head(features).float())
        log_std = self.log_std_min + 0.5 * (self.log_std_max - self.log_std_min) * (squashed + 1)
        return mean, log_std

    def sample(self, normalised: Tensor) -> tuple[Tensor, Tensor]:
        """A reparameterised action in [-1, 1] and its log probability."""
        action, log_prob, _ = self.sample_with_features(normalised)
        return action, log_prob

    def sample_with_features(self, normalised: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        features = self.net(normalised)
        mean, log_std = self.heads(features)
        dist = torch.distributions.Normal(mean, log_std.exp())
        raw_action = dist.rsample()
        action = torch.tanh(raw_action)
        log_prob = dist.log_prob(raw_action) - torch.log(1 - action.pow(2) + 1e-6)
        return action, log_prob.sum(-1), features


class Critic(nn.Module):
    """Independent distributional (C51) Q-networks on the normalised "critic" observation and the action."""

    def __init__(self, critic_dim: int, act_dim: int, config: Config):
        super().__init__()
        hidden = config.critic_hidden
        self.v_min, self.v_max, self.num_atoms = config.v_min, config.v_max, config.num_atoms
        self.networks = nn.ModuleList(
            nn.Sequential(
                trunk(critic_dim + act_dim, (hidden, hidden // 2, hidden // 4)),
                nn.Linear(hidden // 4, config.num_atoms),
            )
            for _ in range(config.num_q_networks)
        )
        self.register_buffer("support", torch.linspace(config.v_min, config.v_max, config.num_atoms))

    def forward(self, critic_normalised: Tensor, action: Tensor) -> Tensor:
        """Logits over the support, [num_q, batch, atoms], in float32."""
        inputs = torch.cat([critic_normalised, action], dim=-1)
        return torch.stack([network(inputs) for network in self.networks]).float()

    def value(self, probabilities: Tensor) -> Tensor:
        return (probabilities * self.support).sum(-1)

    def projection(self, next_logits: Tensor, reward: Tensor, bootstrap: Tensor, discount: Tensor) -> Tensor:
        """Each network's next-state distribution, shifted by the reward and discount and put back on the support."""
        delta_z = (self.v_max - self.v_min) / (self.num_atoms - 1)
        target_z = reward[:, None] + (bootstrap * discount)[:, None] * self.support
        position = (target_z.clamp(self.v_min, self.v_max) - self.v_min) / delta_z
        lower, upper = position.floor().long(), position.ceil().long()
        on_atom = upper == lower
        at_bottom = lower == 0
        lower = torch.where(on_atom & ~at_bottom, lower - 1, lower)
        upper = torch.where(on_atom & at_bottom, upper + 1, upper)
        next_probabilities = F.softmax(next_logits, dim=-1)
        projected = torch.zeros_like(next_probabilities)
        projected.scatter_add_(-1, lower.expand_as(projected), next_probabilities * (upper - position))
        projected.scatter_add_(-1, upper.expand_as(projected), next_probabilities * (position - lower))
        return projected


class ReplayBuffer:
    """The last `steps` transitions of every world, on the device. Observations are stored unnormalised."""

    def __init__(self, num_envs: int, steps: int, obs_dim: int, critic_dim: int, act_dim: int, device: torch.device):
        self.num_envs, self.steps, self.count = num_envs, steps, 0
        self.fields = {
            "observation": torch.zeros(num_envs, steps, obs_dim, device=device),
            "critic_observation": torch.zeros(num_envs, steps, critic_dim, device=device),
            "next_observation": torch.zeros(num_envs, steps, obs_dim, device=device),
            "next_critic_observation": torch.zeros(num_envs, steps, critic_dim, device=device),
            "action": torch.zeros(num_envs, steps, act_dim, device=device),
            "reward": torch.zeros(num_envs, steps, device=device),
            "bootstrap": torch.zeros(num_envs, steps, device=device),
            "done": torch.zeros(num_envs, steps, device=device),
        }

    def add(self, **transition: Tensor) -> None:
        index = self.count % self.steps
        for name, value in transition.items():
            self.fields[name][:, index] = value
        self.count += 1

    def sample(self, batch_size: int, n_step: int, gamma: float) -> dict[str, Tensor]:
        """Transitions with n-step returns: rewards summed until the episode ends, the newest stored step or
        `n_step` steps, with the next observations and bootstrap flag of the last step summed and the `discount` to
        apply to its value."""
        device = self.fields["reward"].device
        size = min(self.count, self.steps)
        oldest = self.count % self.steps if self.count > self.steps else 0
        env_index = torch.randint(0, self.num_envs, (batch_size,), device=device)
        age = torch.randint(0, size, (batch_size,), device=device)
        first = (oldest + age) % self.steps
        last = first.clone()
        reward = torch.zeros(batch_size, device=device)
        discount = torch.ones(batch_size, device=device)
        running = torch.ones(batch_size, dtype=torch.bool, device=device)
        for offset in range(n_step):
            index = (first + offset) % self.steps
            running = running & (age + offset < size)
            reward = reward + torch.where(running, discount * self.fields["reward"][env_index, index], 0.0)
            discount = torch.where(running, discount * gamma, discount)
            last = torch.where(running, index, last)
            running = running & (self.fields["done"][env_index, index] == 0)
        return {
            "observation": self.fields["observation"][env_index, first],
            "critic_observation": self.fields["critic_observation"][env_index, first],
            "action": self.fields["action"][env_index, first],
            "next_observation": self.fields["next_observation"][env_index, last],
            "next_critic_observation": self.fields["next_critic_observation"][env_index, last],
            "bootstrap": self.fields["bootstrap"][env_index, last],
            "reward": reward,
            "discount": discount,
        }


def environment_action(observation: Tensor, output: Tensor, delta_scale: float, dead_zone: float) -> Tensor:
    """The joint targets for the actor's output in [-1, 1]: the output itself, or a change of the previous targets."""
    if delta_scale <= 0:
        return output
    change = output.sign() * (output.abs() - dead_zone).clamp(min=0) / (1 - dead_zone)
    return (observation[:, PREVIOUS_ACTION] + delta_scale * change).clamp(-1, 1)


class Policy:
    """The deterministic actor (the squashed mean), for eval.py."""

    def __init__(self, actor: Actor, delta_scale: float, dead_zone: float):
        self.actor = actor.eval()
        self.delta_scale, self.dead_zone = delta_scale, dead_zone

    @torch.no_grad()
    def act(self, observation: Tensor) -> Tensor:
        mean, _ = self.actor(self.actor.norm(observation))
        return environment_action(observation, torch.tanh(mean), self.delta_scale, self.dead_zone)

    def reset(self, env_ids: Tensor) -> None:
        pass


def load_policy(path: str, device: torch.device) -> Policy:
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    config = Config(**checkpoint["config"])
    actor = Actor(checkpoint["obs_dim"], checkpoint["act_dim"], config)
    actor.load_state_dict(checkpoint["state_dict"])
    return Policy(actor.to(device), config.action_delta_scale, config.action_dead_zone)


def scenario_index(critic_observation: Tensor) -> Tensor:
    """The scenario from the critic observation's one-hot label, which sits before its last entry (standing)."""
    return critic_observation[:, -1 - NUM_SCENARIOS : -1].argmax(-1)


def train(config: Config, budget_s: float, seed: int, out_dir: str) -> None:
    torch.manual_seed(seed)
    torch.set_float32_matmul_precision("high")
    device = task_env.device()
    use_cuda = device.type == "cuda"
    env = task_env.make_env(config.num_envs, seed)
    obs_dim = env.spec.observations["policy"].shape[0]
    critic_dim = env.spec.observations["critic"].shape[0]
    act_dim = task_env.ACTION_DIM

    actor = Actor(obs_dim, act_dim, config).to(device)
    critic = Critic(critic_dim, act_dim, config).to(device)
    critic_target = copy.deepcopy(critic).requires_grad_(False)
    critic_norm = RunningNorm(critic_dim).to(device)
    log_alpha = torch.tensor([math.log(config.alpha_init)], device=device, requires_grad=True)
    target_entropy = config.target_entropy_per_dim * act_dim

    def optimiser(parameters, weight_decay: float) -> torch.optim.AdamW:
        return torch.optim.AdamW(
            parameters, lr=config.lr, weight_decay=weight_decay, betas=config.adam_betas, fused=use_cuda
        )

    actor_optimiser = optimiser(actor.parameters(), config.weight_decay)
    critic_optimiser = optimiser(critic.parameters(), config.weight_decay)
    alpha_optimiser = optimiser([log_alpha], 0.0)
    buffer = ReplayBuffer(config.num_envs, config.buffer_steps, obs_dim, critic_dim, act_dim, device)

    def autocast() -> torch.autocast:
        return torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_cuda and config.amp)

    def update_critic(batch: dict[str, Tensor]) -> dict[str, Tensor]:
        observation = critic_norm(batch["critic_observation"])
        next_observation = critic_norm(batch["next_critic_observation"])
        alpha = log_alpha.exp()
        with torch.no_grad(), autocast():
            next_action, next_log_prob = actor.sample(actor.norm(batch["next_observation"]))
            next_logits = critic_target(next_observation, next_action)
        with torch.no_grad():
            bootstrap = batch["bootstrap"]
            soft_reward = batch["reward"] - batch["discount"] * bootstrap * alpha * next_log_prob
            target = critic_target.projection(next_logits, soft_reward, bootstrap, batch["discount"])
        with autocast():
            logits = critic(observation, batch["action"])
        critic_loss = -(target * F.log_softmax(logits, dim=-1)).sum(-1).mean(1).sum(0)
        critic_optimiser.zero_grad(set_to_none=True)
        critic_loss.backward()
        critic_optimiser.step()

        if config.autotune_alpha:
            alpha_loss = (-log_alpha.exp() * (next_log_prob + target_entropy)).mean()
            alpha_optimiser.zero_grad(set_to_none=True)
            alpha_loss.backward()
            alpha_optimiser.step()

        with torch.no_grad():
            for target_parameter, parameter in zip(critic_target.parameters(), critic.parameters(), strict=True):
                target_parameter.lerp_(parameter, config.tau)
        return {
            "critic_loss": critic_loss.detach(),
            "q": critic_target.value(target).mean(),
            "entropy": -next_log_prob.mean(),
        }

    def update_actor(batch: dict[str, Tensor]) -> Tensor:
        critic.requires_grad_(False)
        critic_normalised = critic_norm(batch["critic_observation"])
        with autocast():
            action, log_prob, features = actor.sample_with_features(actor.norm(batch["observation"]))
            logits = critic(critic_normalised, action)
            aux_prediction = actor.aux_head(features).float()
        q_value = critic.value(F.softmax(logits, dim=-1)).mean(0)
        actor_loss = (log_alpha.exp().detach() * log_prob - q_value).mean()
        if config.aux_coef > 0:
            exact_state = critic_normalised[:, obs_dim : obs_dim + PRIVILEGED_STATE]
            actor_loss = actor_loss + config.aux_coef * (aux_prediction - exact_state).pow(2).mean()
        actor_optimiser.zero_grad(set_to_none=True)
        actor_loss.backward()
        actor_optimiser.step()
        critic.requires_grad_(True)
        return actor_loss.detach()

    def save_policy(path: str) -> None:
        checkpoint = {
            "state_dict": actor.state_dict(),
            "config": asdict(config),
            "obs_dim": obs_dim,
            "act_dim": act_dim,
        }
        torch.save(checkpoint, path)

    # For the harness's learning curve: the policy every `AR_CHECKPOINT_MIN` minutes of training.
    checkpoint_minutes = float(os.environ.get("AR_CHECKPOINT_MIN", "10"))
    checkpoint_dir = os.path.join(out_dir, "checkpoints")
    os.makedirs(checkpoint_dir, exist_ok=True)
    checkpoints_saved = 0

    observation_dict = env.reset(seed=seed)
    observation, critic_observation = observation_dict["policy"], observation_dict["critic"]
    # Episode counts and successes by scenario: row 0 the exploring worlds, row 1 the deterministic ones.
    episodes = torch.zeros(2, NUM_SCENARIOS, device=device)
    successes = torch.zeros(2, NUM_SCENARIOS, device=device)
    falls = torch.zeros(2, NUM_SCENARIOS, device=device)
    object_rests = torch.zeros(2, NUM_SCENARIOS, device=device)
    touches = torch.zeros(2, NUM_SCENARIOS, device=device)
    deterministic = torch.arange(config.num_envs, device=device) < config.deterministic_worlds

    def draw_exploration_std(count: int) -> Tensor:
        low, high = config.exploration_std
        if high <= 0:
            return torch.zeros(count, device=device)
        return torch.exp(torch.empty(count, device=device).uniform_(math.log(low), math.log(high)))

    exploration_std = draw_exploration_std(config.num_envs)
    stats: dict[str, Tensor] = {}
    start = time.perf_counter()
    step, updates = 0, 0
    sim_seconds = 0.0
    while time.perf_counter() - start < budget_s:
        step += 1
        with torch.no_grad():
            actor.norm.update(observation)
            critic_norm.update(critic_observation)
            with autocast():
                normalised = actor.norm(observation)
                action, _ = actor.sample(normalised)
                mean, _ = actor(normalised)
            action = (action + exploration_std[:, None] * torch.randn_like(action)).clamp(-1, 1)
            action = torch.where(deterministic[:, None], torch.tanh(mean), action)
            scenario = scenario_index(critic_observation)
            step_start = time.perf_counter()
            result = env.step(
                environment_action(observation, action, config.action_delta_scale, config.action_dead_zone)
            )
            if use_cuda:
                torch.cuda.synchronize()
            sim_seconds += time.perf_counter() - step_start
            next_observation, next_critic_observation = result.obs["policy"], result.obs["critic"]
            # The observation after a time-out belongs to the next episode: bootstrap from the one before the step.
            truncated = result.truncated[:, None]
            buffer.add(
                observation=observation,
                critic_observation=critic_observation,
                next_observation=torch.where(truncated, observation, next_observation),
                next_critic_observation=torch.where(truncated, critic_observation, next_critic_observation),
                action=action,
                reward=result.reward - config.tip_fall_penalty * (result.terminated & (scenario == TIP)).float(),
                bootstrap=(~result.terminated).float(),
                done=(result.terminated | result.truncated).float(),
            )
            if "episode" in result.info:
                ended = (result.terminated | result.truncated).nonzero().squeeze(-1)
                group = deterministic[ended].long() * NUM_SCENARIOS + scenario[ended]
                episodes.view(-1).index_add_(0, group, torch.ones(len(ended), device=device))
                successes.view(-1).index_add_(0, group, result.info["episode"]["success"].to(device))
                falls.view(-1).index_add_(0, group, result.info["episode"]["fell"].to(device))
                object_rests.view(-1).index_add_(0, group, result.info["episode"]["object_rest"].to(device))
                touches.view(-1).index_add_(0, group, result.info["episode"]["touched"].to(device))
                exploration_std[ended] = draw_exploration_std(len(ended))
            observation, critic_observation = next_observation, next_critic_observation

        if step > config.learning_starts:
            for update in range(config.updates_per_step):
                batch = buffer.sample(config.batch_size, config.n_step, config.gamma)
                stats = update_critic(batch)
                if update % config.policy_frequency == 1 or config.updates_per_step == 1:
                    stats["actor_loss"] = update_actor(batch)
                updates += 1
            if not torch.isfinite(stats["critic_loss"]):
                raise FloatingPointError("non-finite critic loss")

        minutes = (time.perf_counter() - start) / 60
        if minutes >= (checkpoints_saved + 1) * checkpoint_minutes:
            checkpoints_saved += 1
            minute = round(checkpoints_saved * checkpoint_minutes)
            save_policy(os.path.join(checkpoint_dir, f"policy_t{minute:03d}.pt"))

        if step % config.log_interval == 0:
            exploring_rates, deterministic_rates = (successes / episodes.clamp(min=1)).tolist()
            rates = " ".join(f"{name} {rate:.3f}" for name, rate in zip(SCENARIO_NAMES, exploring_rates))
            rates += " deterministic: " + " ".join(
                f"{name} {rate:.3f}" for name, rate in zip(SCENARIO_NAMES, deterministic_rates)
            )
            rates += " fell: " + " ".join(
                f"{name} {rate:.3f}" for name, rate in zip(SCENARIO_NAMES, (falls / episodes.clamp(min=1))[1].tolist())
            )
            roll_episodes = episodes[1, 0].clamp(min=1)
            rates += f" roll object_rest {(object_rests[1, 0] / roll_episodes).item():.3f}"
            rates += f" touched {(touches[1, 0] / roll_episodes).item():.3f}"
            losses = " ".join(f"{name} {value.item():.3f}" for name, value in stats.items())
            print(
                f"step {step} minutes {(time.perf_counter() - start) / 60:.1f} transitions {step * config.num_envs:,} "
                f"updates {updates} sim {sim_seconds / (time.perf_counter() - start):.2f} success: {rates} alpha {log_alpha.exp().item():.5f} {losses}",
                flush=True,
            )
            episodes.zero_()
            successes.zero_()
            falls.zero_()
            object_rests.zero_()
            touches.zero_()
    env.close()
    save_policy(os.path.join(out_dir, "policy.pt"))
    print(f"trained {step} steps, {updates} updates in {(time.perf_counter() - start) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    train(
        Config(),
        budget_s=float(os.environ.get("AR_TIME_BUDGET", "60")),
        seed=int(os.environ.get("AR_SEED", "0")),
        out_dir=os.environ.get("AR_OUT_DIR", "artifacts"),
    )
