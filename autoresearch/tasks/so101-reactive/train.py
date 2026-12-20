"""Train a reactive SO-101 policy with PPO within the time budget, and save it for eval.py. Editable.

Baseline: elbows_learn's PPO as `so101_reactive_ppo_v3` runs it. 16,384 MuJoCo Warp worlds, 32-step rollouts,
5 epochs of 4 minibatches, a 256x256 ELU actor and critic on the "policy" observation (running mean/std
normalisation), a learning rate adapted to hold the approximate KL near 0.01, entropy bonus 0.001.

Contract with eval.py: write `$AR_OUT_DIR/policy.pt`, and define `load_policy(path, device)` returning an object with
`act(observation)` (the "policy" observation, [n, 54] -> actions [n, 6]) and `reset(env_ids)`. Train within
`$AR_TIME_BUDGET` seconds of training-loop time; the harness kills the step at the task's timeout.
"""

from __future__ import annotations

import math
import os
import time
from dataclasses import asdict, dataclass, replace

import env as task_env
import torch
from torch import Tensor, nn

NUM_SCENARIOS = 4
NUM_GROUPS = 2  # actor per object group: lying (roll, scenario 0) and standing (tip, wobble, still)
# The exact object state at the start of the critic observation's privileged part: position, velocity, angular
# velocity, z and x axes.
PRIVILEGED_STATE = 15


@dataclass
class Config:
    num_envs: int = 16384
    rollout_steps: int = 32
    epochs: int = 5
    minibatches: int = 4
    # Discount per scenario (roll, tip, wobble, still). 0.98 everywhere lifted tip 10 -> 23 but cost roll 80 -> 74, so
    # rolls, which take longer to bring to rest, keep 0.99's horizon; per-scenario 0.99/0.98 gave 71.9, tip 20.9: try 0.97 for tip.
    gammas: tuple[float, ...] = (0.99, 0.97, 0.98, 0.98)
    # Training's penalty for the object falling (evaluated task: 5). History lane: 8 at gamma 0.98 gave 72.4 (tips up).
    fall_penalty: float = 8.0
    gae_lambda: float = 0.95
    clip: float = 0.2
    lr: float = 1e-3
    desired_kl: float = 0.01
    lr_bounds: tuple[float, float] = (1e-5, 1e-2)
    ent_coef: float = 0.001
    vf_coef: float = 0.5
    max_grad_norm: float = 1.0
    hidden: tuple[int, ...] = (512, 512, 256)
    init_log_std: float = -1.0
    aux_coef: float = 0.1  # weight of the actor's auxiliary prediction of the exact object state
    aux_horizon: int = 10  # steps ahead (0.2 s) of the auxiliary future object state


class RunningNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-8):
        super().__init__()
        self.eps = eps
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("var", torch.ones(dim))
        self.register_buffer("count", torch.tensor(eps))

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
        return ((x - self.mean) / torch.sqrt(self.var + self.eps)).clamp(-10, 10)


def mlp(inputs: int, hidden: tuple[int, ...], outputs: int, out_gain: float) -> nn.Sequential:
    layers: list[nn.Module] = []
    width = inputs
    for size in hidden:
        layers += [nn.Linear(width, size), nn.ELU()]
        width = size
    layers.append(nn.Linear(width, outputs))
    for layer in layers:
        if isinstance(layer, nn.Linear):
            nn.init.orthogonal_(layer.weight, gain=math.sqrt(2))
            nn.init.zeros_(layer.bias)
    nn.init.orthogonal_(layers[-1].weight, gain=out_gain)
    return nn.Sequential(*layers)


class ActorCritic(nn.Module):
    def __init__(self, obs_dim: int, critic_dim: int, act_dim: int, config: Config):
        super().__init__()
        self.norm = RunningNorm(obs_dim)
        self.critic_norm = RunningNorm(critic_dim)
        # A separate actor per object group, so what tips teach (reach and hold) doesn't overwrite what rolls need
        # and the reverse: across runs roll + tip stayed near 104-107 whichever was pushed. Training routes a sample by
        # its scenario label; the deployed policy by `group_classifier` on the episode's first observation.
        self.actors = nn.ModuleList(mlp(obs_dim, config.hidden, act_dim, out_gain=0.01) for _ in range(NUM_GROUPS))
        self.group_classifier = mlp(obs_dim, (128,), 1, out_gain=1.0)
        # One value head per scenario; the training loop selects it with the scenario label (critic only).
        # The critic sees the "critic" observation (exact object state, size, mass and scenario).
        self.critic = mlp(critic_dim, config.hidden, NUM_SCENARIOS, out_gain=1.0)
        self.log_std = nn.Parameter(torch.full((NUM_GROUPS, act_dim), config.init_log_std))
        # For training only: from the actor's last hidden layer, predict the exact current object state (the policy
        # observes it delayed and noisy), so the actor learns to estimate where the object is and how it moves.
        # A hidden layer of its own, so the actor's features needn't encode the state linearly.
        self.aux_heads = nn.ModuleList(
            nn.Sequential(nn.Linear(config.hidden[-1], 256), nn.ELU(), nn.Linear(256, 2 * PRIVILEGED_STATE))
            for _ in range(NUM_GROUPS)
        )
        self.state_norm = RunningNorm(PRIVILEGED_STATE)

    def mean_and_aux(self, x: Tensor, group: Tensor) -> tuple[Tensor, Tensor]:
        mean = torch.zeros(x.shape[0], self.log_std.shape[1], device=x.device, dtype=x.dtype)
        aux = torch.zeros(x.shape[0], 2 * PRIVILEGED_STATE, device=x.device, dtype=x.dtype)
        for index, (actor, aux_head) in enumerate(zip(self.actors, self.aux_heads, strict=True)):
            rows = (group == index).nonzero().squeeze(-1)
            features = actor[:-1](x[rows])
            mean = mean.index_put((rows,), actor[-1](features))
            aux = aux.index_put((rows,), aux_head(features))
        return mean, aux

    def dist_and_aux(self, x: Tensor, group: Tensor) -> tuple[torch.distributions.Normal, Tensor]:
        mean, aux = self.mean_and_aux(x, group)
        return torch.distributions.Normal(mean, self.log_std[group].exp()), aux

    def dist(self, x: Tensor, group: Tensor) -> torch.distributions.Normal:
        return self.dist_and_aux(x, group)[0]

    def value(self, x: Tensor, scenario: Tensor) -> Tensor:
        return self.critic(x).gather(-1, scenario[:, None]).squeeze(-1)


class Policy:
    """The deterministic actors, for eval.py: each episode's first observation picks its actor (lying or standing
    object), which then acts for the whole episode."""

    def __init__(self, model: ActorCritic):
        self.model = model.eval()
        self.group: Tensor | None = None
        self.undecided: Tensor | None = None

    @torch.no_grad()
    def act(self, observation: Tensor) -> Tensor:
        x = self.model.norm(observation)
        if self.group is None or self.undecided is None or len(self.group) != len(x):
            self.group = torch.zeros(len(x), dtype=torch.long, device=x.device)
            self.undecided = torch.ones(len(x), dtype=torch.bool, device=x.device)
        if bool(self.undecided.any()):
            predicted = (self.model.group_classifier(x).squeeze(-1) > 0).long()
            self.group = torch.where(self.undecided, predicted, self.group)
            self.undecided = torch.zeros_like(self.undecided)
        return self.model.mean_and_aux(x, self.group)[0].clamp(-1, 1)

    def reset(self, env_ids: Tensor) -> None:
        if self.undecided is not None:
            self.undecided[env_ids] = True


def load_policy(path: str, device: torch.device) -> Policy:
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    config = Config(**checkpoint["config"])
    model = ActorCritic(checkpoint["obs_dim"], checkpoint["critic_dim"], checkpoint["act_dim"], config)
    model.load_state_dict(checkpoint["state_dict"])
    return Policy(model.to(device))


def privileged_state(critic_observation: Tensor, obs_dim: int) -> Tensor:
    return critic_observation[:, obs_dim : obs_dim + PRIVILEGED_STATE]


def scenario_index(critic_observation: Tensor) -> Tensor:
    """The scenario from the critic observation's one-hot label, which sits before its last entry (standing)."""
    return critic_observation[:, -1 - NUM_SCENARIOS : -1].argmax(-1)


def object_group(scenario: Tensor) -> Tensor:
    """0 for a lying object (roll, scenario 0), 1 for a standing one (tip, wobble, still)."""
    return (scenario != 0).long()


def adapt_learning_rate(optimizer: torch.optim.Optimizer, kl: float, config: Config) -> None:
    for group in optimizer.param_groups:
        if kl > 2 * config.desired_kl:
            group["lr"] = max(group["lr"] / 1.5, config.lr_bounds[0])
        elif kl < config.desired_kl / 2:
            group["lr"] = min(group["lr"] * 1.5, config.lr_bounds[1])


def train(config: Config, budget_s: float, seed: int, out_dir: str) -> None:
    torch.manual_seed(seed)
    device = task_env.device()
    reward = replace(task_env.TASK_KWARGS["reward"], fall_penalty=config.fall_penalty)
    env = task_env.make_env(config.num_envs, seed, {**task_env.TASK_KWARGS, "reward": reward})
    obs_dim = env.spec.observations["policy"].shape[0]
    critic_dim = env.spec.observations["critic"].shape[0]
    model = ActorCritic(obs_dim, critic_dim, task_env.ACTION_DIM, config).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr)
    steps, n = config.rollout_steps, config.num_envs
    observations = torch.zeros(steps, n, obs_dim, device=device)
    critic_observations = torch.zeros(steps, n, critic_dim, device=device)
    actions = torch.zeros(steps, n, task_env.ACTION_DIM, device=device)
    log_probs, rewards, dones, values = (torch.zeros(steps, n, device=device) for _ in range(4))
    scenarios = torch.zeros(steps, n, dtype=torch.long, device=device)
    states = torch.zeros(steps, n, PRIVILEGED_STATE, device=device)
    gammas = torch.tensor(config.gammas, device=device)

    observation_dict = env.reset(seed=seed)
    observation, critic_observation = observation_dict["policy"], observation_dict["critic"]

    def save_policy(path: str) -> None:
        checkpoint = {
            "state_dict": model.state_dict(),
            "config": asdict(config),
            "obs_dim": obs_dim,
            "critic_dim": critic_dim,
            "act_dim": task_env.ACTION_DIM,
        }
        torch.save(checkpoint, path)

    # Learning-curve checkpoints, in policy.pt's format, every `checkpoint_min` minutes of training.
    checkpoint_min = float(os.environ.get("AR_CHECKPOINT_MIN", "10"))
    checkpoint_dir = os.path.join(out_dir, "checkpoints")
    os.makedirs(checkpoint_dir, exist_ok=True)
    next_checkpoint = 1
    start = time.perf_counter()
    iteration = 0
    while time.perf_counter() - start < budget_s:
        iteration += 1
        episode_success: list[Tensor] = []
        with torch.no_grad():
            for t in range(steps):
                model.norm.update(observation)
                state = privileged_state(critic_observation, obs_dim)
                model.state_norm.update(state)
                states[t] = model.state_norm(state)
                model.critic_norm.update(critic_observation)
                normalised = model.norm(observation)
                critic_normalised = model.critic_norm(critic_observation)
                scenario = scenario_index(critic_observation)
                dist = model.dist(normalised, object_group(scenario))
                action = dist.sample()
                value = model.value(critic_normalised, scenario)
                critic_observations[t] = critic_normalised
                result = env.step(action)
                observations[t], actions[t], values[t], scenarios[t] = normalised, action, value, scenario
                log_probs[t] = dist.log_prob(action).sum(-1)
                # Time limits are bootstrapped with the value of the pre-step state.
                rewards[t] = result.reward + gammas[scenario] * value * result.truncated.float()
                dones[t] = (result.terminated | result.truncated).float()
                if "episode" in result.info:
                    episode_success.append(result.info["episode"]["success"])
                observation, critic_observation = result.obs["policy"], result.obs["critic"]
            next_value = model.value(model.critic_norm(critic_observation), scenario_index(critic_observation))
            advantages = torch.zeros_like(rewards)
            running = torch.zeros_like(next_value)
            for t in reversed(range(steps)):
                nonterminal = 1.0 - dones[t]
                gamma = gammas[scenarios[t]]
                delta = rewards[t] + gamma * next_value * nonterminal - values[t]
                running = delta + gamma * config.gae_lambda * nonterminal * running
                advantages[t] = running
                next_value = values[t]
            returns = advantages + values
            # The exact object state `aux_horizon` steps ahead, where the episode is still running then.
            horizon = config.aux_horizon
            future_states = torch.zeros_like(states)
            future_valid = torch.zeros(steps, n, device=device)
            future_states[: steps - horizon] = states[horizon:]
            for t in range(steps - horizon):
                future_valid[t] = (1.0 - dones[t : t + horizon]).prod(0)

        batch = steps * n
        flat = (
            scenarios.reshape(batch),
            states.reshape(batch, -1),
            future_states.reshape(batch, -1),
            future_valid.reshape(batch),
            observations.reshape(batch, -1),
            critic_observations.reshape(batch, -1),
            actions.reshape(batch, -1),
            log_probs.reshape(batch),
            advantages.reshape(batch),
            returns.reshape(batch),
        )
        minibatch = batch // config.minibatches
        kl_sum, updates = 0.0, 0
        for _ in range(config.epochs):
            permutation = torch.randperm(batch, device=device)
            for i in range(config.minibatches):
                index = permutation[i * minibatch : (i + 1) * minibatch]
                (
                    scenario_b,
                    state_b,
                    future_b,
                    future_valid_b,
                    obs_b,
                    critic_obs_b,
                    act_b,
                    old_log_prob,
                    adv_b,
                    ret_b,
                ) = (x[index] for x in flat)
                group_b = object_group(scenario_b)
                dist, aux = model.dist_and_aux(obs_b, group_b)
                group_logit = model.group_classifier(obs_b).squeeze(-1)
                group_loss = nn.functional.binary_cross_entropy_with_logits(group_logit, group_b.float())
                group_accuracy = ((group_logit > 0).long() == group_b).float().mean().item()
                current_error = (aux[:, :PRIVILEGED_STATE] - state_b).pow(2).mean(-1)
                future_error = (aux[:, PRIVILEGED_STATE:] - future_b).pow(2).mean(-1)
                future_loss = (future_error * future_valid_b).sum() / future_valid_b.sum().clamp(min=1)
                aux_loss = current_error.mean() + future_loss
                log_ratio = dist.log_prob(act_b).sum(-1) - old_log_prob
                ratio = log_ratio.exp()
                adv_b = (adv_b - adv_b.mean()) / (adv_b.std() + 1e-8)
                policy_loss = -torch.min(ratio * adv_b, ratio.clamp(1 - config.clip, 1 + config.clip) * adv_b).mean()
                value_loss = (model.value(critic_obs_b, scenario_b) - ret_b).pow(2).mean()
                entropy = dist.entropy().sum(-1).mean()
                loss = (
                    policy_loss
                    + config.vf_coef * value_loss
                    - config.ent_coef * entropy
                    + config.aux_coef * aux_loss
                    + group_loss
                )
                if not torch.isfinite(loss):
                    raise FloatingPointError("non-finite loss")
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
                optimizer.step()
                with torch.no_grad():
                    kl = ((ratio - 1) - log_ratio).mean().item()
                adapt_learning_rate(optimizer, kl, config)
                kl_sum += kl
                updates += 1
        elapsed_min = (time.perf_counter() - start) / 60
        if elapsed_min >= next_checkpoint * checkpoint_min:
            next_checkpoint = int(elapsed_min // checkpoint_min) + 1
            minutes = round((next_checkpoint - 1) * checkpoint_min)
            save_policy(os.path.join(checkpoint_dir, f"policy_t{minutes:03d}.pt"))
        if iteration % 20 == 0:
            success = torch.cat(episode_success).mean().item() if episode_success else float("nan")
            print(
                f"iter {iteration} minutes {(time.perf_counter() - start) / 60:.1f} steps {iteration * batch:,} "
                f"success {success:.3f} kl {kl_sum / updates:.4f} lr {optimizer.param_groups[0]['lr']:.2e} "
                f"std {model.log_std.exp().mean().item():.3f} group accuracy {group_accuracy:.4f}",
                flush=True,
            )
    env.close()
    save_policy(os.path.join(out_dir, "policy.pt"))
    print(f"trained {iteration} iterations in {(time.perf_counter() - start) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    train(
        Config(),
        budget_s=float(os.environ.get("AR_TIME_BUDGET", "60")),
        seed=int(os.environ.get("AR_SEED", "0")),
        out_dir=os.environ.get("AR_OUT_DIR", "artifacts"),
    )
