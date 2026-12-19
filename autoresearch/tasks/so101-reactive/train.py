"""Train a reactive SO-101 policy with PPO within the time budget, and save it for eval.py. Editable.

Baseline: elbows_learn's PPO as `so101_reactive_ppo_v3` runs it. 16,384 MuJoCo Warp worlds, 32-step rollouts,
5 epochs of 4 minibatches, a 256x256 ELU actor and critic on the "policy" observation (running mean/std
normalisation), a learning rate adapted to hold the approximate KL near 0.01, entropy bonus 0.001.
Actor and critic see the current policy observation and, from the `history - 1` before it, only the entries that
move (joint positions, object position, velocity, angular velocity and up axis), normalised per frame. A new
episode's history starts filled with its first observation.

Contract with eval.py: write `$AR_OUT_DIR/policy.pt`, and define `load_policy(path, device)` returning an object with
`act(observation)` (the "policy" observation, [n, 54] -> actions [n, 6]) and `reset(env_ids)`. Train within
`$AR_TIME_BUDGET` seconds of training-loop time; the harness kills the step at the task's timeout.
"""

from __future__ import annotations

import math
import os
import time
from dataclasses import asdict, dataclass

import env as task_env
import torch
from torch import Tensor, nn


@dataclass
class Config:
    num_envs: int = 16384
    rollout_steps: int = 32
    epochs: int = 5
    minibatches: int = 4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip: float = 0.2
    lr: float = 1e-3
    desired_kl: float = 0.01
    lr_bounds: tuple[float, float] = (1e-5, 1e-2)
    ent_coef: float = 0.001
    vf_coef: float = 0.5
    max_grad_norm: float = 1.0
    hidden: tuple[int, ...] = (256, 256)
    init_log_std: float = -1.0
    history: int = 5  # policy observations remembered (0.1 s at 50 Hz)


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


# Policy-observation entries kept from past frames: joint positions (0-5) and the object's position, velocity, angular
# velocity and up axis (21-32).
MOVING = [*range(6), *range(21, 33)]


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


class ObservationHistory:
    """The last `length` observations of each world; a world marked fresh restarts from its next observation."""

    def __init__(self, length: int):
        self.length = length
        self.frames: Tensor | None = None
        self.fresh: Tensor | None = None

    def reset(self, env_ids: Tensor) -> None:
        if self.fresh is not None:
            self.fresh[env_ids] = True

    def push(self, observation: Tensor) -> Tensor:
        """Add the newest observation; returns the history [n, length, dim], oldest first."""
        if self.frames is None or self.frames.shape[0] != observation.shape[0]:
            self.frames = observation[:, None].repeat(1, self.length, 1)
            self.fresh = torch.zeros(observation.shape[0], dtype=torch.bool, device=observation.device)
            return self.frames
        self.frames = torch.cat([self.frames[:, 1:], observation[:, None]], dim=1)
        if self.fresh.any():
            self.frames[self.fresh] = observation[self.fresh, None].expand(-1, self.length, -1)
            self.fresh[:] = False
        return self.frames


class ActorCritic(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, config: Config):
        super().__init__()
        self.norm = RunningNorm(obs_dim)
        inputs = obs_dim + (config.history - 1) * len(MOVING)
        self.actor = mlp(inputs, config.hidden, act_dim, out_gain=0.01)
        self.critic = mlp(inputs, config.hidden, 1, out_gain=1.0)
        self.log_std = nn.Parameter(torch.full((act_dim,), config.init_log_std))

    def dist(self, x: Tensor) -> torch.distributions.Normal:
        return torch.distributions.Normal(self.actor(x), self.log_std.exp().expand(x.shape[0], -1))

    def value(self, x: Tensor) -> Tensor:
        return self.critic(x).squeeze(-1)

    def stack(self, frames: Tensor) -> Tensor:
        """The networks' input from a history [n, length, dim]: the newest frame, then past frames' moving entries."""
        normalised = self.norm(frames)
        return torch.cat([normalised[:, -1], normalised[:, :-1, MOVING].flatten(1)], dim=-1)


class Policy:
    """The deterministic actor, for eval.py."""

    def __init__(self, model: ActorCritic, history: int):
        self.model = model.eval()
        self.history = ObservationHistory(history)

    @torch.no_grad()
    def act(self, observation: Tensor) -> Tensor:
        return self.model.actor(self.model.stack(self.history.push(observation))).clamp(-1, 1)

    def reset(self, env_ids: Tensor) -> None:
        self.history.reset(env_ids)


def load_policy(path: str, device: torch.device) -> Policy:
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    config = Config(**checkpoint["config"])
    model = ActorCritic(checkpoint["obs_dim"], checkpoint["act_dim"], config)
    model.load_state_dict(checkpoint["state_dict"])
    return Policy(model.to(device), config.history)


def adapt_learning_rate(optimizer: torch.optim.Optimizer, kl: float, config: Config) -> None:
    for group in optimizer.param_groups:
        if kl > 2 * config.desired_kl:
            group["lr"] = max(group["lr"] / 1.5, config.lr_bounds[0])
        elif kl < config.desired_kl / 2:
            group["lr"] = min(group["lr"] * 1.5, config.lr_bounds[1])


def train(config: Config, budget_s: float, seed: int, out_dir: str) -> None:
    torch.manual_seed(seed)
    device = task_env.device()
    env = task_env.make_env(config.num_envs, seed)
    obs_dim = env.spec.observations["policy"].shape[0]
    model = ActorCritic(obs_dim, task_env.ACTION_DIM, config).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr)
    steps, n = config.rollout_steps, config.num_envs
    observations = torch.zeros(steps, n, obs_dim + (config.history - 1) * len(MOVING), device=device)
    actions = torch.zeros(steps, n, task_env.ACTION_DIM, device=device)
    log_probs, rewards, dones, values = (torch.zeros(steps, n, device=device) for _ in range(4))

    observation = env.reset(seed=seed)["policy"]
    history = ObservationHistory(config.history)
    frames = history.push(observation)
    start = time.perf_counter()
    iteration = 0
    while time.perf_counter() - start < budget_s:
        iteration += 1
        episode_success: list[Tensor] = []
        with torch.no_grad():
            for t in range(steps):
                model.norm.update(observation)
                normalised = model.stack(frames)
                dist = model.dist(normalised)
                action = dist.sample()
                value = model.value(normalised)
                result = env.step(action)
                observations[t], actions[t], values[t] = normalised, action, value
                log_probs[t] = dist.log_prob(action).sum(-1)
                # Time limits are bootstrapped with the value of the pre-step state.
                rewards[t] = result.reward + config.gamma * value * result.truncated.float()
                dones[t] = (result.terminated | result.truncated).float()
                if "episode" in result.info:
                    episode_success.append(result.info["episode"]["success"])
                observation = result.obs["policy"]
                history.reset(dones[t].bool().nonzero().squeeze(-1))
                frames = history.push(observation)
            next_value = model.value(model.stack(frames))
            advantages = torch.zeros_like(rewards)
            running = torch.zeros_like(next_value)
            for t in reversed(range(steps)):
                nonterminal = 1.0 - dones[t]
                delta = rewards[t] + config.gamma * next_value * nonterminal - values[t]
                running = delta + config.gamma * config.gae_lambda * nonterminal * running
                advantages[t] = running
                next_value = values[t]
            returns = advantages + values

        batch = steps * n
        flat = (
            observations.reshape(batch, -1),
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
                obs_b, act_b, old_log_prob, adv_b, ret_b = (x[index] for x in flat)
                dist = model.dist(obs_b)
                log_ratio = dist.log_prob(act_b).sum(-1) - old_log_prob
                ratio = log_ratio.exp()
                adv_b = (adv_b - adv_b.mean()) / (adv_b.std() + 1e-8)
                policy_loss = -torch.min(ratio * adv_b, ratio.clamp(1 - config.clip, 1 + config.clip) * adv_b).mean()
                value_loss = (model.value(obs_b) - ret_b).pow(2).mean()
                entropy = dist.entropy().sum(-1).mean()
                loss = policy_loss + config.vf_coef * value_loss - config.ent_coef * entropy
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
        if iteration % 20 == 0:
            success = torch.cat(episode_success).mean().item() if episode_success else float("nan")
            print(
                f"iter {iteration} minutes {(time.perf_counter() - start) / 60:.1f} steps {iteration * batch:,} "
                f"success {success:.3f} kl {kl_sum / updates:.4f} lr {optimizer.param_groups[0]['lr']:.2e} "
                f"std {model.log_std.exp().mean().item():.3f}",
                flush=True,
            )
    env.close()
    torch.save(
        {
            "state_dict": model.state_dict(),
            "config": asdict(config),
            "obs_dim": obs_dim,
            "act_dim": task_env.ACTION_DIM,
        },
        os.path.join(out_dir, "policy.pt"),
    )
    print(f"trained {iteration} iterations in {(time.perf_counter() - start) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    train(
        Config(),
        budget_s=float(os.environ.get("AR_TIME_BUDGET", "60")),
        seed=int(os.environ.get("AR_SEED", "0")),
        out_dir=os.environ.get("AR_OUT_DIR", "artifacts"),
    )
