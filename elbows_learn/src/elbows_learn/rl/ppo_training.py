"""PPO's training loop, with the guards a long run needs.

Each iteration collects a rollout from every env, computes advantages (GAE), and updates the actor-critic for
`epochs` passes, stopping the passes early once the policy's approximate KL from the rollout policy exceeds
`target_kl`; with `desired_kl`, the learning rate adapts to hold the KL near it. Every `eval_every` iterations, `evaluate` scores the deterministic policy (success rate, then return)
and `checkpoint` saves the latest and the best so far; after `patience` evaluations without a better score training
stops, as it does after `max_minutes`. A non-finite loss stops training at once, before the update that would spread
it into the weights.

Each logged row holds the iteration's averages: policy and value losses, entropy, approximate KL, the fraction of
clipped ratios, the value function's explained variance, the update epochs run, and finished episodes' stats
(`ep_*`); evaluation rows also hold `eval_*`.

Truncated episodes are bootstrapped with the value of the pre-step state, the same approximation Isaac Lab's
rsl_rl uses. It works with auto-resetting envs that don't expose the final observation.
"""

from __future__ import annotations

import copy
import math
import time
from collections.abc import Callable
from dataclasses import dataclass

import torch
from jaxtyping import Float
from torch import Tensor, nn

from elbows_sim import VecEnv

from .ppo import ActorCritic, MLPPolicy, PPOConfig

# Scores a policy, e.g. by running deterministic episodes: {"success": ..., "return": ..., ...}.
Evaluate = Callable[[MLPPolicy], dict[str, float]]
# Saves a policy under a name: "latest" or "best".
Checkpoint = Callable[[MLPPolicy, str], None]


@dataclass
class TrainResult:
    # The best evaluated policy, or the last one if none was evaluated.
    policy: MLPPolicy
    # "finished", "plateau" or "non-finite loss".
    stop_reason: str
    iterations: int
    # The best evaluation's stats, if any.
    best_eval: dict[str, float] | None


@dataclass
class Rollout:
    """One iteration's experience."""

    observations: Float[Tensor, "rollout_steps num_envs obs_dim"]
    actions: Float[Tensor, "rollout_steps num_envs act_dim"]
    log_probs: Float[Tensor, "rollout_steps num_envs"]
    rewards: Float[Tensor, "rollout_steps num_envs"]
    dones: Float[Tensor, "rollout_steps num_envs"]
    values: Float[Tensor, "rollout_steps num_envs"]
    # Mirror images of the observations (normalised) and actions, with `PPOConfig.mirror`.
    mirrored_observations: Float[Tensor, "rollout_steps num_envs obs_dim"] | None = None
    mirrored_actions: Float[Tensor, "rollout_steps num_envs act_dim"] | None = None

    @classmethod
    def allocate(
        cls, steps: int, num_envs: int, obs_dim: int, act_dim: int, device: torch.device, mirror: bool = False
    ) -> Rollout:
        def zeros(*shape: int) -> Tensor:
            return torch.zeros(steps, num_envs, *shape, device=device)

        rollout = cls(zeros(obs_dim), zeros(act_dim), zeros(), zeros(), zeros(), zeros())
        if mirror:
            rollout.mirrored_observations, rollout.mirrored_actions = zeros(obs_dim), zeros(act_dim)
        return rollout


class BestPolicy:
    """The best-scoring policy so far, and how many evaluations ago it was found."""

    def __init__(self, patience: int | None):
        self.patience = patience
        self.score: tuple[float, float] | None = None
        self.stats: dict[str, float] | None = None
        self.model: ActorCritic | None = None
        self.evaluations_since_best = 0

    def offer(self, stats: dict[str, float], model: ActorCritic) -> bool:
        """Keep a copy of `model` if `stats` beat the best so far; whether they did."""
        score = (stats.get("success", -math.inf), stats.get("return", -math.inf))
        if self.score is not None and score <= self.score:
            self.evaluations_since_best += 1
            return False
        self.score = score
        self.stats = stats
        self.model = copy.deepcopy(model)
        self.evaluations_since_best = 0
        return True

    @property
    def plateaued(self) -> bool:
        return self.patience is not None and self.evaluations_since_best >= self.patience


def collect(
    env: VecEnv, model: ActorCritic, rollout: Rollout, observation: Float[Tensor, "num_envs obs_dim"], cfg: PPOConfig
) -> tuple[Float[Tensor, "num_envs obs_dim"], dict[str, list[Float[Tensor, " finished"]]]]:
    """Fill `rollout` from `observation` on; the next observation and finished episodes' stats."""
    episode_stats: dict[str, list[Float[Tensor, " finished"]]] = {}
    with torch.no_grad():
        for t in range(cfg.rollout_steps):
            if cfg.mirror:
                mirrored = env.mirror_observation({cfg.obs_key: observation})[cfg.obs_key]
                model.norm.update(torch.cat([observation, mirrored]))  # symmetric statistics
            else:
                model.norm.update(observation)
            normalised = model.norm(observation)
            dist = model.dist(normalised)
            action = dist.sample()
            value = model.value(normalised)
            result = env.step(action)
            rollout.observations[t] = normalised
            rollout.actions[t] = action
            rollout.log_probs[t] = dist.log_prob(action).sum(-1)
            rollout.values[t] = value
            if cfg.mirror:
                assert rollout.mirrored_observations is not None and rollout.mirrored_actions is not None
                rollout.mirrored_observations[t] = model.norm(mirrored)
                rollout.mirrored_actions[t] = env.mirror_action(action)
            rollout.rewards[t] = result.reward + cfg.gamma * value * result.truncated.float()
            rollout.dones[t] = (result.terminated | result.truncated).float()
            for key, values in result.info.get("episode", {}).items():
                episode_stats.setdefault(key, []).append(values.float())
            observation = result.obs[cfg.obs_key]
    return observation, episode_stats


def advantages_and_returns(
    model: ActorCritic, rollout: Rollout, observation: Float[Tensor, "num_envs obs_dim"], cfg: PPOConfig
) -> tuple[Float[Tensor, "rollout_steps num_envs"], Float[Tensor, "rollout_steps num_envs"]]:
    """Generalised advantage estimates and value targets for the rollout."""
    with torch.no_grad():
        next_value = model.value(model.norm(observation))
        advantages = torch.zeros_like(rollout.rewards)
        running = torch.zeros_like(next_value)
        for t in reversed(range(cfg.rollout_steps)):
            nonterminal = 1.0 - rollout.dones[t]
            delta = rollout.rewards[t] + cfg.gamma * next_value * nonterminal - rollout.values[t]
            running = delta + cfg.gamma * cfg.gae_lambda * nonterminal * running
            advantages[t] = running
            next_value = rollout.values[t]
    return advantages, advantages + rollout.values


def update(
    model: ActorCritic,
    optimizer: torch.optim.Optimizer,
    rollout: Rollout,
    advantages: Float[Tensor, "rollout_steps num_envs"],
    returns: Float[Tensor, "rollout_steps num_envs"],
    cfg: PPOConfig,
) -> dict[str, float] | None:
    """PPO's clipped update over the rollout. Averages of its diagnostics, or None if a loss was non-finite (the
    update that would have used it is skipped)."""
    batch = rollout.rewards.numel()
    observations = rollout.observations.reshape(batch, -1)
    actions = rollout.actions.reshape(batch, -1)
    old_log_probs = rollout.log_probs.reshape(batch)
    flat_advantages = advantages.reshape(batch)
    flat_returns = returns.reshape(batch)
    if rollout.mirrored_observations is not None and rollout.mirrored_actions is not None:
        observations = torch.cat([observations, rollout.mirrored_observations.reshape(batch, -1)])
        actions = torch.cat([actions, rollout.mirrored_actions.reshape(batch, -1)])
        old_log_probs, flat_advantages, flat_returns = (
            x.repeat(2) for x in (old_log_probs, flat_advantages, flat_returns)
        )
        batch *= 2
    minibatch = batch // cfg.minibatches
    totals = {"pg_loss": 0.0, "vf_loss": 0.0, "entropy": 0.0, "approx_kl": 0.0, "clip_frac": 0.0}
    updates = 0
    epochs = 0
    for _ in range(cfg.epochs):
        epochs += 1
        permutation = torch.randperm(batch, device=observations.device)
        epoch_kl = 0.0
        for i in range(cfg.minibatches):
            index = permutation[i * minibatch : (i + 1) * minibatch]
            dist = model.dist(observations[index])
            log_ratio = dist.log_prob(actions[index]).sum(-1) - old_log_probs[index]
            ratio = log_ratio.exp()
            advantage = flat_advantages[index]
            advantage = (advantage - advantage.mean()) / (advantage.std() + 1e-8)
            clipped_ratio = ratio.clamp(1 - cfg.clip, 1 + cfg.clip)
            pg_loss = -torch.min(ratio * advantage, clipped_ratio * advantage).mean()
            vf_loss = (model.value(observations[index]) - flat_returns[index]).pow(2).mean()
            entropy = dist.entropy().sum(-1).mean()
            loss = pg_loss + cfg.vf_coef * vf_loss - cfg.ent_coef * entropy
            if not torch.isfinite(loss):
                return None
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
            optimizer.step()
            with torch.no_grad():
                approx_kl = ((ratio - 1) - log_ratio).mean().item()
            if cfg.desired_kl is not None:
                adapt_learning_rate(optimizer, approx_kl, cfg.desired_kl)
                totals["approx_kl"] += approx_kl
                totals["clip_frac"] += ((ratio - 1).abs() > cfg.clip).float().mean().item()
            totals["pg_loss"] += pg_loss.item()
            totals["vf_loss"] += vf_loss.item()
            totals["entropy"] += entropy.item()
            epoch_kl += approx_kl
            updates += 1
        if cfg.target_kl is not None and epoch_kl / cfg.minibatches > cfg.target_kl:
            break
    diagnostics = {key: round(total / updates, 4) for key, total in totals.items()}
    diagnostics["epochs"] = epochs
    return diagnostics


def adapt_learning_rate(optimizer: torch.optim.Optimizer, approx_kl: float, desired_kl: float) -> None:
    """Raise the learning rate by 1.5x when the KL is under half the desired value, lower it when over twice."""
    for group in optimizer.param_groups:
        if approx_kl > 2 * desired_kl:
            group["lr"] = max(group["lr"] / 1.5, 1e-5)
        elif approx_kl < desired_kl / 2:
            group["lr"] = min(group["lr"] * 1.5, 1e-2)


def explained_variance(values: Float[Tensor, "*batch"], returns: Float[Tensor, "*batch"]) -> float:
    """How much of the returns' variance the value function explains: 1 is perfect, 0 is no better than a mean."""
    variance = returns.var()
    if variance == 0:
        return math.nan
    return (1 - (returns - values).var() / variance).item()


def train_ppo(
    env: VecEnv,
    cfg: PPOConfig,
    log: Callable[[dict], None] = print,
    evaluate: Evaluate | None = None,
    checkpoint: Checkpoint | None = None,
) -> TrainResult:
    """Train for up to `cfg.total_steps` (see the module docstring for evaluation, checkpoints and stopping)."""
    device = env.device
    obs_dim = env.spec.observations[cfg.obs_key].shape[0]
    act_dim = env.spec.action_dim
    model = ActorCritic(obs_dim, act_dim, cfg.hidden, cfg.init_log_std).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    rollout = Rollout.allocate(cfg.rollout_steps, env.num_envs, obs_dim, act_dim, device, mirror=cfg.mirror)
    best = BestPolicy(cfg.patience)
    evaluating = evaluate is not None and cfg.eval_every > 0

    def run_evaluation(row: dict) -> None:
        assert evaluate is not None
        stats = evaluate(MLPPolicy(model, cfg.obs_key))
        model.train()
        row |= {f"eval_{key}": round(value, 4) for key, value in stats.items()}
        improved = best.offer(stats, model)
        row["eval_best"] = improved
        if checkpoint is not None:
            checkpoint(MLPPolicy(model, cfg.obs_key), "latest")
            if improved:
                checkpoint(MLPPolicy(model, cfg.obs_key), "best")
            model.train()

    def result(stop_reason: str, iterations: int) -> TrainResult:
        chosen = best.model if best.model is not None else model
        return TrainResult(MLPPolicy(chosen, cfg.obs_key), stop_reason, iterations, best.stats)

    observation = env.reset()[cfg.obs_key]
    iterations = max(1, cfg.total_steps // (cfg.rollout_steps * env.num_envs))
    start = time.perf_counter()
    for iteration in range(1, iterations + 1):
        observation, episode_stats = collect(env, model, rollout, observation, cfg)
        advantages, returns = advantages_and_returns(model, rollout, observation, cfg)
        steps = iteration * cfg.rollout_steps * env.num_envs
        row: dict = {"iter": iteration, "steps": steps, "sps": int(steps / (time.perf_counter() - start))}
        diagnostics = update(model, optimizer, rollout, advantages, returns, cfg)
        if diagnostics is None:
            row["stop"] = "non-finite loss"
            log(row)
            return result("non-finite loss", iteration)
        row |= diagnostics
        row["explained_var"] = round(explained_variance(rollout.values, returns), 4)
        row["std"] = round(model.log_std.exp().mean().item(), 3)
        row["lr"] = float(f"{optimizer.param_groups[0]['lr']:.3g}")
        row["minutes"] = round((time.perf_counter() - start) / 60, 2)
        row |= {f"ep_{key}": round(torch.cat(values).mean().item(), 3) for key, values in episode_stats.items()}
        out_of_time = cfg.max_minutes is not None and time.perf_counter() - start > cfg.max_minutes * 60
        last = iteration == iterations or out_of_time
        if evaluating and (iteration % cfg.eval_every == 0 or last):
            run_evaluation(row)
        if best.plateaued:
            row["stop"] = "plateau"
            log(row)
            return result("plateau", iteration)
        if out_of_time:
            row["stop"] = "time limit"
            log(row)
            return result("time limit", iteration)
        log(row)
    return result("finished", iterations)
