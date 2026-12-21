"""Fixed-update intervention study. Edit the schedule or PPO settings for a new trial."""

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

import torch
from curriculum import Learner, collect_episode, expert, learn, optimizer_for
from demonstrations import imitation_loss, load_data
from elbows_learn.rl import MLPPolicy, PPOConfig
from elbows_learn.rl.ppo_training import Rollout, advantages_and_returns
from intervention import CACHE, DEVICE, Actor, make_worlds
from probe import Handoff, HandoffSimulationError, replay_handoff

from elbows_sim import TaskEnv

METHOD = "competence"
FOCUSED = False
INITIAL_STD = 0.08
BATCHES = 40
WORLDS = 2048
FADE = 28
DEMO_DIR = "paired-20261221-a"
WARM_HASH = "f70bc99b14558c68d4e216b861e733c1b5a59ffe80919feeea2f034e57e2d0bf"
EXAMPLES_HASH = "745702eb2127ce296d736a77ea295d85e555b2ed64557105cee8c57101e43e84"


def demo_weight(method: str, batch: int) -> float:
    # Fixed-variance Gaussian negative log likelihood up to an additive constant.
    if method != "dapg":
        return 0.0
    return 0.1 * max(0.0, 1 - batch / FADE) / (2 * INITIAL_STD**2)


def learn_with_demos(
    model: Learner,
    optimizer: torch.optim.Optimizer,
    data: Rollout,
    cfg: PPOConfig,
    examples: torch.Tensor,
    weight: float,
    generator: torch.Generator,
) -> dict:
    """Full-episode PPO with a separate batch of demonstrations for each actor update.

    The shared PPO update accepts labels only at on-policy observations. Here the
    expert states come from a fixed dataset and never enter PPO ratios, GAE or values.
    """
    if not data.dones[-1].all() or data.dones[:-1].any() or cfg.rollout_steps != len(data.rewards):
        raise RuntimeError("Expected complete synchronous episodes")
    advantages, returns = advantages_and_returns(model, data, data.observations[-1], cfg)
    observations = data.observations.flatten(0, 1)
    actions = data.actions.flatten(0, 1)
    old_logp = data.log_probs.flatten()
    size = len(observations) // cfg.minibatches
    totals = torch.zeros(5, device=observations.device)
    for epoch in range(cfg.epochs):
        order = torch.randperm(len(observations), device=observations.device)
        epoch_kl = 0.0
        for idx in order[: size * cfg.minibatches].view(cfg.minibatches, size):
            x = observations[idx]
            dist = model.dist(x)
            log_ratio = dist.log_prob(actions[idx]).sum(-1) - old_logp[idx]
            ratio = log_ratio.exp()
            adv = advantages.flatten()[idx]
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)
            clipped = ratio.clamp(1 - cfg.clip, 1 + cfg.clip)
            pg = -torch.minimum(ratio * adv, clipped * adv).mean()
            vf = (model.value(x) - returns.flatten()[idx]).square().mean()
            entropy = dist.entropy().sum(-1).mean()
            bc = imitation_loss(model.actor, examples, 1024, generator) if weight else pg.new_zeros(())
            loss = pg + cfg.vf_coef * vf - cfg.ent_coef * entropy + weight * bc
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite demonstration-augmented loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([*model.actor.parameters(), model.log_std], cfg.max_grad_norm)
            torch.nn.utils.clip_grad_norm_(model.critic.parameters(), cfg.critic_max_grad_norm)
            optimizer.step()
            with torch.no_grad():
                kl = (ratio - 1 - log_ratio).mean()
                totals += torch.stack((pg, vf, entropy, kl, bc))
                epoch_kl += kl.item()
        if cfg.target_kl is not None and epoch_kl / cfg.minibatches > cfg.target_kl:
            break
    means = (totals / ((epoch + 1) * cfg.minibatches)).tolist()
    stats = dict(zip(("pg_loss", "vf_loss", "entropy", "approx_kl", "demo_loss"), means, strict=True))
    return dict(stats, epochs=epoch + 1, demo_weight=weight)


@dataclass
class ReverseCurriculum:
    """Move from 200 ms of interception to launch, then to a fully independent start."""

    ticks: int | None = 10
    streak: int = 0

    @property
    def strength(self) -> float:
        # Invert Schedule.make's map from reverse strength to post-launch ticks.
        return 0.0 if self.ticks is None else 0.25 + 0.75 * self.ticks / 100

    def check(self, env: TaskEnv, tracker: MLPPolicy, catcher: MLPPolicy, actor: Actor, seed: int) -> dict:
        if self.ticks is None:
            raise ValueError("Already training from reset")
        try:
            baseline = replay_handoff(env, tracker, catcher, None, seed, self.ticks)
            candidate = replay_handoff(env, tracker, catcher, actor, seed, self.ticks)
        except HandoffSimulationError as error:
            # Discard the entire paired check. Never advance on a partial batch.
            self.streak = 0
            return {"ticks": self.ticks, "simulation_failure": str(error), "streak": 0, "next_ticks": self.ticks}
        return self.assess(candidate, baseline)

    def assess(self, candidate: Handoff, tracker: Handoff) -> dict:
        # Only credit the policy for a first contact followed by a sustained full success.
        if self.ticks is None:
            raise ValueError("Already training from reset")
        eligible = ~(candidate.prior | tracker.prior)
        n = int(eligible.sum())
        saves = int((candidate.new_saves & eligible).sum())
        baseline = int((tracker.new_saves & eligible).sum())
        passed = n >= 128 and 2 * saves >= n and 10 * (saves - baseline) >= n
        self.streak = self.streak + 1 if passed else 0
        stats = {
            "ticks": self.ticks,
            "eligible": n,
            "prior_contacts": int((~eligible).sum()),
            "new_contacts": int((candidate.touched & eligible).sum()),
            "saves": saves,
            "tracker_saves": baseline,
            "streak": self.streak,
        }
        if self.streak == 2:
            self.ticks = self.ticks - 2 if self.ticks else None
            self.streak = 0
        stats["next_ticks"] = self.ticks
        return stats


def strength_at(method: str, batch: int, focused: bool) -> float:
    """Amount of training help for this zero-based batch."""
    if method == "plain":
        return 0.0
    if not focused:
        return max(0.0, 1 - batch / FADE)
    # Concentrate the first 21 updates where the initialized actor begins missing.
    start, knee = {"reverse": (0.5875, 0.25), "residual": (0.82, 0.45)}[method]
    if batch < 21:
        return start + (knee - start) * batch / 21
    return knee * max(0.0, (FADE - batch) / (FADE - 21))


def ppo_config(horizon: int) -> PPOConfig:
    # GAE iterates over cfg.rollout_steps, even for full synchronous episodes.
    return PPOConfig(
        rollout_steps=horizon,
        epochs=3,
        minibatches=48,
        lr=1e-4,
        critic_lr=5e-4,
        critic_max_grad_norm=1.0,
        gamma=0.995,
        gae_lambda=0.97,
        target_kl=0.015,
    )


def collect_complete_batch(env, model, tracker, catcher, method: str, strength: float, seed: int):
    """Retry the same resets on a simulator truncation. Never learn from a partial rollout."""
    for attempt in range(3):
        try:
            data, valid, stats = collect_episode(env, model, tracker, catcher, method, strength, seed)
        except RuntimeError as error:
            # The frozen collector raises this specific error for TaskEnv.truncated.
            if str(error) != "Simulation failure during synchronous rollout" or attempt == 2:
                raise
            print(f"Discarded truncated rollout for seed {seed}, retry {attempt + 1}", flush=True)
            continue
        stats["rollout_retries"] = attempt
        return data, valid, stats
    raise AssertionError("Unreachable")


def train(seed: int, out: Path, budget_s: float) -> None:
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    tracker, catcher = expert("tracker"), expert("catcher")
    env = make_worlds(WORLDS)
    model = Learner(tracker, std=INITIAL_STD).to(DEVICE)
    use_demos = METHOD in ("bc_ppo", "dapg")
    examples = load_data(DEMO_DIR, WARM_HASH, EXAMPLES_HASH, model.actor) if use_demos else None
    demo_rng = torch.Generator(device=DEVICE).manual_seed(seed + 80000)
    cfg = ppo_config(env.task.max_episode_steps)
    opt = optimizer_for(model, cfg, tracker_lr=1e-7)
    gate = ReverseCurriculum() if METHOD == "competence" else None
    rollout_method = "plain" if use_demos else ("reverse" if gate else METHOD)
    try:
        # Compile kernels before timing the matched training batches.
        env.reset(seed=seed)
        for _ in range(3):
            env.step(env.task.previous_action)
        start = time.monotonic()
        learner_steps = 0
        for i in range(BATCHES):
            strength = gate.strength if gate else strength_at(rollout_method, i, FOCUSED)
            data, valid, stats = collect_complete_batch(
                env, model, tracker, catcher, rollout_method, strength, seed * 10000 + 1000 + i
            )
            if cfg.rollout_steps != len(data.rewards):
                raise RuntimeError("GAE must cover every tick of the collected episode")
            if examples is None:
                stats.update(learn(model, opt, data, valid, cfg))
            else:
                if not valid.all():
                    raise RuntimeError("Demonstration trials require autonomous rollouts")
                stats.update(learn_with_demos(model, opt, data, cfg, examples, demo_weight(METHOD, i), demo_rng))
            learner_steps += stats["learner_steps"]
            del data, valid
            if gate and gate.ticks is not None and ((i + 1) % 3 == 0 or i + 1 == BATCHES):
                # Fresh matched starts outside training and scoring. No probe sample enters PPO.
                check_seed = 1000000 + seed * 10000 + i
                stats["handoff"] = gate.check(env, tracker, catcher, model.actor, check_seed)
            elapsed = time.monotonic() - start
            print(
                json.dumps(dict(batch=i + 1, method=METHOD, strength=strength, seconds=round(elapsed, 1), **stats)),
                flush=True,
            )
            if elapsed > budget_s and i + 1 < BATCHES:
                raise RuntimeError("Incomplete fixed-update trial")
        # A failed competence check must never force an earlier handoff to meet a deadline.
        # All methods export only the actor, evaluated unaided from reset.
        if gate is None and (strength != 0 or FADE > BATCHES - 10):
            raise ValueError("Require at least ten final batches without assistance")
        state = model.actor.state_dict()
        torch.save(state, out / "policy.pt")
        if DEVICE.type == "cuda":
            # The default runner removes temporary artifacts after scoring.
            path = CACHE / "actors" / f"{METHOD}-s{seed}-{uuid4().hex[:10]}.pt"
            path.parent.mkdir(exist_ok=True, parents=True)
            torch.save(state, path)
            print("saved", path, "learner_steps", learner_steps, flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    train(int(os.environ["AR_SEED"]), Path(os.environ["AR_OUT_DIR"]), float(os.environ["AR_TIME_BUDGET"]))
