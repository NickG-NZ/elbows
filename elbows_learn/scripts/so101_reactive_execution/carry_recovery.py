"""Reverse curriculum for upright placement after a live diversion and regrasp."""

from dataclasses import replace

import torch
from carry import SUBSTEPS, Trials, transfer
from carry_actor import INPUT_DIM
from carry_choice import duplicate
from carry_crossing import Crossing, outcomes, run
from carry_mixed_data import early_crossings
from carry_ppo import finish
from carry_unified import UnifiedActor
from elbows_learn.rl.ppo import ActorCritic
from elbows_learn.rl.ppo_training import Rollout
from torch import Tensor


def stop_trials(seed: int, count: int) -> Crossing:
    """Keep only the continuing, protect-the-cylinder branches for concentrated practice."""
    batch = early_crossings(seed, count)
    return replace(
        batch,
        trials=Trials(batch.trials.tick[:count], batch.trials.speed[:count]),
        initial=batch.initial[:count],
        delta=batch.delta[:count],
        pass_goal=batch.pass_goal[:count],
    )


def suffix(data: Rollout, start: int, eligible: Tensor) -> Rollout:
    """Discard the entire assisted prefix before computing advantages or policy ratios."""
    if not 0 <= start < len(data.rewards):
        raise ValueError("Handoff must leave at least one action")
    if not eligible.any():
        raise RuntimeError("No supported handoffs in this batch")
    return Rollout(
        *(
            x[start:, eligible]
            for x in (data.observations, data.actions, data.log_probs, data.rewards, data.dones, data.values)
        )
    )


@torch.no_grad()
def practice(
    model: ActorCritic, reference: UnifiedActor, start: int, seed: int, count: int
) -> tuple[Rollout, dict[str, Tensor]]:
    """Advance real physics from reset. No action replay, inferred servo state or pose resets."""
    if count < 2 or count % 2:
        raise ValueError("Expected pairs of starts")
    batch = duplicate(stop_trials(seed, count // 2))
    data = Rollout.allocate(len(transfer()), count, model.actor.input_dim, 6, torch.device("cpu"))
    tick = 0

    def act(obs: Tensor) -> Tensor:
        nonlocal tick
        t = tick
        tick += 1
        if t < start:
            return reference(obs[:, :INPUT_DIM])
        dist = model.dist(obs)
        # Each action has its own policy's Gaussian distribution. Match starts
        # and negate the innovations in adjacent worlds to reduce sampling noise.
        noise = torch.randn(count // 2, 6)
        action = dist.mean + dist.stddev * torch.stack((noise, -noise), 1).flatten(0, 1)
        data.observations[t] = obs
        data.actions[t] = action
        data.log_probs[t] = dist.log_prob(action).sum(-1)
        data.values[t] = model.value(obs)
        return action

    log = run(batch, act, rotation=model.actor.rotation is not None)
    if tick != len(data.rewards):
        raise RuntimeError("Incomplete recovery episode")
    metrics = outcomes(batch, log, stop_only=True)
    finish(data, metrics, upright=True)
    eligible = torch.ones(count, dtype=torch.bool)
    if start:
        eligible &= ~data.dones[start - 1].bool()
        if start >= 400:
            # The prefix must have physically put down and picked up the block again.
            end = start * SUBSTEPS
            airborne = log["gripped"][:end] & ~log["on_table"][:end]
            released = airborne.cummax(0).values & log["table_only"][:end]
            eligible &= released.any(0) & airborne[-SUBSTEPS:].all(0)
    return suffix(data, start, eligible), {k: v[eligible] for k, v in metrics.items()}
