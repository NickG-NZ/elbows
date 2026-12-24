"""Fork an early roll partway through a diversion. All branches use live physics."""

from dataclasses import replace

import torch
from carry_crossing import Crossing
from carry_mixed_data import early_crossings

BRAKE_CASES = ("stop", "pass", "braked", "still")


def brake_trials(seed: int, count: int, *, demonstration: bool = False) -> Crossing:
    """Replace the slow control with the same fast approach followed by an external stop."""
    batch = early_crossings(seed, count, demonstration=demonstration)
    stopped = slice(count * 2, count * 3)
    batch.trials.speed[stopped] = batch.trials.speed[:count]
    batch.delta[stopped] = batch.delta[:count]
    delay = torch.randint(23, 29, (count,), generator=torch.Generator().manual_seed(seed + 2))
    brake = torch.full_like(batch.trials.tick, -1)
    brake[stopped] = batch.trials.tick[stopped] + delay
    return replace(batch, brake_tick=brake)


def response(
    batch: Crossing, trace: dict[str, torch.Tensor], metrics: dict[str, torch.Tensor]
) -> dict[str, torch.Tensor]:
    """Compare the same keep goal before and after braking. Exclude physical deflection."""
    assert batch.brake_tick is not None
    n = len(batch.trials.tick) // 4
    brake = batch.brake_tick[2 * n : 3 * n]
    time = torch.arange(len(trace["command"]))[:, None]
    moving, passing, stopped, _ = trace["command"].chunk(4, dim=1)
    diff = (moving - stopped).abs().amax(-1)
    prefix = time < brake
    if (diff[prefix] > 1e-5).any():
        raise ValueError("Braked and continuing rolls differ before the second impulse")
    diverted = (moving[:, :, :5] - passing[:, :, :5]).abs().amax(-1)
    before = prefix & (time >= batch.trials.tick[:n])
    peak = torch.where(before, diverted, 0).amax(0)
    # Only compare control before either world first touches the cylinder.
    touch = trace["forearm_contact"] | trace["jaw_contact"] | trace["other_contact"]
    seen = touch.unflatten(0, (len(time), -1)).any(1).cummax(0).values
    clear = ~(seen[:, :n] | seen[:, 2 * n : 3 * n])
    changed = torch.where(~prefix & (time < brake + 10) & clear, diff, 0).amax(0)
    uninterrupted = metrics["success"][2 * n : 3 * n] & ~metrics["set_down_and_regrasp"][2 * n : 3 * n]
    cancelled = (peak > 0.03) & (changed > 0.03) & uninterrupted
    return {
        "diversion_rad": peak,
        "response_rad": changed,
        "cancelled": cancelled,
        "stop_and_cancel": cancelled & metrics["success"][:n],
    }
