"""Offline fixture demonstrations. The script knows the disturbance time, the student never sees it."""

from contextlib import closing

import torch
from carry import world
from torch import Tensor


def ramp(elapsed: Tensor, start: float, rise: float, end: float, fall: float) -> Tensor:
    return torch.minimum((elapsed - start) / rise, (end - elapsed) / fall).clamp(0, 1)


def brace_drawer(action: Tensor, elapsed: Tensor) -> Tensor:
    """Move the forearm under the post, free the fingers, and return to the pull."""
    out = action.clone()
    # The pan joint maps ±1.92 rad to ±1 in action space.
    pan = torch.full_like(action[:, 0], 0.464 / 1.92)
    out[:, 0] = torch.lerp(action[:, 0], pan, ramp(elapsed, 4.55, 10, 42, 12))
    out[:, 5] = torch.lerp(action[:, 5], torch.full_like(action[:, 5], -0.187), ramp(elapsed, -1, 3, 49, 7))
    for joint, target in ((1, -0.002), (2, -0.188)):
        out[:, joint] = torch.lerp(
            action[:, joint], torch.full_like(action[:, joint], target), ramp(elapsed, 1, 6, 46, 8)
        )
    return out


def door_actions(plan: Tensor, tick: Tensor, direction: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Clear the handle, block downstream of the crossing, regrasp and replay a compressed pull."""
    t = torch.arange(len(plan))[:, None]
    u = t - tick
    above = plan.new_tensor([0, -0.62, -0.16, 1.27, 0, 0.90])
    high = plan.new_tensor([0, -1.18, 0.34, 1.2, 0, 0.20])
    stop = plan.new_tensor([0.15, -0.47, 0.795, 0.84, 0, 0.04]).repeat(len(tick), 1)
    stop[:, 0] *= direction
    high_path = torch.lerp(above, high, ramp(u, 7, 6, 85, 8)[:, :, None])
    block = torch.lerp(high_path, stop, ramp(u, 13, 11, 68, 12)[:, :, None])
    pull = plan[((u - 90) * 1.9 + 48).long().clamp(0, 489), torch.arange(len(tick))].clone()
    pull[:, :, 0] -= 0.05
    with closing(world(1)) as sim:
        return (
            sim.action_of(block),
            ramp(u, -1, 6, 95, 14),
            sim.action_of(pull),
            torch.minimum((u - 66) / 20, (516 - t) / 30).clamp(0, 1),
        )
