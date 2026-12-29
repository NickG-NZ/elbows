"""Offline overhead grasp and set-down for the cylindrical payload on the original carry plan."""

import torch
from torch import Tensor


def overhead_transfer(plan: Tensor) -> Tensor:
    """Keep the wrist roll fixed, easing jaw pressure after pickup to avoid squeezing the cylinder out."""
    if len(plan) != 721:
        raise ValueError("The overhead expert is specific to the original 721-tick transfer")
    above = plan.new_tensor([0.622, 0.236, -0.233, 1.566, -1.57, 0.52])
    pickup = plan.new_tensor([0.622, 0.303, 0.055, 1.212, -1.57, 0.52])
    above[0] += 0.018
    pickup[0] += 0.018
    pickup[2] -= 0.058
    grasp = pickup.clone()
    lift = above.clone()
    grasp[5] = lift[5] = -0.03
    over = plan.new_tensor([-0.868, 0.34, -0.373, 1.61, -1.57, -0.03])
    drop = plan.new_tensor([-0.868, 0.415, -0.114, 1.27, -1.57, -0.03])
    drop[:3] += plan.new_tensor([-0.075, 0.01, 0.02])
    released = drop.clone()
    withdraw = over.clone()
    released[5] = withdraw[5] = 0.52
    poses = [
        (30, above),
        (76, pickup),
        (92, pickup),
        (117, grasp),
        (150, grasp),
        (220, lift),
        (450, over),
        (528, drop),
        (554, drop),
        (586, released),
        (599, released),
        (633, withdraw),
        (657, plan[-1]),
    ]
    start, src = 0, plan[0]
    reference = plan.clone()
    for end, dest in poses:
        u = torch.arange(end - start)[:, None, None] / (end - start)
        reference[start:end] = torch.lerp(src, dest, u.square() * (3 - 2 * u))
        src = dest
        start = end
    reference[start:] = src
    reference[146:571, :, 5].clamp_min_(0.12)
    reference[:, :, 5].clamp_(-0.02, 0.5)
    # The drop was calibrated with a -0.075 rad pan offset. Ease it to -0.025 during set-down.
    # Preserve the float32 calculation here. This open-loop grasp is sensitive to rounding.
    t = torch.arange(450, len(plan))
    correction = plan.new_tensor(-0.025) + 0.075
    reference[450:, :, 0] += correction * torch.minimum((t - 450) / 78, (633 - t) / 34).clamp(0, 1)[:, None]
    return reference
