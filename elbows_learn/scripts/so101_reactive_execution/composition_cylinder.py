"""Original offline cylinder expert and geometry-specific nominal routes for the SO-101."""

import torch
from torch import Tensor


def interpolate(plan: Tensor, poses: list[tuple[int, Tensor]]) -> Tensor:
    start, src = 0, plan[0]
    reference = plan.clone()
    for end, dest in poses:
        u = torch.arange(end - start)[:, None, None] / (end - start)
        reference[start:end] = torch.lerp(src, dest, u.square() * (3 - 2 * u))
        src = dest
        start = end
    reference[start:] = src
    return reference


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
    reference = interpolate(plan, poses)
    reference[146:571, :, 5].clamp_min_(0.12)
    reference[:, :, 5].clamp_(-0.02, 0.5)
    # The drop was calibrated with a -0.075 rad pan offset. Ease it to -0.025 during set-down.
    # Preserve the float32 calculation here. This open-loop grasp is sensitive to rounding.
    t = torch.arange(450, len(plan))
    correction = plan.new_tensor(-0.025) + 0.075
    reference[450:, :, 0] += correction * torch.minimum((t - 450) / 78, (633 - t) / 34).clamp(0, 1)[:, None]
    return reference


def cylinder_plan(plan: Tensor, route: str) -> Tensor:
    """Supply an overhead route for the round payload, independent of disturbance and goal."""
    if len(plan) != 721:
        raise ValueError("Expected the 721-tick carry reference")
    if route not in ("low", "high"):
        raise ValueError("Expected low or high cylinder route")
    high = route == "high"
    grip = 0.105 if high else 0.13
    clearance = 0.17 if high else 0.0
    above = plan.new_tensor([0.64, 0.236, -0.233, 1.566, -1.57, 0.50])
    pickup = plan.new_tensor([0.64, 0.303, -0.003, 1.212, -1.57, 0.50])
    grasp = pickup.clone()
    grasp[5] = 0.14
    lift = above.clone()
    # Raise the elbow and compensate wrist pitch to keep the fingers vertical.
    lift[2] -= clearance
    lift[3] += clearance
    lift[5] = grip
    over = plan.new_tensor([-0.96, 0.38, -0.398 - clearance, 1.61 + clearance, -1.57, grip])
    drop = plan.new_tensor([-0.96, 0.465, -0.119, 1.27, -1.57, grip])
    # Open wide and move the fixed jaw away before lifting off the table.
    released = plan.new_tensor([-1.045, 0.465, -0.119, 1.27, -1.57, 0.78])
    withdraw = plan.new_tensor([-1.045, 0.34, -0.37, 1.61, -1.57, 0.78])
    poses = [
        (30, above),
        (76, pickup),
        (92, pickup),
        (110, grasp),
        (142 if high else 150, grasp),
        (205 if high else 220, lift),
        (305, over),
        (383, drop),
        (420, drop),
        (459, released),
        (473, released),
        (513, withdraw),
        (585, plan[-1]),
    ]
    reference = interpolate(plan, poses)
    reference[146:420, :, 5] = grip
    return reference
