"""Normalized action mappings shared by simulation and deployment."""

import torch


class ActionMapping:
    def __init__(self, lower: torch.Tensor, upper: torch.Tensor, zero: torch.Tensor):
        if not torch.all(torch.isfinite(lower) & torch.isfinite(upper) & (lower < upper)):
            raise ValueError("action ranges must be finite and increasing")
        if torch.any(zero & ~((lower < 0) & (upper > 0))):
            raise ValueError("action_origin = 'zero' needs a command range around 0")
        self.offset = torch.where(zero, 0.0, (upper + lower) / 2)
        self.negative = torch.where(zero, -lower, (upper - lower) / 2)
        self.positive = torch.where(zero, upper, (upper - lower) / 2)

    def target_of(self, action: torch.Tensor) -> torch.Tensor:
        action = action.clamp(-1, 1)
        return (
            self.offset.to(action)
            + torch.where(action < 0, self.negative.to(action), self.positive.to(action)) * action
        )

    def action_of(self, positions: torch.Tensor) -> torch.Tensor:
        delta = positions - self.offset.to(positions)
        return (delta / torch.where(delta < 0, self.negative.to(positions), self.positive.to(positions))).clamp(-1, 1)
