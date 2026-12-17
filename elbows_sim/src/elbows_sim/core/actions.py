"""Normalized action mappings shared by simulation and deployment."""

from copy import copy

import torch
from jaxtyping import Bool, Float
from torch import Tensor


class ActionMapping:
    def __init__(
        self,
        lower: Float[Tensor, " num_joints"],
        upper: Float[Tensor, " num_joints"],
        zero: Bool[Tensor, " num_joints"],
    ):
        if not torch.all(torch.isfinite(lower) & torch.isfinite(upper) & (lower < upper)):
            raise ValueError("action ranges must be finite and increasing")
        if torch.any(zero & ~((lower < 0) & (upper > 0))):
            raise ValueError("action_origin = 'zero' needs a command range around 0")
        self.offset = torch.where(zero, 0.0, (upper + lower) / 2)
        self.negative = torch.where(zero, -lower, (upper - lower) / 2)
        self.positive = torch.where(zero, upper, (upper - lower) / 2)

    def to(self, device: torch.device, dtype: torch.dtype) -> "ActionMapping":
        """Move the mapping once for repeated device-local control steps."""
        mapping = copy(self)
        mapping.offset = self.offset.to(device, dtype)
        mapping.negative = self.negative.to(device, dtype)
        mapping.positive = self.positive.to(device, dtype)
        return mapping

    def target_of(self, action: Float[Tensor, "*batch num_joints"]) -> Float[Tensor, "*batch num_joints"]:
        action = action.clamp(-1, 1)
        return (
            self.offset.to(action)
            + torch.where(action < 0, self.negative.to(action), self.positive.to(action)) * action
        )

    def action_of(self, positions: Float[Tensor, "*batch num_joints"]) -> Float[Tensor, "*batch num_joints"]:
        delta = positions - self.offset.to(positions)
        return (delta / torch.where(delta < 0, self.negative.to(positions), self.positive.to(positions))).clamp(-1, 1)
