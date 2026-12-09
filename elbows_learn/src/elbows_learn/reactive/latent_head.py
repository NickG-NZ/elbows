"""One-step SO-101 imitation head for ordered spatial maps from FLUX's frozen video VAE."""

import torch
from torch import Tensor, nn


class LatentActionHead(nn.Module):
    """Read two observed maps, three future maps, and the last two robot observations.

    Each visual slot is a 96-channel VAE map for the scene camera. Robot features
    contain measured positions and the last issued command at both observed ticks.
    The output is the six changes from the last issued command, in dataset units.
    """

    def __init__(self, robot_mean: Tensor, robot_scale: Tensor, delta_scale: Tensor):
        super().__init__()
        self.register_buffer("robot_mean", robot_mean.reshape(24))
        self.register_buffer("robot_scale", robot_scale.reshape(24).clamp_min(1e-4))
        self.register_buffer("delta_scale", delta_scale.reshape(6).clamp_min(1e-4))
        self.spatial = nn.Sequential(nn.Conv2d(96, 16, 1), nn.GELU(), nn.AdaptiveAvgPool2d((3, 3)))
        self.action = nn.Sequential(nn.Linear(5 * 16 * 9 + 24, 128), nn.LayerNorm(128), nn.GELU(), nn.Linear(128, 6))

    def forward(self, observed: Tensor, robot: Tensor, future: Tensor | None = None) -> Tensor:
        """Return one full-arm command delta. Observed and future shapes are B,T,C,H,W."""
        if observed.ndim != 5 or observed.shape[1:3] != (2, 96) or robot.shape != (len(observed), 24):
            raise ValueError("expected two observed FLUX maps and 24 robot values per sample")
        live = self.spatial(observed.flatten(0, 1)).reshape(len(robot), 2, -1)
        if future is None:
            plan = live.new_zeros(len(robot), 3, live.shape[-1])
        else:
            if future.shape != (len(robot), 3, *observed.shape[2:]):
                raise ValueError("expected three future maps with the observed spatial dimensions")
            plan = self.spatial(future.flatten(0, 1)).reshape(len(robot), 3, -1)
        features = torch.cat((live.flatten(1), plan.flatten(1), (robot - self.robot_mean) / self.robot_scale), dim=1)
        return self.action(features) * self.delta_scale
