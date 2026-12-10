"""SO-101 imitation head for ordered spatial maps from FLUX's frozen video VAE."""

import torch
from jaxtyping import Float
from torch import Tensor, nn


class LatentActionHead(nn.Module):
    """Read two observed maps, three optional future maps, and ordered robot history.

    Each visual slot is a 96-channel VAE map for the scene camera. Robot features
    contain measured positions and issued commands at two or eight ticks. Each
    output horizon predicts six offsets from the latest command, in dataset units.
    """

    def __init__(
        self,
        robot_mean: Float[Tensor, "*ticks robot_features"],
        robot_scale: Float[Tensor, "*ticks robot_features"],
        delta_scale: Float[Tensor, "*horizons 6"],
    ):
        super().__init__()
        robot_mean, robot_scale = robot_mean.flatten(), robot_scale.flatten()
        if delta_scale.numel() == 6:
            delta_scale = delta_scale.reshape(6)
        if robot_mean.shape not in ((24,), (96,)) or robot_scale.shape != robot_mean.shape:
            raise ValueError("expected robot statistics for two or eight ticks")
        if delta_scale.shape not in ((6,), (8, 6)):
            raise ValueError("expected six command scales for one or eight horizons")
        self.register_buffer("robot_mean", robot_mean)
        self.register_buffer("robot_scale", robot_scale.clamp_min(1e-4))
        self.register_buffer("delta_scale", delta_scale.clamp_min(1e-4))
        self.spatial = nn.Sequential(nn.Conv2d(96, 16, 1), nn.GELU(), nn.AdaptiveAvgPool2d((3, 3)))
        self.action = nn.Sequential(
            nn.Linear(5 * 16 * 9 + robot_mean.numel(), 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Linear(128, delta_scale.numel()),
        )

    def forward(
        self,
        observed: Float[Tensor, "batch 2 96 height width"],
        robot: Float[Tensor, "batch robot_dim"],
        future: Float[Tensor, "batch 3 96 height width"] | None = None,
    ) -> Float[Tensor, "batch *horizons 6"]:
        """Return full-arm command offsets."""
        if (
            observed.ndim != 5
            or observed.shape[1:3] != (2, 96)
            or robot.shape != (len(observed), self.robot_mean.numel())
        ):
            raise ValueError("expected two observed FLUX maps and robot history matching the fitted scales")
        live = self.spatial(observed.flatten(0, 1)).reshape(len(robot), 2, -1)
        if future is None:
            plan = live.new_zeros(len(robot), 3, live.shape[-1])
        else:
            if future.shape != (len(robot), 3, *observed.shape[2:]):
                raise ValueError("expected three future maps with the observed spatial dimensions")
            plan = self.spatial(future.flatten(0, 1)).reshape(len(robot), 3, -1)
        features = torch.cat((live.flatten(1), plan.flatten(1), (robot - self.robot_mean) / self.robot_scale), dim=1)
        return self.action(features).reshape(len(robot), *self.delta_scale.shape) * self.delta_scale
