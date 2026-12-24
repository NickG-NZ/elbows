"""A single causal policy for nominal carry, bracing, diversion and recovery."""

import torch
from carry_actor import INPUT_DIM, OBS_DIM, TRACK_DIM
from elbows_sim.tasks.so101_tracking import HISTORY, MOTION_DIM
from torch import Tensor, nn


class UnifiedActor(nn.Module):
    """Predict all six commands from the shared observation, without an option or phase input."""

    def __init__(self):
        super().__init__()
        self.history = nn.Sequential(nn.Linear(18 * HISTORY, 48), nn.SiLU(), nn.Linear(48, 24))
        self.scene = nn.Sequential(nn.Linear(INPUT_DIM - TRACK_DIM, 64), nn.SiLU(), nn.Linear(64, 24), nn.Tanh())
        self.motor = nn.Sequential(
            nn.Linear(MOTION_DIM + 18 + 13 + 48, 160),
            nn.SiLU(),
            nn.Linear(160, 128),
            nn.SiLU(),
            nn.Linear(128, 64),
            nn.SiLU(),
            nn.Linear(64, 6),
        )

    def features(self, obs: Tensor) -> Tensor:
        if obs.shape[-1] != INPUT_DIM:
            raise ValueError("Expected the full carry observation")
        history = obs[:, MOTION_DIM:TRACK_DIM]
        # Bound the effect of large post-impact spin on a delicate grasp.
        scene = self.scene(obs[:, TRACK_DIM:].clamp(-2, 2))
        joint = self.history(history)
        payload = obs[:, OBS_DIM : OBS_DIM + 13]
        x = torch.cat((obs[:, :MOTION_DIM], history[:, :18], payload, joint, scene), dim=1)
        for i in range(len(self.motor) - 1):
            x = self.motor[i](x)
        return x

    def forward(self, obs: Tensor) -> Tensor:
        return self.motor[-1](self.features(obs))
