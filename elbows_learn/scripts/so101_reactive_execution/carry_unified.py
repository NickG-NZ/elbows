"""A single causal policy for nominal carry, bracing, diversion and recovery."""

import torch
from carry_actor import INPUT_DIM, OBS_DIM, ROTATION_DIM, TRACK_DIM
from elbows_sim.tasks.so101_tracking import HISTORY, MOTION_DIM
from torch import Tensor, nn


class UnifiedActor(nn.Module):
    """Predict all six commands from the shared observation, without an option or phase input."""

    def __init__(self, *, rotation: bool = False):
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

        # Extra columns of the output layer start at zero to preserve the saved motor exactly.
        self.rotation = nn.Linear(ROTATION_DIM, 6, bias=False) if rotation else None
        if self.rotation is not None:
            nn.init.zeros_(self.rotation.weight)
        self.input_dim = INPUT_DIM + (ROTATION_DIM if rotation else 0)

    def features(self, obs: Tensor) -> Tensor:
        if obs.shape[-1] != self.input_dim:
            raise ValueError("Expected the full carry observation")
        history = obs[:, MOTION_DIM:TRACK_DIM]
        # Bound the effect of large post-impact spin on a delicate grasp.
        scene = self.scene(obs[:, TRACK_DIM:INPUT_DIM].clamp(-2, 2))
        joint = self.history(history)
        payload = obs[:, OBS_DIM : OBS_DIM + 13]
        x = torch.cat((obs[:, :MOTION_DIM], history[:, :18], payload, joint, scene), dim=1)
        for i in range(len(self.motor) - 1):
            x = self.motor[i](x)
        return x

    def forward(self, obs: Tensor) -> Tensor:
        action = self.motor[-1](self.features(obs))
        if self.rotation is not None:
            # Localize the extra feedback smoothly around the physical destination.
            # The goal offset in CarryInputs is scaled by five. Half weight at 8 cm.
            distance = obs[:, OBS_DIM + 9 : OBS_DIM + 11] / 0.4
            proximity = 1 / (1 + distance.square().sum(dim=-1, keepdim=True))
            action = action + self.rotation(obs[:, INPUT_DIM:].clamp(-2, 2) * proximity)
        return action
