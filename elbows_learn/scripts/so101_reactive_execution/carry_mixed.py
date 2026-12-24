"""One stateful carry actor with a learned choice of carry, brace, or set down and resume."""

import torch
from carry_actor import INPUT_DIM, OBS_DIM, TRACK_DIM, PayloadActor
from elbows_sim.tasks.so101_tracking import MOTION_DIM
from torch import Tensor, nn


class Motor(nn.Module):
    """Predict both sets of six normalized commands from the unchanged preview and live state."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(MOTION_DIM + 18 + 13, 128),
            nn.SiLU(),
            nn.Linear(128, 128),
            nn.SiLU(),
            nn.Linear(128, 64),
            nn.SiLU(),
            nn.Linear(64, 12),
        )

    def forward(self, obs: Tensor) -> Tensor:
        plan = obs[:, :MOTION_DIM]
        state = obs[:, MOTION_DIM : MOTION_DIM + 18]
        payload = obs[:, OBS_DIM : OBS_DIM + 13]
        return self.net(torch.cat((plan, state, payload), dim=1)).view(-1, 2, 6)


def context(obs: Tensor) -> Tensor:
    """Features available at each control step. Preserve the scene's pass bit."""
    scene = obs[:, TRACK_DIM:OBS_DIM]
    block = obs[:, OBS_DIM : OBS_DIM + 13]
    features = torch.cat((scene, block, obs[:, :6]), dim=1)
    # Both signs of off-axis motion can miss the jaw. Large signed rebounds in a tray
    # otherwise extrapolate past the demonstrated straight approach.
    features[:, 6] = 10 * features[:, 6].abs()
    features[:, 13] = 10 * features[:, 13].abs()
    return features


class MixedActor(nn.Module):
    """Reset once per batch of synchronized episodes. A chosen set-down includes the rest of the transfer."""

    def __init__(self):
        super().__init__()
        self.original = PayloadActor().requires_grad_(False)
        self.motor = Motor()
        self.route = nn.Linear(2, 1)
        self.decision = nn.Sequential(nn.Linear(41, 48), nn.SiLU(), nn.Linear(48, 1))
        self.committed: Tensor | None = None

    def reset(self) -> None:
        self.committed = None

    def forward(self, obs: Tensor) -> Tensor:
        if obs.size(1) == OBS_DIM:
            return self.original(obs)
        if obs.size(1) != INPUT_DIM:
            raise ValueError("Expected a reach or carry observation")
        if self.committed is not None and len(self.committed) != len(obs):
            raise ValueError("Reset the carry actor before changing the batch")
        # Radius and half-length were constant throughout each demonstration.
        tip = self.route(obs[:, OBS_DIM - 7 : OBS_DIM - 5]) > 0
        start = ~tip & (self.decision(context(obs)) > 0)
        self.committed = start if self.committed is None else self.committed | start
        actions = self.motor(obs)
        carry = torch.where(self.committed, actions[:, 1], actions[:, 0])
        return torch.where(tip, self.original(obs), carry)
