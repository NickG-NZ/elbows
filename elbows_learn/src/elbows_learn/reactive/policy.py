"""Prototype local SO-101 controller. All joint values use the same normalized robot coordinates."""

import torch
from jaxtyping import Float
from torch import Tensor, nn


class ReactiveArmPolicy(nn.Module):
    """One full-arm and gripper target per fresh observation, conditioned on either nominal interface."""

    def __init__(self, joints: int = 6, horizon: int = 4):
        super().__init__()
        self.horizon = horizon
        self.joints = joints
        self.vision = nn.Sequential(
            nn.Conv2d(3, 16, 5, stride=3),
            nn.ReLU(),
            nn.Conv2d(16, 32, 3, stride=2),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((3, 3)),
            nn.Flatten(),
            nn.Linear(32 * 9, 64),
        )
        self.compare = nn.Sequential(nn.Linear(64 * 3, 64), nn.ReLU())
        # Each lookahead step carries a visual comparison, joint target and time relative to now.
        self.action = nn.Sequential(
            nn.Linear(horizon * (64 + joints + 1) + 64 * 2 + joints * 2 + 4, 128),
            nn.ReLU(),
            nn.Linear(128, joints),
            nn.Tanh(),
        )

    def encode_frames(self, frames: Float[Tensor, "batch time 3 height width"]) -> Float[Tensor, "batch time 64"]:
        """Encode RGB frames scaled to [0, 1]."""
        return self.vision(frames.flatten(0, 1)).reshape(*frames.shape[:2], 64)

    def forward(
        self,
        live: Float[Tensor, "batch 2 64"],
        joint_state: Float[Tensor, "batch joints"],
        previous_target: Float[Tensor, "batch joints"],
        frame_ages: Float[Tensor, "batch 2"],
        reference_times: Float[Tensor, "batch horizon"],
        video_features: Float[Tensor, "batch horizon 64"] | None = None,
        nominal_joints: Float[Tensor, "batch horizon joints"] | None = None,
    ) -> Float[Tensor, "batch joints"]:
        """Use two live embeddings, their ages in seconds, and time-aligned nominal lookahead.

        nominal_joints[:, 0] is the current nominal command. Output is an absolute normalized target.
        The video-only mode predicts a step from measured joints. Step scale is a prototype parameter.
        """
        if video_features is None and nominal_joints is None:
            raise ValueError("a video or joint reference is required")
        batch = len(live)
        visual = live.new_zeros(batch, self.horizon, 64)
        if video_features is not None:
            current = live[:, -1:].expand_as(video_features)
            visual = self.compare(torch.cat([current, video_features, video_features - current], dim=-1))
        commands = nominal_joints if nominal_joints is not None else live.new_zeros(batch, self.horizon, self.joints)
        flags = live.new_tensor([video_features is not None, nominal_joints is not None]).expand(batch, 2)
        reference = torch.cat([visual, commands, reference_times.unsqueeze(-1)], dim=-1)
        inputs = torch.cat(
            [reference.flatten(1), live.flatten(1), joint_state, previous_target, frame_ages, flags], dim=-1
        )
        anchor = commands[:, 0] if nominal_joints is not None else joint_state
        return (anchor + 0.1 * self.action(inputs)).clamp(-1, 1)
