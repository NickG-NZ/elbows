"""Extend the goal-conditioned reach actor with a payload observation and six learned corrections."""

from __future__ import annotations

import sys
from pathlib import Path

import torch
from carry import BIN_STEPS, BINS, DESTINATION, HZ, WINDOW
from elbows_learn.rl.ppo import mlp
from elbows_sim.core.sim import Sim
from elbows_sim.tasks.pose import GRIPPER_FRAME
from elbows_sim.tasks.so101_catch_roll import body_z_axis
from elbows_sim.tasks.so101_tracking import HISTORY, MOTION_DIM, PREVIEW
from torch import Tensor, nn

# Reuse the exact checkpoint definition without editing the frozen autoresearch task.
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "autoresearch/tasks/so101-intervention"))
try:
    from intervention import OBS_DIM, SCENE_DIM, TRACK_DIM, Actor
finally:
    sys.path.pop(0)

SOURCE = ROOT / "runs/reactive_execution/dapg-988c100535eb/dapg.pt"
# Block centre, velocity, hand-relative position, goal offset, two contact bits, post rate history.
PAYLOAD_DIM = 3 + 3 + 3 + 2 + 2 + BINS
INPUT_DIM = OBS_DIM + PAYLOAD_DIM
ROTATION_DIM = 9


def block_rotation(block: Tensor) -> Tensor:
    """World x and z axes of the payload plus angular velocity, independent of quaternion sign."""
    quaternion = block[:, 3:7]
    w, x, y, z = quaternion.unbind(-1)
    axis_x = torch.stack((1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)), dim=-1)
    return torch.cat((axis_x, body_z_axis(quaternion), 0.1 * block[:, 10:13]), dim=1)


class PayloadActor(Actor):
    """Freeze the shared reach network. Learn a residual from its features when a payload is specified."""

    def __init__(self):
        super().__init__()
        self.requires_grad_(False)
        self.payload = mlp(128 + 18 + SCENE_DIM + PAYLOAD_DIM, (256, 128), 6, 0.0, nn.SiLU)

    @classmethod
    def from_reach(cls, path: Path) -> PayloadActor:
        actor = cls()
        base = Actor()
        base.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        actor.load_state_dict({**actor.state_dict(), **base.state_dict()})
        return actor

    def features(self, obs: Tensor) -> tuple[Tensor, Tensor]:
        x = self.norm(obs[:, :TRACK_DIM])
        token = self.track.motion(x[:, :MOTION_DIM])
        history = self.track.history(x[:, MOTION_DIM:])
        shared = torch.cat((token, history), dim=-1)
        scene = obs[:, TRACK_DIM:OBS_DIM] * self.scale
        features = torch.cat((shared, x[:, MOTION_DIM : MOTION_DIM + 18], scene), dim=-1)
        base = self.track.decoder(shared) + self.scene(features)
        return base, torch.cat((features, obs[:, OBS_DIM:]), dim=-1)

    def forward(self, obs: Tensor) -> Tensor:
        if obs.shape[-1] == OBS_DIM:
            return super().forward(obs)
        if obs.shape[-1] != INPUT_DIM:
            raise ValueError("Expected a reach or reach-with-payload observation")
        base, features = self.features(obs)
        return base + self.payload(features)


class CarryInputs:
    """Build the intervention observation before each action, with the original units and history order."""

    def __init__(
        self,
        plan: Tensor,
        *,
        size: tuple[float, float] = (0.022, 0.15),
        pass_goal: Tensor | None = None,
        rotation: bool = False,
    ):
        self.rotation = rotation
        self.shape = plan.new_tensor([10 * size[0], 10 * size[1], 0.0]).expand(plan.shape[1], -1)
        self.goal = plan.new_zeros(plan.shape[1], 1) if pass_goal is None else pass_goal[:, None].to(plan)
        padded = torch.cat((plan[:1], plan, plan[-1:]))
        velocity = (padded[2:] - padded[:-2]) * (HZ / 2)
        self.motion = torch.cat((plan, velocity), dim=-1)
        self.destination = DESTINATION.to(plan)
        self.offsets = torch.tensor(PREVIEW, device=plan.device)
        self.history = None
        self.previous_action = None
        self.rates = plan.new_zeros(plan.shape[1], WINDOW)

    def observe(self, tick: int, sim: Sim, support: Tensor, *, post: Tensor | None = None) -> Tensor:
        q = sim.joint_pos()
        previous = self.previous_action if self.previous_action is not None else sim.action_of(q)
        state = torch.cat((q, sim.joint_vel(), previous), dim=-1)[:, None]
        if self.history is None:
            self.history = state.expand(-1, HISTORY, -1)
        else:
            self.history = torch.cat((state, self.history[:, :-1]), dim=1)
        preview = self.motion[(tick + self.offsets).clamp_max(len(self.motion) - 1)].transpose(0, 1)

        hand = sim.frame_pos(GRIPPER_FRAME)
        if post is None:
            post = sim.body_state("post")
        block = sim.body_state("block")
        # Match the reach actor: decimetres, hidden mass and one keep/pass bit.
        scene = torch.cat(
            (
                hand,
                post[:, :3],
                post[:, 7:10],
                0.1 * post[:, 10:],
                body_z_axis(post[:, 3:7]),
                self.shape,
                post[:, :3] - hand,
                self.goal,
            ),
            dim=-1,
        )
        self.rates = torch.roll(self.rates, 1, dims=1)
        self.rates[:, 0] = post[:, 10]
        rates = self.rates.view(len(q), BINS, BIN_STEPS).mean(-1)
        payload = torch.cat(
            (
                5 * block[:, :3],
                3 * block[:, 7:10],
                5 * (block[:, :3] - hand),
                5 * (self.destination - block[:, :2]),
                support,
                rates,
            ),
            dim=-1,
        )
        parts = [preview.flatten(1), self.history.flatten(1), scene, payload]
        if self.rotation:
            parts.append(block_rotation(block))
        return torch.cat(parts, dim=-1)
