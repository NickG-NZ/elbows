"""One 50 Hz plan-conditioned SO-101 actor with privileged object and fixture feedback."""

from pathlib import Path

import torch
from carry import BINS, HZ
from carry_actor import INPUT_DIM, OBS_DIM, ROTATION_DIM, TRACK_DIM, Actor, CarryInputs
from elbows_learn.rl.ppo import MLPPolicy, MotionActor, RunningNorm, mlp
from elbows_sim.core.sim import Sim
from elbows_sim.tasks.pose import GRIPPER_FRAME
from elbows_sim.tasks.so101_tracking import MOTION_DIM
from torch import Tensor, nn

# CarryInputs includes a pass bit. Add keep-upright intent, payload half extents,
# handle position relative to hand, linear velocity and horizontal orientation.
CARRY_DIM = INPUT_DIM + ROTATION_DIM
STATE_DIM = CARRY_DIM + 1 + 3 + 3 + 3 + 2


class Inputs:
    """No launch time, disturbance strength, scenario, phase or intervention flag."""

    def __init__(
        self,
        plan: Tensor,
        *,
        size: tuple[float, float],
        pass_goal: Tensor | None,
        upright: bool,
        payload: str | None,
        handle: bool,
    ):
        self.carry = CarryInputs(plan, size=size, pass_goal=pass_goal, rotation=True)
        self.handle = handle
        self.last_handle = None
        self.payload = payload
        extents = {None: (0, 0, 0), "box": (0.019, 0.011, 0.022), "cylinder": (0.014, 0.014, 0.022)}
        self.goals = plan.new_tensor([float(upright), *extents[payload]]).expand(plan.size(1), -1).clone()
        self.goals[:, 1:] *= 50

    def observe(self, tick: int, sim: Sim, support: Tensor) -> Tensor:
        observation = self.carry.observe(tick, sim, support)
        if self.payload is None:
            # The spare block is irrelevant. Preserve the history of the protected object's motion.
            observation[:, OBS_DIM : INPUT_DIM - BINS] = 0
            observation[:, INPUT_DIM:CARRY_DIM] = 0
        if self.handle:
            pos = sim.frame_pos("handle")
            if self.last_handle is None:
                self.last_handle = pos
            velocity = (pos - self.last_handle) * HZ
            self.last_handle = pos.clone()
            relative = pos - sim.frame_pos(GRIPPER_FRAME)
            handle = torch.cat([5 * relative, 5 * velocity, sim.frame_rot("handle")[:, :2, 0]], dim=1)
        else:
            handle = observation.new_zeros(len(observation), 8)
        return torch.cat([observation, self.goals, handle], dim=1)


class CompositionActor(nn.Module):
    """Preserve the pretrained motor at initialisation. A shared correction can move all six joints."""

    def __init__(self, *, reach: bool = False, wide: bool = False):
        super().__init__()
        self.reach = reach
        self.norm = RunningNorm(TRACK_DIM)
        self.track = MotionActor(TRACK_DIM, MOTION_DIM, (256, 128), 6).requires_grad_(False)
        self.register_buffer("scale", torch.tensor([5.0] * 6 + [3.0] * 3 + [1.0] * 9 + [5.0] * 3 + [1.0]))
        hidden = (256, 128) if reach or wide else (128, 64)
        self.feedback = mlp(128 + 18 + STATE_DIM - TRACK_DIM, hidden, 6, 0.0, nn.SiLU)

    @classmethod
    def from_tracker(cls, path: Path, *, wide: bool = False) -> "CompositionActor":
        source, _ = MLPPolicy.load(path)
        actor = cls(wide=wide)
        actor.track.load_state_dict(source.model.actor.state_dict())
        actor.norm.load_state_dict(source.model.norm.state_dict())
        return actor

    @classmethod
    def from_reach(cls, path: Path) -> "CompositionActor":
        """Widen the trained interception MLP. Start all new input columns at zero."""
        source = Actor()
        source.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        actor = cls(reach=True)
        actor.track.load_state_dict(source.track.state_dict())
        actor.norm.load_state_dict(source.norm.state_dict())
        actor.scale.copy_(source.scale)
        weights = source.scene.state_dict()
        weights["0.weight"] = nn.functional.pad(weights["0.weight"], (0, STATE_DIM - OBS_DIM))
        actor.feedback.load_state_dict(weights)
        return actor

    def encode(self, obs: Tensor) -> tuple[Tensor, Tensor]:
        """Frozen nominal action and feedback inputs, also cached during cloning."""
        x = self.norm(obs[:, :TRACK_DIM])
        history = x[:, MOTION_DIM:]
        code = torch.cat([self.track.motion(x[:, :MOTION_DIM]), self.track.history(history)], dim=1)
        scene = obs[:, TRACK_DIM:OBS_DIM] * self.scale
        # The reach checkpoint expects unclipped scene velocities.
        if not self.reach:
            scene = scene.clamp(-3, 3)
        extra = torch.cat([scene, obs[:, OBS_DIM:].clamp(-3, 3)], dim=1)
        features = torch.cat([code, history[:, :18], extra], dim=1)
        return self.track.decoder(code), features

    def forward(self, obs: Tensor) -> Tensor:
        base, features = self.encode(obs)
        return base + self.feedback(features)
