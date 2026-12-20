"""Free-space SO-101 tracking clips. The manipulation motions contain no simulated objects."""

from dataclasses import dataclass

import torch
from torch import Tensor

from ..core.kinematics import UrdfKinematics
from ..core.spec import SceneSpec
from ..core.trajectory import minimum_jerk_feedforward
from .pose import GRIPPER_FRAME

FAMILIES = ("general", "pick_place", "door", "drawer")
SEGMENT = 40  # 800 ms at 50 Hz
MOVING_STEPS = 6 * SEGMENT
STEPS = MOVING_STEPS + 30  # settle for 600 ms


def waypoints(family: str, count: int, rng: torch.Generator) -> Tensor:
    """Seven poses in stock joint order. Randomise the work area, roll, opening and stroke."""

    def uniform(lo: float, hi: float) -> Tensor:
        return lo + (hi - lo) * torch.rand(count, generator=rng)

    if family == "general":
        low = torch.tensor([-0.85, -0.82, 0.04, 0.85, -0.85, 0.15])
        high = torch.tensor([0.85, -0.42, 0.40, 1.45, 0.85, 1.05])
        return low + (high - low) * torch.rand(count, 7, 6, generator=rng)

    pan = uniform(-0.4, 0.4)
    direction = torch.where(pan < 0, 1.0, -1.0)
    roll = uniform(-0.45, 0.45)
    opened, closed = uniform(0.65, 0.95), uniform(0.12, 0.25)
    offset = uniform(-0.04, 0.04)

    def pose(yaw: Tensor, lift: float, elbow: float, flex: float, grip: Tensor) -> Tensor:
        return torch.stack([yaw, lift + offset, elbow - offset, torch.full_like(yaw, flex), roll, grip], -1)

    if family == "pick_place":
        end = pan + direction * uniform(0.5, 0.96)
        return torch.stack(
            [
                pose(pan, -0.62, 0.28, 1.42, opened),
                pose(pan, -0.30, 0.42, 1.37, opened),
                pose(pan, -0.30, 0.42, 1.37, closed),
                pose(pan, -0.62, 0.28, 1.42, closed),
                pose(end, -0.62, 0.28, 1.42, closed),
                pose(end, -0.30, 0.42, 1.37, closed),
                pose(end, -0.30, 0.42, 1.37, opened),
            ],
            1,
        )

    # Approximate a horizontal handle path at constant pitch. A pan sweep gives a
    # circular arc about the shoulder. Coordinated shoulder/elbow flexion pulls inward.
    if family == "door":
        end = pan + direction * uniform(0.56, 1.05)
        grasp = pose(pan, -0.36, 0.16, 1.20, closed)
        pulled = pose(end, -0.36, 0.16, 1.20, closed)
    elif family == "drawer":
        end = pan
        grasp = pose(pan, 0.0, -0.20, 1.20, closed)
        pulled = grasp.lerp(pose(pan, -0.68, 0.42, 1.26, closed), uniform(0.75, 1.0)[:, None])
    else:
        raise ValueError(f"Unknown motion family {family!r}")
    approach, release = grasp.clone(), pulled.clone()
    approach[:, 5] = release[:, 5] = opened
    return torch.stack(
        [
            pose(pan, -0.58, 0.0, 1.3, opened),
            approach,
            grasp,
            pulled,
            release,
            pose(end, -0.58, 0.0, 1.3, opened),
            pose(end, -0.62, 0.28, 1.42, opened),
        ],
        1,
    )


@dataclass(frozen=True)
class MotionBank:
    # Indexed by [clip, tick], including both ends of each clip.
    reference: Tensor  # desired q, dq
    command: Tensor  # position feedforward, radians
    pose: Tensor  # gripper transform
    speed: Tensor  # gripper speed, m/s

    @classmethod
    def build(cls, scene: SceneSpec, family: str, seed: int, device: torch.device) -> "MotionBank":
        rng = torch.Generator().manual_seed(seed)
        if family == "mixed":
            # Half general, equal parts of the three manipulation paths in the other half.
            points = torch.cat([waypoints(f, 384 if f == "general" else 128, rng) for f in FAMILIES])
        else:
            points = waypoints(family, 128, rng)

        robot = scene.robot
        assert robot is not None
        servos = [robot.actuators[name] for name in scene.actuated_joints]
        # The position, velocity and servo correction are linear in displacement.
        unit = minimum_jerk_feedforward(
            [0.0] * 6,
            [1.0] * 6,
            duration=SEGMENT * scene.control_dt,
            samples=SEGMENT + 1,
            response_frequency=[s.response_frequency for s in servos],
            response_damping=[s.response_damping for s in servos],
        )
        start = points[:, :-1, None, :]
        delta = points.diff(dim=1)[:, :, None, :]
        hold = points[:, -1:].expand(-1, STEPS - MOVING_STEPS + 1, -1)

        def sample(values, velocity: bool = False) -> Tensor:
            path = delta * torch.as_tensor(values[:-1], dtype=points.dtype)
            if not velocity:
                path = path + start
            return torch.cat([path.flatten(1, 2), torch.zeros_like(hold) if velocity else hold], 1)

        q, dq = sample(unit.position), sample(unit.velocity, velocity=True)
        kinematics = UrdfKinematics(robot.urdf, scene.actuated_joints)
        pose = torch.cat(
            [kinematics.transforms(batch)[GRIPPER_FRAME] for batch in q.flatten(0, 1).split(8192)]
        ).reshape(*q.shape[:2], 4, 4)
        xyz = pose[:, :, :3, 3]
        speed = xyz.diff(dim=1, prepend=xyz[:, :1]).norm(dim=-1) / scene.control_dt
        return cls(
            torch.cat([q, dq], -1).to(device), sample(unit.command).to(device), pose.to(device), speed.to(device)
        )
