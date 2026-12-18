"""Backend-neutral descriptions of scenes, observations and environments."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import torch

from .actuators import Actuator


@dataclass(frozen=True)
class TensorSpec:
    """Shape and dtype of one observation entry, per environment (no batch dim)."""

    shape: tuple[int, ...]
    dtype: torch.dtype = torch.float32


@dataclass(frozen=True)
class BodyCamera:
    """A camera fixed to a robot link, e.g. a wrist camera. `pos` (m) and `quat` (w, x, y, z) are in the
    link's frame. Like every scene camera it looks along its own -z axis, with +y up in the image."""

    name: str
    body: str
    pos: tuple[float, float, float]
    quat: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)
    fovy: float = 60.0  # vertical field of view, degrees


@dataclass(frozen=True)
class RobotSpec:
    """A robot loaded from a URDF and placed into a scene at the site named `mount`.

    Backends add one actuator per joint in `actuators` (joint name -> `Actuator`).

    Limits: the URDF's joint limits are the *command* range (actions map onto them, a software
    safety margin). `hard_stops` (joint -> (lower, upper) rad) are the physical end stops where the
    joint actually stops; a target past one just presses the joint into it. Joints without one stop at
    their URDF limits. `clip_commands_to_stops` shrinks a position command range reaching past a stop to
    the stop instead, which changes how actions map onto that joint (off, so policies keep their mapping).

    `cameras` ride on the robot's links; list their names in the scene's `cameras` to render them.
    """

    urdf: Path
    actuators: dict[str, Actuator]
    hard_stops: dict[str, tuple[float, float]] = field(default_factory=dict)
    mount: str = "robot_mount"
    self_collision: bool = False
    clip_commands_to_stops: bool = False
    cameras: tuple[BodyCamera, ...] = ()


@dataclass(frozen=True)
class SceneSpec:
    """Everything a backend needs to build a scene, without saying how.

    `assets` maps an asset format to a file, e.g. {"mjcf": ..., "usd": ...}. Each backend picks the
    format it can load. When adding Isaac, either author a USD next to the MJCF or convert the MJCF
    with Isaac's importer, and keep joint/site/camera names identical so tasks work unchanged.

    With `robot` set, the "mjcf" asset is the surrounding scene (floor, cameras, markers, a mount
    site) and the robot comes from its URDF. See `elbows_sim.robots`.
    """

    name: str
    assets: dict[str, Path]
    actuated_joints: tuple[str, ...]  # order defines the action vector
    frames: tuple[str, ...] = ()  # named points tasks read world positions of (MJCF sites/bodies)
    markers: tuple[str, ...] = ()  # kinematic, non-colliding bodies tasks can move (targets, goals)
    # Free bodies (objects) whose state tasks read and set, and whose size and mass they may vary per env. Each
    # has a free joint and one primitive geom at its origin, unrotated.
    bodies: tuple[str, ...] = ()
    cameras: tuple[str, ...] = ()
    physics_dt: float = 0.005
    decimation: int = 4  # physics steps per control step
    robot: RobotSpec | None = None
    # Per-world solver capacity for backends with fixed-size constraint buffers. None uses the backend default.
    max_constraint_rows: int | None = None

    @property
    def control_dt(self) -> float:
        return self.physics_dt * self.decimation


@dataclass(frozen=True)
class EnvSpec:
    """What a policy or learner may rely on. Actions are always normalised to [-1, 1]."""

    observations: dict[str, TensorSpec]
    action_dim: int
    control_dt: float
    max_episode_steps: int
    instruction: str = ""  # natural-language task description, for language-conditioned policies
    metadata: dict[str, object] = field(default_factory=dict)
