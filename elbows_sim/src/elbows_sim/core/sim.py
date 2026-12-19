"""The backend interface. This is the only thing a new simulator (e.g. Isaac Lab) has to implement.

Conventions every backend must follow (checked by tests/test_backend_contract.py):
- Everything is batched over `num_envs` and returned as torch tensors on `self.device`.
- Positions are env-local: each env's origin is (0, 0, 0) even if the backend lays envs out on a grid.
- Actions are normalised to [-1, 1] and mapped linearly onto each actuator's control range.
- `env_ids` is a 1-D long tensor of env indices.
- Reads after `step()` or any setter reflect the current state (backends sync kinematics as needed).
"""

from __future__ import annotations

import importlib.util
from abc import ABC, abstractmethod

import torch
from jaxtyping import Float, Int, UInt8
from torch import Tensor

from .spec import SceneSpec


class Sim(ABC):
    #: Python module the backend needs; used by `available()`.
    REQUIRES: str | None = None

    def __init__(self, scene: SceneSpec, num_envs: int, device: torch.device):
        self.scene = scene
        self.num_envs = num_envs
        self.device = device

    @classmethod
    def available(cls) -> bool:
        return cls.REQUIRES is None or importlib.util.find_spec(cls.REQUIRES) is not None

    @property
    def control_dt(self) -> float:
        return self.scene.control_dt

    # --- control ---------------------------------------------------------------------------------
    @abstractmethod
    def set_action(self, action: Float[Tensor, "num_envs num_joints"]) -> None:
        """Apply normalised actions in [-1, 1], one per actuated joint."""

    @abstractmethod
    def action_of(self, q: Float[Tensor, "*batch num_joints"]) -> Float[Tensor, "*batch num_joints"]:
        """The normalised action whose target is joint positions `q` (clamped to [-1, 1]): the inverse of
        `set_action`'s mapping, which each joint's actuator sets."""

    def target_of(self, action: Float[Tensor, "*batch num_joints"]) -> Float[Tensor, "*batch num_joints"]:
        """The joint position targets `set_action` gives normalised actions: what a position-controlled robot is
        sent for the same action (e.g. `elbows_learn.deploy`)."""
        raise NotImplementedError(f"{type(self).__name__} has no target_of")

    @abstractmethod
    def step(self) -> None:
        """Advance all envs by one control step (`scene.decimation` physics steps)."""

    # --- state reads -----------------------------------------------------------------------------
    @abstractmethod
    def joint_pos(self) -> Float[Tensor, "num_envs num_joints"]:
        """Actuated joint positions."""

    @abstractmethod
    def joint_vel(self) -> Float[Tensor, "num_envs num_joints"]:
        """Actuated joint velocities."""

    @abstractmethod
    def frame_pos(self, name: str) -> Float[Tensor, "num_envs 3"]:
        """Env-local position of a named frame from `scene.frames`."""

    @abstractmethod
    def frame_rot(self, name: str) -> Float[Tensor, "num_envs 3 3"]:
        """World rotation of a named frame; column i is the frame's i-th axis in world."""

    @abstractmethod
    def joint_limits(self) -> Float[Tensor, "num_joints 2"]:
        """Lower/upper limits of the actuated joints (+-inf when unlimited)."""

    @abstractmethod
    def robot_contacts(self) -> Float[Tensor, "num_envs 2"]:
        """The number of contacts of the robot (scene.robot) with itself and with
        the rest of the scene (floor, objects). Zeros for scenes without a URDF robot."""

    # --- state writes ----------------------------------------------------------------------------
    @abstractmethod
    def reset(self, env_ids: Int[Tensor, " num_ids"]) -> None:
        """Restore the scene's default state (all bodies, controls) for these envs."""

    @abstractmethod
    def set_joint_state(
        self,
        env_ids: Int[Tensor, " num_ids"],
        pos: Float[Tensor, "num_ids num_joints"],
        vel: Float[Tensor, "num_ids num_joints"],
    ) -> None:
        """Set actuated joint positions and velocities."""

    @abstractmethod
    def set_marker_pos(self, name: str, env_ids: Int[Tensor, " num_ids"], pos: Float[Tensor, "num_ids 3"]) -> None:
        """Move a kinematic marker from `scene.markers` to env-local positions."""

    # --- free bodies (scene.bodies) ----------------------------------------------------------------
    def body_state(self, name: str) -> Float[Tensor, "num_envs 13"]:
        """Env-local position, orientation quaternion (w, x, y, z), and linear and angular
        velocity in world axes."""
        raise NotImplementedError(f"{type(self).__name__} has no free bodies")

    def set_body_state(self, name: str, env_ids: Int[Tensor, " num_ids"], state: Float[Tensor, "num_ids 13"]) -> None:
        """Set free bodies' state, laid out as in `body_state`."""
        raise NotImplementedError(f"{type(self).__name__} has no free bodies")

    def set_body_size_and_mass(
        self,
        name: str,
        env_ids: Int[Tensor, " num_ids"],
        size: Float[Tensor, "num_ids 3"],
        mass: Float[Tensor, " num_ids"],
        hollowness: Float[Tensor, " num_ids"] | None = None,
    ) -> None:
        """Give a free body's geom a new size (MuJoCo's convention: a sphere uses the radius,
        a cylinder radius and half-length, a box its half-sizes; unused entries are ignored) and the body a new
        mass, with the inertia of a uniform solid, or with `hollowness` (0-1) of the way to a thin wall (a tube, a
        hollow sphere). Holds until set again; `reset` keeps it."""
        raise NotImplementedError(f"{type(self).__name__} can't vary body size and mass")

    def robot_contact_force(self, allowed_bodies: tuple[str, ...] = ()) -> Float[Tensor, " num_envs"]:
        """Total normal force (N) of the robot's contacts with anything except `allowed_bodies`: the rest of the
        scene and the robot itself. Zeros for scenes without a URDF robot."""
        raise NotImplementedError(f"{type(self).__name__} doesn't measure contact forces")

    # --- sensors ---------------------------------------------------------------------------------
    @abstractmethod
    def set_action_delay(self, env_ids: Int[Tensor, " num_ids"], delay: Float[Tensor, " num_ids"]) -> None:
        """Delay each env's actions by `delay` seconds (rounded to physics steps) before its actuators see them:
        the latency of a robot's command path. Backends may cap it (MuJoCo CPU: two control steps)."""
        raise NotImplementedError(f"{type(self).__name__} does not delay actions")

    def set_servo_response_scale(
        self,
        env_ids: Int[Tensor, " num_ids"],
        frequency: Float[Tensor, "num_ids num_joints"],
        damping: Float[Tensor, "num_ids num_joints"],
    ) -> None:
        """Scale each env's position-servo response (`PositionServo.response_frequency` and `response_damping`)
        from the actuators' own values, joint by joint."""
        raise NotImplementedError(f"{type(self).__name__} does not vary servo responses")

    def set_contact_properties(
        self,
        name: str,
        env_ids: Int[Tensor, " num_ids"],
        friction: Float[Tensor, "num_ids 3"] | None = None,
        timeconst: Float[Tensor, " num_ids"] | None = None,
        dampratio: Float[Tensor, " num_ids"] | None = None,
    ) -> None:
        """Set each env's contact properties for a geom, or all of a body's geoms, by name: friction (sliding,
        torsional, rolling), the contact time constant (s; larger is softer) and damping ratio (1 is critically
        damped; lower values bounce). None leaves one unchanged. Two geoms in contact combine their values as the
        simulator does (MuJoCo: the larger friction, the mean time constant and damping ratio)."""
        raise NotImplementedError(f"{type(self).__name__} does not vary contact properties")

    def render(
        self, camera: str, env_ids: Int[Tensor, " num_ids"] | None = None, width: int = 256, height: int = 256
    ) -> UInt8[Tensor, "num_ids height width 3"]:
        """RGB images from a camera in `scene.cameras` (every env's when `env_ids` is None)."""

    def close(self) -> None:
        pass
