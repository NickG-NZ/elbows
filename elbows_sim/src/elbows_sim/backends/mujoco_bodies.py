"""Free bodies (`SceneSpec.bodies`) in a MuJoCo model: their state, and a size and mass for each env.

Envs share an MjModel (a copy per env would cost tens of MB each for a meshed robot); the backend keeps one copy per
stepping thread. A body whose size or mass an env changed keeps that env's values here, and `apply` writes them into
a model before the backend steps, forwards or renders that env with it.
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

PRIMITIVES = {
    int(mujoco.mjtGeom.mjGEOM_SPHERE): "sphere",
    int(mujoco.mjtGeom.mjGEOM_CYLINDER): "cylinder",
    int(mujoco.mjtGeom.mjGEOM_BOX): "box",
}


def solid_inertia(kind: str, size: np.ndarray, mass: float, hollowness: float = 0.0) -> np.ndarray:
    """Principal moments of inertia about the geom's own axes (a cylinder's axis is z). `hollowness` moves the mass
    from a uniform solid (0) to a thin wall (1: a hollow sphere, or a tube open at both ends); boxes ignore it."""
    if kind == "sphere":
        return np.full(3, (0.4 + (2 / 3 - 0.4) * hollowness) * mass * size[0] ** 2)
    if kind == "cylinder":
        radius, half_length = size[0], size[1]
        across = mass * (3 * (1 + hollowness) * radius**2 + (2 * half_length) ** 2) / 12
        return np.array([across, across, 0.5 * (1 + hollowness) * mass * radius**2])
    full = 2 * size[:3]
    return mass / 12 * np.array([full[1] ** 2 + full[2] ** 2, full[0] ** 2 + full[2] ** 2, full[0] ** 2 + full[1] ** 2])


def bounding_radius(kind: str, size: np.ndarray) -> float:
    if kind == "sphere":
        return float(size[0])
    if kind == "cylinder":
        return float(np.hypot(size[0], size[1]))
    return float(np.linalg.norm(size[:3]))


def half_extents(kind: str, size: np.ndarray) -> np.ndarray:
    if kind == "sphere":
        return np.full(3, size[0])
    if kind == "cylinder":
        return np.array([size[0], size[0], size[1]])
    return np.asarray(size[:3], dtype=float)


@dataclass(frozen=True)
class BodyValues:
    """A free body's model values for one size and mass; the Warp backend writes the same ones per world."""

    size: np.ndarray  # the geom's size parameters (3)
    mass: float
    inertia: np.ndarray  # principal moments (3)
    bounding_radius: float
    half_extents: np.ndarray  # of the geom's bounding box (3)
    rotational_invweight: float  # mean inverse inertia, which scales contact softness


class FreeBody:
    def __init__(self, model: mujoco.MjModel, name: str, num_envs: int):
        self.name = name
        self.body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        if self.body < 0:
            raise KeyError(f"body {name!r} not found")
        joint = int(model.body_jntadr[self.body])
        if model.body_jntnum[self.body] != 1 or int(model.jnt_type[joint]) != int(mujoco.mjtJoint.mjJNT_FREE):
            raise ValueError(f"body {name!r} needs exactly one joint, a free joint")
        if model.body_geomnum[self.body] != 1:
            raise ValueError(f"body {name!r} needs exactly one geom")
        self.geom = int(model.body_geomadr[self.body])
        self.kind = PRIMITIVES.get(int(model.geom_type[self.geom]))
        if self.kind is None:
            raise ValueError(f"body {name!r}: its geom must be a sphere, cylinder or box")
        at_origin = np.allclose(model.geom_pos[self.geom], 0) and np.allclose(model.geom_quat[self.geom], [1, 0, 0, 0])
        if not at_origin:
            raise ValueError(f"body {name!r}: its geom must sit at the body's origin, unrotated")
        if model.body_bvhnum[self.body] != 1:
            raise ValueError(f"body {name!r}: expected one bounding-volume node for its one geom")
        self.bvh_node = int(model.body_bvhadr[self.body])
        self.qpos = int(model.jnt_qposadr[joint])
        self.qvel = int(model.jnt_dofadr[joint])
        self.num_envs = num_envs
        # Each env's values, all starting as the model's own; `custom[i]`: whether env i changed them.
        self.size = np.tile(model.geom_size[self.geom], (num_envs, 1))
        self.mass = np.full(num_envs, float(model.body_mass[self.body]))
        self.hollowness = np.zeros(num_envs)  # 0: uniform solid; 1: thin wall (see `solid_inertia`)
        self.custom = np.zeros(num_envs, bool)
        # Whose values each model holds now, by `id(model)`: an env index, or -1 for the model's own (the default).
        self.applied: dict[int, int] = {}
        self.default = (self.size[0].copy(), float(self.mass[0]))

    # --- state ---------------------------------------------------------------------------------------------------
    def state(self, data: mujoco.MjData) -> np.ndarray:
        pos = data.qpos[self.qpos : self.qpos + 3]
        quat = data.qpos[self.qpos + 3 : self.qpos + 7]
        linear = data.qvel[self.qvel : self.qvel + 3]
        rotation = np.empty(9)
        mujoco.mju_quat2Mat(rotation, quat)
        # A free joint's angular velocity is in the body's frame.
        angular = rotation.reshape(3, 3) @ data.qvel[self.qvel + 3 : self.qvel + 6]
        return np.concatenate([pos, quat, linear, angular])

    def set_state(self, data: mujoco.MjData, state: np.ndarray) -> None:
        quat = state[3:7] / np.linalg.norm(state[3:7])
        rotation = np.empty(9)
        mujoco.mju_quat2Mat(rotation, quat)
        data.qpos[self.qpos : self.qpos + 3] = state[:3]
        data.qpos[self.qpos + 3 : self.qpos + 7] = quat
        data.qvel[self.qvel : self.qvel + 3] = state[7:10]
        data.qvel[self.qvel + 3 : self.qvel + 6] = rotation.reshape(3, 3).T @ state[10:13]

    # --- per-env size and mass -----------------------------------------------------------------------------------
    def set_size_and_mass(self, env: int, size: np.ndarray, mass: float, hollowness: float = 0.0) -> None:
        if mass <= 0 or np.any(size[: self.size_dims] <= 0):
            raise ValueError(f"body {self.name!r}: size and mass must be positive")
        if not 0.0 <= hollowness <= 1.0:
            raise ValueError(f"body {self.name!r}: hollowness must be within [0, 1]")
        self.size[env, : self.size_dims] = size[: self.size_dims]
        self.mass[env] = mass
        self.hollowness[env] = hollowness
        self.custom[env] = True
        for model_id, applied in self.applied.items():
            if applied == env:
                self.applied[model_id] = -2  # stale: rewrite on the next `apply`

    @property
    def size_dims(self) -> int:
        return {"sphere": 1, "cylinder": 2, "box": 3}[self.kind]

    def values(self, env: int) -> BodyValues:
        """The model values for env `env`'s size and mass (the model's own if the env never changed them)."""
        size, mass = (self.size[env], float(self.mass[env])) if self.custom[env] else self.default
        hollowness = float(self.hollowness[env]) if self.custom[env] else 0.0
        inertia = solid_inertia(self.kind, size, mass, hollowness)
        return BodyValues(
            size=size,
            mass=mass,
            inertia=inertia,
            bounding_radius=bounding_radius(self.kind, size),
            half_extents=half_extents(self.kind, size),
            rotational_invweight=float(np.mean(1 / inertia)),
        )

    def apply(self, model: mujoco.MjModel, env: int) -> None:
        """Make `model` hold env `env`'s size and mass for this body."""
        source = env if self.custom[env] else -1
        if source == self.applied.get(id(model), -1):
            return
        values = self.values(env)
        g, b = self.geom, self.body
        model.geom_size[g] = values.size
        model.geom_rbound[g] = values.bounding_radius
        model.geom_aabb[g, 3:] = values.half_extents
        # The body's bounding-volume node gates collision checks: left at the old size, a bigger geom sinks into
        # things until its old extent touches them.
        model.bvh_aabb[self.bvh_node, 3:] = values.half_extents
        model.body_subtreemass[0] += values.mass - model.body_mass[b]
        model.body_mass[b] = values.mass
        model.body_subtreemass[b] = values.mass
        model.body_inertia[b] = values.inertia
        # The constraint solver scales contact softness by these (MuJoCo computes them at compile time).
        model.body_invweight0[b] = [1 / values.mass, values.rotational_invweight]
        model.dof_invweight0[self.qvel : self.qvel + 3] = 1 / values.mass
        model.dof_invweight0[self.qvel + 3 : self.qvel + 6] = values.rotational_invweight
        model.dof_M0[self.qvel : self.qvel + 3] = values.mass
        model.dof_M0[self.qvel + 3 : self.qvel + 6] = values.inertia
        model.dof_length[self.qvel + 3 : self.qvel + 6] = values.bounding_radius
        self.applied[id(model)] = source
