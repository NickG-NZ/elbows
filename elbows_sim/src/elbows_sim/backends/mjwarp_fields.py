"""Per-world model values in MuJoCo Warp: free bodies' size and mass, and geoms' friction and contact softness.

Warp reads a model field whose leading dimension is "*" from row `world % rows`, so a field holds one value for all
worlds until it is given a row per world. `WorldFields` does that the first time an env changes one of its fields,
then writes each env's values into its own row. Changes are queued and written together by `flush`, which the
backend calls before the next physics operation: a reset that sets several properties costs one write per field. The values come from the same `FreeBody` and `GeomContacts`
bookkeeping the CPU backend uses. Not per world in Warp: `dof_length` (the CPU backend sets it from a resized body's
bounding radius; Warp uses it only to weight velocity norms for sleeping, which these scenes do not use).
"""

from __future__ import annotations

import mujoco
import mujoco_warp as mjw
import numpy as np
import torch
import warp as wp
from torch import Tensor

from .mujoco_bodies import FreeBody
from .mujoco_geoms import GeomContacts


class WorldFields:
    def __init__(self, cpu_model: mujoco.MjModel, model: mjw.Model, bodies: list[str], num_envs: int, device):
        self.num_envs = num_envs
        self.device = device
        self.bodies = {name: FreeBody(cpu_model, name, num_envs) for name in bodies}
        self.contacts = GeomContacts(cpu_model, num_envs)
        self.world_mass = float(cpu_model.body_subtreemass[0])
        self._model = model
        self._views: dict[str, Tensor] = {}
        # Set when a field gets its rows per world: arrays captured in a CUDA graph are then stale.
        self.relaid = False
        # Envs whose values changed since the last `flush`: per free body, and for contact friction and solref.
        self._pending_bodies: dict[str, set[int]] = {name: set() for name in bodies}
        self._pending_friction: set[int] = set()
        self._pending_solref: set[int] = set()

    def queue_body(self, name: str, env_ids: list[int]) -> None:
        self._pending_bodies[name].update(env_ids)

    def queue_contacts(self, env_ids: list[int], friction: bool, timeconst: bool) -> None:
        if friction:
            self._pending_friction.update(env_ids)
        if timeconst:
            self._pending_solref.update(env_ids)

    def flush(self) -> None:
        """Write every queued change into its worlds."""
        for name, pending in self._pending_bodies.items():
            if pending:
                self.write_body(name, sorted(pending))
                pending.clear()
        for field, values, pending in (
            ("geom_friction", self.contacts.friction, self._pending_friction),
            ("geom_solref", self.contacts.solref, self._pending_solref),
        ):
            if pending and self.contacts.geoms:
                envs = sorted(pending)
                view = self._field(field)
                ids = torch.tensor(envs, device=view.device)
                index = torch.tensor(self.contacts.geoms, device=view.device)
                rows = torch.as_tensor(values[envs], dtype=view.dtype, device=view.device)
                view[ids[:, None], index] = rows
                pending.clear()

    def _field(self, name: str) -> Tensor:
        """A Torch view of model field `name`, with a row per world."""
        if name not in self._views:
            array = getattr(self._model, name)
            if array.shape[0] != self.num_envs:
                rows = np.repeat(array.numpy(), self.num_envs, axis=0)
                array = wp.array(rows, dtype=array.dtype, device=array.device)
                setattr(self._model, name, array)
                self.relaid = True
            self._views[name] = wp.to_torch(array)
        return self._views[name]

    def _put(self, name: str, ids: Tensor, index, rows) -> None:
        view = self._field(name)
        index = index if isinstance(index, tuple) else (index,)
        view[(ids, *index)] = torch.as_tensor(np.asarray(rows), dtype=view.dtype, device=view.device)

    def write_body(self, name: str, env_ids: list[int]) -> None:
        """Write the size and mass `bodies[name]` holds for `env_ids` into their worlds."""
        body = self.bodies[name]
        values = [body.values(env) for env in env_ids]
        mass = np.array([v.mass for v in values])
        rotational = np.array([v.rotational_invweight for v in values])
        ids = torch.tensor(env_ids, device=self.device)
        self._put("geom_size", ids, body.geom, [v.size for v in values])
        self._put("geom_rbound", ids, body.geom, [v.bounding_radius for v in values])
        self._put("geom_aabb", ids, (body.geom, 1), [v.half_extents for v in values])
        self._put("body_mass", ids, body.body, mass)
        self._put("body_subtreemass", ids, body.body, mass)
        self._put("body_inertia", ids, body.body, [v.inertia for v in values])
        self._put("body_invweight0", ids, body.body, np.stack([1 / mass, rotational], axis=-1))
        self._put("dof_invweight0", ids, slice(body.qvel, body.qvel + 3), np.repeat(1 / mass[:, None], 3, 1))
        self._put("dof_invweight0", ids, slice(body.qvel + 3, body.qvel + 6), np.repeat(rotational[:, None], 3, 1))
        # The world body's subtree holds every body: the model's total, plus each free body's change in mass.
        total = np.full(len(env_ids), self.world_mass)
        for other in self.bodies.values():
            total += np.array([other.values(env).mass for env in env_ids]) - other.default[1]
        self._put("body_subtreemass", ids, 0, total)


def quaternion_matrix(quaternion: Tensor) -> Tensor:
    """Rotation matrices (..., 3, 3) of unit quaternions (..., 4) in MuJoCo's (w, x, y, z) order."""
    w, x, y, z = quaternion.unbind(-1)
    rows = [
        1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
    ]  # fmt: skip
    return torch.stack(rows, -1).reshape(*quaternion.shape[:-1], 3, 3)
