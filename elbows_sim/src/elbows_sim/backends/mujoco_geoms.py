"""Per-env contact properties of geoms in a shared MuJoCo model: friction and contact softness.

Like `mujoco_bodies`, all envs share one MjModel: each geom an env changed keeps every env's values here, and
`apply` writes one env's values into the model before the backend steps, forwards or renders that env. MuJoCo
combines two geoms in contact by taking the larger of each friction coefficient and the solmix-weighted mean of
their `solref` (equal weights by default).
"""

from __future__ import annotations

import mujoco
import numpy as np


class GeomContacts:
    def __init__(self, model: mujoco.MjModel, num_envs: int):
        self.num_envs = num_envs
        # Geoms some env changed, and each env's friction (sliding, torsional, rolling) and solref for them.
        self.geoms: list[int] = []
        self.friction = np.zeros((num_envs, 0, 3))
        self.solref = np.zeros((num_envs, 0, 2))
        self._model = model

    def geoms_named(self, name: str) -> list[int]:
        """A geom by name, or every geom of a body by the body's name (none for a body without geoms)."""
        m = self._model
        geom = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, name)
        if geom >= 0:
            return [geom]
        body = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, name)
        if body < 0:
            raise KeyError(f"no geom or body named {name!r}")
        start, count = int(m.body_geomadr[body]), int(m.body_geomnum[body])
        return list(range(start, start + count))

    def _slot(self, geom: int) -> int:
        """Where `geom`'s per-env values live, adding it (with the model's own values for every env) if new."""
        if geom in self.geoms:
            return self.geoms.index(geom)
        self.geoms.append(geom)
        friction = np.tile(self._model.geom_friction[geom], (self.num_envs, 1, 1))
        solref = np.tile(self._model.geom_solref[geom], (self.num_envs, 1, 1))
        self.friction = np.concatenate([self.friction, friction], axis=1)
        self.solref = np.concatenate([self.solref, solref], axis=1)
        return len(self.geoms) - 1

    def set(
        self,
        name: str,
        envs: list[int],
        friction: np.ndarray | None,
        timeconst: np.ndarray | None,
        dampratio: np.ndarray | None = None,
    ) -> None:
        """Set `name`'s friction (one row of 3 per env), contact time constant and damping ratio (one each per
        env) in `envs`."""
        if friction is not None and np.any(friction < 0):
            raise ValueError(f"{name!r}: friction must be >= 0")
        if timeconst is not None and np.any(timeconst <= 0):
            raise ValueError(f"{name!r}: the contact time constant must be > 0")
        if dampratio is not None and np.any(dampratio <= 0):
            raise ValueError(f"{name!r}: the contact damping ratio must be > 0")
        slots = [self._slot(geom) for geom in self.geoms_named(name)]
        envs_column = np.asarray(envs)[:, None]
        if friction is not None:
            self.friction[envs_column, slots] = np.asarray(friction)[:, None]
        if timeconst is not None:
            self.solref[envs_column, slots, 0] = np.asarray(timeconst)[:, None]
        if dampratio is not None:
            self.solref[envs_column, slots, 1] = np.asarray(dampratio)[:, None]

    def apply(self, model: mujoco.MjModel, env: int) -> None:
        """Make the shared model hold env `env`'s contact properties."""
        if self.geoms:
            model.geom_friction[self.geoms] = self.friction[env]
            model.geom_solref[self.geoms] = self.solref[env]
