"""MJX backend: MuJoCo in JAX. All envs live in one batched `mjx.Data` and step under `jit(vmap(...))`.

Same MJCF, names and conventions as `mujoco_cpu.py`, so tasks and policies run unchanged. State stays
in JAX on the default JAX device (GPU when `jax[cuda12]` finds one, else CPU). Tensors cross to torch
through DLPack, which avoids copies when both libraries share a device. Rendering copies the
requested envs into a CPU `MjData` and uses MuJoCo's renderer, since MJX has none.
"""

from __future__ import annotations

import contextlib
import io
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import torch
from jaxtyping import Float, Int, UInt8
from torch import Tensor

with contextlib.redirect_stdout(io.StringIO()):  # MJX prints a warning when the optional warp impl is missing
    from mujoco import mjx

from ..core.sim import Sim
from ..core.spec import SceneSpec
from .mujoco_cpu import MujocoSim


# Module-level and taking the model as an argument, so envs with the same scene and env count share
# one compilation.
@partial(jax.jit, static_argnums=2)
def _step(mx: mjx.Model, d: mjx.Data, decimation: int) -> mjx.Data:
    def one(d):
        d = jax.lax.fori_loop(0, decimation, lambda _, d: mjx.step(mx, d), d)
        return mjx.kinematics(mx, d)  # mjx.step leaves positions one substep stale; refresh frames

    return jax.vmap(one)(d)


@jax.jit
def _forward(mx: mjx.Model, d: mjx.Data) -> mjx.Data:
    return jax.vmap(lambda d: mjx.forward(mx, d))(d)


@jax.jit
def _reset(d: mjx.Data, d0: mjx.Data, mask: jax.Array) -> mjx.Data:
    return jax.tree.map(lambda x, x0: jnp.where(mask.reshape(-1, *([1] * x0.ndim)), x0, x), d, d0)


class MjxSim(Sim):
    REQUIRES = "mujoco.mjx"

    def __init__(self, scene: SceneSpec, num_envs: int, device: str | torch.device | None = None):
        jax_dev = jax.devices()[0]
        default = "cuda" if jax_dev.platform == "gpu" else "cpu"
        super().__init__(scene, num_envs, torch.device(device or default))
        # Reuse the CPU backend for MJCF loading, name lookup and validation, and later for rendering.
        self._cpu = MujocoSim(scene, num_envs=1)
        if self._cpu._profile.active:
            raise NotImplementedError("the mjx backend doesn't model servo setpoint profiles or responses yet")
        m = self.model = self._cpu.model
        self._limits = self._cpu._limits.to(self.device)
        self._ctrl_offset = jnp.asarray(self._cpu._ctrl_offset, jnp.float32)
        self._ctrl_gain_neg = jnp.asarray(self._cpu._ctrl_gain_neg, jnp.float32)
        self._ctrl_gain_pos = jnp.asarray(self._cpu._ctrl_gain_pos, jnp.float32)
        self._qpos_adr = jnp.asarray(self._cpu._qpos_adr)
        self._qvel_adr = jnp.asarray(self._cpu._qvel_adr)
        self._act_ids = jnp.asarray(self._cpu._act_ids)

        self.mx = mjx.put_model(m, device=jax_dev)
        d0 = mjx.forward(self.mx, mjx.make_data(m, device=jax_dev))
        self._d0 = d0
        self.data = jax.tree.map(lambda x: jnp.broadcast_to(x, (num_envs, *x.shape)), d0)

        self._dirty = False
        # Per contact slot: which kind of robot contact it can be (geom pairs are fixed per model).
        rb = jnp.asarray(self._cpu._robot_body)[jnp.asarray(m.geom_bodyid)]
        g = d0.contact.geom
        r1, r2 = rb[g[:, 0]], rb[g[:, 1]]
        self._contact_kind = jnp.stack([r1 & r2, r1 ^ r2], axis=-1).astype(jnp.float32)  # [ncon, 2]

    # --- helpers ---------------------------------------------------------------------------------
    def _sync(self) -> None:
        if self._dirty:
            self.data = _forward(self.mx, self.data)
            self._dirty = False

    def _torch(self, x: jax.Array) -> torch.Tensor:
        return torch.from_dlpack(x).to(self.device, torch.float32)

    def _jax(self, x: torch.Tensor) -> jax.Array:
        dev = jax.devices()[0]
        x = x.detach().to(torch.float32).contiguous()
        if dev.platform == "cpu" or x.device.type != "cuda":
            return jax.device_put(jnp.asarray(x.cpu().numpy()), dev)
        return jax.dlpack.from_dlpack(x)

    def _ids(self, env_ids: Int[Tensor, " num_ids"]) -> jax.Array:
        return jnp.asarray(env_ids.detach().cpu().numpy())

    def _set(self, **fields: jax.Array) -> None:
        self.data = self.data.replace(**fields)
        self._dirty = True

    # --- Sim interface ---------------------------------------------------------------------------
    def set_action(self, action: Float[Tensor, "num_envs num_joints"]) -> None:
        a = jnp.clip(self._jax(action), -1, 1)
        ctrl = self._ctrl_offset + jnp.where(a < 0, self._ctrl_gain_neg, self._ctrl_gain_pos) * a
        self.data = self.data.replace(ctrl=self.data.ctrl.at[:, self._act_ids].set(ctrl))

    def target_of(self, action: Float[Tensor, "*batch num_joints"]) -> Float[Tensor, "*batch num_joints"]:
        return self._cpu.target_of(action.cpu()).to(self.device)

    def action_of(self, q: Float[Tensor, "*batch num_joints"]) -> Float[Tensor, "*batch num_joints"]:
        return self._cpu.action_of(q.cpu()).to(self.device)

    def step(self) -> None:
        self._sync()
        self.data = _step(self.mx, self.data, self.scene.decimation)

    def joint_pos(self) -> Float[Tensor, "num_envs num_joints"]:
        return self._torch(self.data.qpos[:, self._qpos_adr])

    def joint_vel(self) -> Float[Tensor, "num_envs num_joints"]:
        return self._torch(self.data.qvel[:, self._qvel_adr])

    def frame_pos(self, name: str) -> Float[Tensor, "num_envs 3"]:
        self._sync()
        kind, i = self._cpu._frames[name]
        arr = self.data.site_xpos if kind == "site" else self.data.xpos
        return self._torch(arr[:, i])

    def frame_rot(self, name: str) -> Float[Tensor, "num_envs 3 3"]:
        self._sync()
        kind, i = self._cpu._frames[name]
        arr = self.data.site_xmat if kind == "site" else self.data.xmat
        return self._torch(arr[:, i].reshape(self.num_envs, 3, 3))

    def robot_contacts(self) -> Float[Tensor, "num_envs 2"]:
        self._sync()
        pen = (self.data.contact.dist < 0).astype(jnp.float32)  # [N, ncon]
        return self._torch(pen @ self._contact_kind)

    def joint_limits(self) -> Float[Tensor, "num_joints 2"]:
        return self._limits

    def reset(self, env_ids: Int[Tensor, " num_ids"]) -> None:
        mask = jnp.zeros(self.num_envs, bool).at[self._ids(env_ids)].set(True)
        self.data = _reset(self.data, self._d0, mask)
        self._dirty = True

    def set_joint_state(
        self,
        env_ids: Int[Tensor, " num_ids"],
        pos: Float[Tensor, "num_ids num_joints"],
        vel: Float[Tensor, "num_ids num_joints"],
    ) -> None:
        ids = self._ids(env_ids)[:, None]
        d = self.data
        self._set(
            qpos=d.qpos.at[ids, self._qpos_adr].set(self._jax(pos)),
            qvel=d.qvel.at[ids, self._qvel_adr].set(self._jax(vel)),
        )

    def set_marker_pos(self, name: str, env_ids: Int[Tensor, " num_ids"], pos: Float[Tensor, "num_ids 3"]) -> None:
        mocap_id = int(self._cpu._markers[name])
        self._set(mocap_pos=self.data.mocap_pos.at[self._ids(env_ids), mocap_id].set(self._jax(pos)))

    def render(
        self, camera: str, env_ids: Int[Tensor, " num_ids"] | None = None, width: int = 256, height: int = 256
    ) -> UInt8[Tensor, "num_ids height width 3"]:
        ids = np.arange(self.num_envs) if env_ids is None else env_ids.cpu().numpy()
        qpos, qvel, mocap = (np.asarray(getattr(self.data, f))[ids] for f in ("qpos", "qvel", "mocap_pos"))
        cpu, d = self._cpu, self._cpu.datas[0]
        frames = []
        for k in range(len(ids)):
            d.qpos[:], d.qvel[:], d.mocap_pos[:] = qpos[k], qvel[k], mocap[k]
            cpu._dirty.add(0)
            frames.append(cpu.render(camera, torch.tensor([0]), width, height)[0])
        return torch.stack(frames).to(self.device)

    def close(self) -> None:
        self._cpu.close()
