"""Newton backend: GPU/CPU batched simulation via `SolverMuJoCo` + `SensorCamera` / standalone `ovrtx` rendering.

Install with `uv sync --extra newton` (or `--extra newton-rtx` for kit-less RTX ray tracing).
Supports both native OpenUSD scenes (with sparse SDF / hydroelastic contacts) and existing MJCF/URDF scenes.
CUDA replays a captured graph of each control step; CPU runs eagerly for local tests.
"""

from __future__ import annotations

import os
from typing import Literal

import newton
import numpy as np
import torch
import warp as wp
from newton.solvers import SolverMuJoCo
from torch import Tensor

from ..core.sim import Sim
from ..core.spec import SceneSpec
from .mjwarp_fields import WorldFields, quaternion_matrix
from .newton_model import LoadedNewtonScene, load_newton_scene
from .newton_render import OvrtxCameraRenderer, WarpCameraRenderer

MAX_DELAY_CONTROL_STEPS = 2


@wp.kernel
def _apply_servos(
    substep: int,
    decimation: int,
    dt: float,
    actuators: wp.array[int],
    history: wp.array3d[float],
    delay: wp.array[int],
    speed: wp.array[float],
    acceleration: wp.array[float],
    responding: wp.array[bool],
    frequency: wp.array2d[float],
    damping: wp.array2d[float],
    position: wp.array2d[float],
    velocity: wp.array2d[float],
    response: wp.array2d[float],
    response_velocity: wp.array2d[float],
    ctrl: wp.array2d[float],
):
    env, j = wp.tid()
    age = wp.max(0, delay[env] - substep + decimation - 1) // decimation
    goal = history[age, env, j]
    target = goal
    if wp.isfinite(speed[j]) or wp.isfinite(acceleration[j]):
        error = goal - position[env, j]
        limit = wp.min(speed[j], wp.abs(error) / dt)
        if wp.isfinite(acceleration[j]):
            limit = wp.min(limit, wp.sqrt(2.0 * acceleration[j] * wp.abs(error)))
        desired = wp.sign(error) * limit
        dv = acceleration[j] * dt
        v = velocity[env, j] + wp.clamp(desired - velocity[env, j], -dv, dv)
        target = position[env, j] + v * dt
        if (goal - target) * error < 0.0:
            target = goal
            v = 0.0
        position[env, j] = target
        velocity[env, j] = v
    w = frequency[env, j]
    if responding[j]:
        v = response_velocity[env, j]
        v += dt * (w * w * (target - response[env, j]) - 2.0 * damping[env, j] * w * v)
        target = response[env, j] + v * dt
        response[env, j] = target
        response_velocity[env, j] = v
    ctrl[env, actuators[j]] = target


@wp.kernel
def _count_mjw_contacts(
    count: wp.array[int],
    worlds: wp.array[int],
    geoms: wp.array[wp.vec2i],
    distances: wp.array[float],
    robot: wp.array[bool],
    result: wp.array2d[float],
):
    i = wp.tid()
    if i >= count[0] or distances[i] >= 0.0:
        return
    pair = geoms[i]
    a = pair[0] >= 0 and robot[pair[0]]
    b = pair[1] >= 0 and robot[pair[1]]
    if a and b:
        wp.atomic_add(result, worlds[i], 0, 1.0)
    elif a or b:
        wp.atomic_add(result, worlds[i], 1, 1.0)


@wp.kernel
def _count_newton_contacts(
    count: wp.array[int],
    shape0: wp.array[int],
    shape1: wp.array[int],
    shape_body: wp.array[int],
    body_world: wp.array[int],
    robot_body: wp.array[bool],
    result: wp.array2d[float],
):
    i = wp.tid()
    if i >= count[0]:
        return
    s0, s1 = shape0[i], shape1[i]
    if s0 < 0 or s1 < 0:
        return
    b0, b1 = shape_body[s0], shape_body[s1]
    a = b0 >= 0 and robot_body[b0]
    b = b1 >= 0 and robot_body[b1]
    w = body_world[b0] if b0 >= 0 else (body_world[b1] if b1 >= 0 else -1)
    if w < 0:
        return
    if a and b:
        wp.atomic_add(result, w, 0, 1.0)
    elif a or b:
        wp.atomic_add(result, w, 1, 1.0)


class _NewtonServos:
    """Device-side command delay, speed/acceleration limits, and 2nd-order servo response."""

    def __init__(self, scene: SceneSpec, loaded: LoadedNewtonScene, num_envs: int, device: torch.device):
        self.scene = scene
        profile = loaded.profile
        shape = (num_envs, len(loaded.actuator_ctrl_ids))
        self.history = torch.zeros(MAX_DELAY_CONTROL_STEPS + 1, *shape, device=device)
        self.delay = torch.zeros(num_envs, device=device, dtype=torch.int32)
        self.position, self.velocity, self.response, self.response_velocity = (
            torch.zeros(shape, device=device) for _ in range(4)
        )
        self.base_frequency = torch.tensor(profile.base_response_frequency, device=device, dtype=torch.float32)
        self.base_damping = torch.tensor(profile.base_response_damping, device=device, dtype=torch.float32)
        self.frequency = self.base_frequency.repeat(num_envs, 1)
        self.damping = self.base_damping.repeat(num_envs, 1)
        self.inputs = [
            wp.array(loaded.actuator_ctrl_ids, dtype=wp.int32),
            wp.from_torch(self.history),
            wp.from_torch(self.delay),
            wp.array(profile.max_speed, dtype=wp.float32),
            wp.array(profile.max_acceleration, dtype=wp.float32),
            wp.array(profile.responding, dtype=wp.bool),
            wp.from_torch(self.frequency),
            wp.from_torch(self.damping),
            wp.from_torch(self.position),
            wp.from_torch(self.velocity),
            wp.from_torch(self.response),
            wp.from_torch(self.response_velocity),
        ]

    def reset(self, ids: Tensor, pos: Tensor) -> None:
        self.position[ids] = self.response[ids] = pos
        self.velocity[ids] = self.response_velocity[ids] = 0
        self.history[:, ids] = pos

    def set_delay(self, ids: Tensor, delay: Tensor) -> None:
        steps = torch.round(delay.to(self.delay.device) / self.scene.physics_dt)
        longest = (len(self.history) - 1) * self.scene.decimation
        if not ((steps >= 0) & (steps <= longest)).all():
            raise ValueError(f"action delays must be within [0, {longest * self.scene.physics_dt:.3f}] s")
        self.delay[ids] = steps.int()

    def set_response(self, ids: Tensor, frequency: Tensor, damping: Tensor) -> None:
        self.frequency[ids] = self.base_frequency * frequency.to(self.base_frequency)
        self.damping[ids] = self.base_damping * damping.to(self.base_damping)

    def command(self, goal: Tensor) -> None:
        for i in range(len(self.history) - 1, 0, -1):
            self.history[i].copy_(self.history[i - 1])
        self.history[0].copy_(goal)

    def apply(self, substep: int, ctrl_2d: wp.array) -> None:
        wp.launch(
            _apply_servos,
            dim=self.position.shape,
            inputs=[substep, self.scene.decimation, self.scene.physics_dt, *self.inputs],
            outputs=[ctrl_2d],
        )


def _quat_xyzw_to_matrix(q: Tensor) -> Tensor:
    """Rotation matrices `(..., 3, 3)` from Warp `(x, y, z, w)` unit quaternions."""
    x, y, z, w = q.unbind(-1)
    return quaternion_matrix(torch.stack([w, x, y, z], dim=-1))


class NewtonSim(Sim):
    REQUIRES = "newton"

    def __init__(
        self,
        scene: SceneSpec,
        num_envs: int,
        device: str | torch.device | None = None,
        *,
        renderer: Literal["warp", "optix", "rtx"] | None = None,
        use_newton_contacts: bool = False,
    ):
        dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        if dev.type not in ("cpu", "cuda"):
            raise ValueError("newton requires a CPU or CUDA device")
        if dev.type == "cuda" and dev.index is None:
            dev = torch.device("cuda", torch.cuda.current_device())
        super().__init__(scene, num_envs, dev)

        self._renderer_kind = renderer or os.environ.get("ELBOWS_NEWTON_RENDERER", "warp")
        if self._renderer_kind not in ("warp", "optix", "rtx"):
            raise ValueError(f"unknown Newton renderer {self._renderer_kind!r}; choose 'warp', 'optix', or 'rtx'")
        self._use_newton_contacts = use_newton_contacts

        wp.init()
        wp_device = f"cuda:{dev.index}" if dev.type == "cuda" else "cpu"

        self._loaded = load_newton_scene(scene, num_envs)
        self._limits = self._loaded.limits.to(dev)
        self.action_mapping = self._loaded.action_mapping.to(dev, torch.float32)

        full = newton.ModelBuilder()
        full.replicate(self._loaded.template, num_envs)
        with self._scope():
            self.model = full.finalize(device=wp_device)
            self.state_0 = self.model.state()
            self.state_1 = self.model.state()
            self.control = self.model.control()
            self._collision_pipeline = newton.CollisionPipeline(self.model) if use_newton_contacts else None
            self._contacts = self._collision_pipeline.contacts() if self._collision_pipeline is not None else None
            self.solver = SolverMuJoCo(
                self.model,
                use_mujoco_contacts=not use_newton_contacts,
                njmax=scene.max_constraint_rows,
            )

            # Per-world strides in Newton's flat buffers.
            self._bodies_per_world = self.model.body_count // num_envs
            self._q_per_world = self.model.joint_coord_count // num_envs
            self._qd_per_world = self.model.joint_dof_count // num_envs

            # Torch views of state buffers, shaped (num_envs, per_world, ...).
            self._joint_q = wp.to_torch(self.state_0.joint_q).view(num_envs, self._q_per_world)
            self._joint_qd = wp.to_torch(self.state_0.joint_qd).view(num_envs, self._qd_per_world)
            self._body_q = wp.to_torch(self.state_0.body_q).view(num_envs, self._bodies_per_world, 7)
            self._body_qd = wp.to_torch(self.state_0.body_qd).view(num_envs, self._bodies_per_world, 6)

            # Control buffer view: MJCF actuators read `control.mujoco.ctrl`; USD native drives read `joint_target_q`
            # or `joint_f`.
            if (
                self._loaded.use_mujoco_ctrl
                and hasattr(self.control, "mujoco")
                and self.control.mujoco.ctrl is not None
            ):
                ctrl_wp = self.control.mujoco.ctrl
            elif self._loaded.use_joint_force:
                ctrl_wp = self.control.joint_f
            else:
                ctrl_wp = self.control.joint_target_q
            self._ctrl_per_world = len(ctrl_wp) // num_envs
            self._ctrl = wp.to_torch(ctrl_wp).view(num_envs, self._ctrl_per_world)
            self._ctrl_wp = wp.from_torch(self._ctrl)

            self._q_idx = torch.as_tensor(self._loaded.q_offsets, device=dev, dtype=torch.long)
            self._qd_idx = torch.as_tensor(self._loaded.qd_offsets, device=dev, dtype=torch.long)
            self._act_idx = torch.as_tensor(self._loaded.actuator_ctrl_ids, device=dev, dtype=torch.long)

            # Default initial state snapshot for fast partial resets.
            newton.eval_fk(self.model, self.state_0.joint_q, self.state_0.joint_qd, self.state_0)
            self._default_q = self._joint_q.clone()
            self._default_qd = self._joint_qd.clone()
            self._default_body_q = self._body_q.clone()
            self._default_body_qd = self._body_qd.clone()

            # Mocap marker index map in `solver.mjw_data.mocap_pos`.
            self._marker_mocap: dict[str, int] = {}
            mj_m = self.solver.mj_model
            self._default_mocap: Tensor | None = None
            if mj_m.nmocap > 0:
                self._default_mocap = wp.to_torch(self.solver.mjw_data.mocap_pos).clone()
                for m_name, b_idx in self._loaded.markers.items():
                    mj_bid = self._find_mj_body(m_name, b_idx)
                    mid = int(mj_m.body_mocapid[mj_bid])
                    if mid < 0:
                        raise ValueError(f"marker {m_name!r} is not a mocap body in SolverMuJoCo")
                    self._marker_mocap[m_name] = mid

            # Robot contact masks (for both MuJoCo contacts and Newton CollisionPipeline contacts).
            self._mj_robot_body = self._build_mj_robot_body_mask(dev)
            self._mj_geom_body = torch.as_tensor(mj_m.geom_bodyid, device=dev, dtype=torch.long)
            self._mj_robot_geom = self._mj_robot_body[self._mj_geom_body]
            self._newton_robot_body = torch.as_tensor(
                np.tile(self._loaded.robot_body_mask, num_envs), device=dev, dtype=torch.bool
            )
            self._contact_ids = wp.array(np.arange(self.solver.mjw_data.naconmax), dtype=int)
            self._contact_forces = wp.zeros(self.solver.mjw_data.naconmax, dtype=wp.spatial_vector)

            # Per-world body size/mass and contact properties backed by `solver.mjw_model`.
            self._fields: WorldFields | None = None
            self._mjw_body_names: dict[str, str] = {}
            if scene.bodies or self.solver.mj_model.ngeom > 0:
                self._fields = self._init_world_fields(dev)

            self._servos = _NewtonServos(scene, self._loaded, num_envs, dev) if self._loaded.profile.active else None
            if self._servos is not None:
                self._servos.reset(torch.arange(num_envs, device=dev), self.joint_pos())

        # Precompute site local transforms on `dev` for fast vectorized `frame_pos` / `frame_rot`.
        self._frame_local: dict[str, tuple[int, Tensor | None, Tensor | None]] = {}
        for f_name, fb in self._loaded.frames.items():
            if fb.local_pos is None or fb.local_quat_xyzw is None:
                self._frame_local[f_name] = (fb.body_idx, None, None)
            else:
                lp = torch.tensor(fb.local_pos, device=dev, dtype=torch.float32)
                lr = _quat_xyzw_to_matrix(torch.tensor(fb.local_quat_xyzw, device=dev, dtype=torch.float32))
                self._frame_local[f_name] = (fb.body_idx, lp, lr)

        self._renderer_impl: WarpCameraRenderer | OvrtxCameraRenderer | None = None
        self._dirty = True
        self._mjw_contacts_dirty = True
        self._body_states: dict[str, Tensor] = {}
        self._graphs: dict[str, wp.Graph] = {}
        self._warmed: set[str] = set()

    def _scope(self):
        if self.device.type == "cuda":
            return wp.ScopedStream(wp.stream_from_torch(self.device), sync_enter=False)
        return wp.ScopedDevice("cpu")

    def _find_mj_body(self, name: str, newton_body_idx: int | None = None) -> int:
        mj_m = self.solver.mj_model
        names = [mj_m.body(i).name for i in range(mj_m.nbody)]
        for i, n in enumerate(names):
            if n == name or n.endswith((f"_{name}", f"/{name}")):
                return i
        if newton_body_idx is not None and newton_body_idx + 1 < mj_m.nbody:
            return newton_body_idx + 1
        raise KeyError(f"body {name!r} not found in SolverMuJoCo model ({names[:20]})")

    def _build_mj_robot_body_mask(self, dev: torch.device) -> Tensor:
        mj_m = self.solver.mj_model
        mask = np.zeros(mj_m.nbody, dtype=bool)
        if self.scene.robot is not None:
            for b_idx, is_robot in enumerate(self._loaded.robot_body_mask):
                if is_robot:
                    lbl = self._loaded.template.body_label[b_idx].rsplit("/", 1)[-1]
                    try:
                        mask[self._find_mj_body(lbl, b_idx)] = True
                    except KeyError:
                        pass
        return torch.as_tensor(mask, device=dev, dtype=torch.bool)

    def _init_world_fields(self, dev: torch.device) -> WorldFields | None:
        mj_m = self.solver.mj_model
        resolved_bodies: list[str] = []
        for name, fb in self._loaded.free_bodies.items():
            mj_bid = self._find_mj_body(name, fb.body_idx)
            mj_name = mj_m.body(mj_bid).name
            self._mjw_body_names[name] = mj_name
            resolved_bodies.append(mj_name)
        try:
            return WorldFields(mj_m, self.solver.mjw_model, resolved_bodies, self.num_envs, dev)
        except (KeyError, ValueError):
            return None

    def _refresh_state_views(self) -> None:
        self._joint_q = wp.to_torch(self.state_0.joint_q).view(self.num_envs, self._q_per_world)
        self._joint_qd = wp.to_torch(self.state_0.joint_qd).view(self.num_envs, self._qd_per_world)
        self._body_q = wp.to_torch(self.state_0.body_q).view(self.num_envs, self._bodies_per_world, 7)
        self._body_qd = wp.to_torch(self.state_0.body_qd).view(self.num_envs, self._bodies_per_world, 6)

    def _forget_graphs(self) -> None:
        self._graphs.clear()
        self._warmed.clear()

    def _state_changed(self) -> None:
        self._dirty = True
        self._mjw_contacts_dirty = True
        self._body_states.clear()

    def _apply_model_changes(self) -> None:
        if self._fields is None:
            return
        with self._scope():
            self._fields.flush()
        if self._fields.relaid:
            self._fields.relaid = False
            self._forget_graphs()

    def _launch(self, name: str, operation) -> None:
        with self._scope():
            if self.device.type == "cpu" or name not in self._warmed:
                operation()
                self._warmed.add(name)
                return
            if name not in self._graphs:
                with wp.ScopedStream(wp.Stream()), wp.ScopedCapture() as capture:
                    operation()
                self._graphs[name] = capture.graph
            wp.capture_launch(self._graphs[name])

    def _advance_step(self) -> None:
        """Advance `scene.decimation` physics substeps, leaving the final state in `self.state_0`."""
        s0, s1 = self.state_0, self.state_1
        for i in range(self.scene.decimation):
            if self._servos is not None:
                self._servos.apply(i, self._ctrl_wp)
            if self._collision_pipeline is not None:
                self._collision_pipeline.collide(s0, self._contacts)
            self.solver.step(s0, s1, self.control, self._contacts, self.scene.physics_dt)
            s0, s1 = s1, s0
        if s0 is not self.state_0:
            self.state_0.assign(s0)

    def _sync(self) -> None:
        if not self._dirty:
            return
        self._apply_model_changes()
        with self._scope():
            newton.eval_fk(self.model, self.state_0.joint_q, self.state_0.joint_qd, self.state_0)
            # Re-apply mocap marker poses after eval_fk so kinematic markers stay where set_marker_pos placed them.
            if self._marker_mocap:
                mocap = wp.to_torch(self.solver.mjw_data.mocap_pos)
                for m_name, mid in self._marker_mocap.items():
                    self._body_q[:, self._loaded.markers[m_name], :3] = mocap[:, mid]
        self._dirty = False

    # --- control ---------------------------------------------------------------------------------
    def target_of(self, action: Tensor) -> Tensor:
        return self.action_mapping.target_of(action.to(self.device, torch.float32))

    def action_of(self, q: Tensor) -> Tensor:
        return self.action_mapping.action_of(q.to(self.device, torch.float32))

    def set_action(self, action: Tensor) -> None:
        goal = self.target_of(action.detach())
        if self._servos is None:
            self._ctrl[:, self._act_idx] = goal
        else:
            self._servos.command(goal)

    def set_action_delay(self, env_ids: Tensor, delay: Tensor) -> None:
        if self._servos is None:
            with self._scope():
                self._servos = _NewtonServos(self.scene, self._loaded, self.num_envs, self.device)
            self._servos.reset(torch.arange(self.num_envs, device=self.device), self.joint_pos())
            self._forget_graphs()
        self._servos.set_delay(env_ids.to(self.device), delay)

    def set_servo_response_scale(self, env_ids: Tensor, frequency: Tensor, damping: Tensor) -> None:
        if self._servos is None or not self._loaded.profile.responding.any():
            raise ValueError("no actuator in this scene has a response stage to scale")
        self._servos.set_response(env_ids.to(self.device), frequency, damping)

    def step(self) -> None:
        self._apply_model_changes()
        self._launch("step", self._advance_step)
        self._dirty = False
        self._mjw_contacts_dirty = False
        self._body_states.clear()

    # --- state reads -----------------------------------------------------------------------------
    def joint_pos(self) -> Tensor:
        return self._joint_q[:, self._q_idx].clone()

    def joint_vel(self) -> Tensor:
        return self._joint_qd[:, self._qd_idx].clone()

    def joint_limits(self) -> Tensor:
        return self._limits

    def frame_pos(self, name: str) -> Tensor:
        self._sync()
        b_idx, local_pos, _ = self._frame_local[name]
        if b_idx < 0:
            assert local_pos is not None
            return local_pos.unsqueeze(0).expand(self.num_envs, 3).clone()
        b_pos = self._body_q[:, b_idx, :3]
        if local_pos is None:
            return b_pos.clone()
        b_rot = _quat_xyzw_to_matrix(self._body_q[:, b_idx, 3:7])
        return b_pos + (b_rot @ local_pos)

    def frame_rot(self, name: str) -> Tensor:
        self._sync()
        b_idx, _, local_rot = self._frame_local[name]
        if b_idx < 0:
            assert local_rot is not None
            return local_rot.unsqueeze(0).expand(self.num_envs, 3, 3).clone()
        b_rot = _quat_xyzw_to_matrix(self._body_q[:, b_idx, 3:7])
        return b_rot.clone() if local_rot is None else (b_rot @ local_rot)

    def robot_contacts(self) -> Tensor:
        result = torch.zeros(self.num_envs, 2, device=self.device)
        if self.scene.robot is None:
            return result
        self._sync()
        if self._use_newton_contacts and self._collision_pipeline is not None and self._contacts is not None:
            with self._scope():
                self._collision_pipeline.collide(self.state_0, self._contacts)
                wp.launch(
                    _count_newton_contacts,
                    dim=self._contacts.rigid_contact_max,
                    inputs=[
                        self._contacts.rigid_contact_count,
                        self._contacts.rigid_contact_shape0,
                        self._contacts.rigid_contact_shape1,
                        self.model.shape_body,
                        self.model.body_world,
                        wp.from_torch(self._newton_robot_body),
                    ],
                    outputs=[wp.from_torch(result)],
                )
            return result

        if self._mjw_contacts_dirty:
            # State was edited directly since the last `step()`; evaluate Newton's collision pipeline for exact contacts.
            if self._collision_pipeline is None:
                with self._scope():
                    self._collision_pipeline = newton.CollisionPipeline(self.model)
                    self._contacts = self._collision_pipeline.contacts()
            assert self._contacts is not None
            with self._scope():
                self._collision_pipeline.collide(self.state_0, self._contacts)
                wp.launch(
                    _count_newton_contacts,
                    dim=self._contacts.rigid_contact_max,
                    inputs=[
                        self._contacts.rigid_contact_count,
                        self._contacts.rigid_contact_shape0,
                        self._contacts.rigid_contact_shape1,
                        self.model.shape_body,
                        self.model.body_world,
                        wp.from_torch(self._newton_robot_body),
                    ],
                    outputs=[wp.from_torch(result)],
                )
            return result

        with self._scope():
            c = self.solver.mjw_data.contact
            wp.launch(
                _count_mjw_contacts,
                dim=self.solver.mjw_data.naconmax,
                inputs=[
                    self.solver.mjw_data.nacon,
                    c.worldid,
                    c.geom,
                    c.dist,
                    wp.from_torch(self._mj_robot_geom),
                ],
                outputs=[wp.from_torch(result)],
            )
        return result

    def robot_contact_force(self, allowed_bodies: tuple[str, ...] = ()) -> Tensor:
        result = torch.zeros(self.num_envs, device=self.device)
        if self.scene.robot is None:
            return result
        self._sync()
        import mujoco_warp as mjw

        allowed = torch.zeros_like(self._mj_robot_body)
        for name in allowed_bodies:
            allowed[self._find_mj_body(name)] = True
        with self._scope():
            self._contact_forces.zero_()
            mjw.contact_force(
                self.solver.mjw_model, self.solver.mjw_data, self._contact_ids, False, self._contact_forces
            )
        c = self.solver.mjw_data.contact
        normal = wp.to_torch(self._contact_forces)[:, 0]
        geoms = wp.to_torch(c.geom).long()
        bodies = self._mj_geom_body[geoms.clamp(min=0)]
        robot = self._mj_robot_body[bodies] & (geoms >= 0)
        counted = (
            (torch.arange(len(normal), device=self.device) < wp.to_torch(self.solver.mjw_data.nacon))
            & (robot[:, 0] | robot[:, 1])
            & ~allowed[bodies].any(-1)
            & (wp.to_torch(c.dist) < 0)
        )
        worlds = wp.to_torch(c.worldid).long().clamp(0, self.num_envs - 1)
        return result.index_add_(0, worlds, torch.where(counted, normal, 0.0))

    # --- state writes ----------------------------------------------------------------------------
    def reset(self, env_ids: Tensor) -> None:
        ids = env_ids.to(self.device)
        self._joint_q[ids] = self._default_q[ids]
        self._joint_qd[ids] = self._default_qd[ids]
        self._body_q[ids] = self._default_body_q[ids]
        self._body_qd[ids] = self._default_body_qd[ids]
        self._ctrl[ids] = 0.0
        if self._default_mocap is not None:
            wp.to_torch(self.solver.mjw_data.mocap_pos)[ids] = self._default_mocap[ids]
        if self._servos is not None:
            self._servos.reset(ids, self._joint_q[ids[:, None], self._q_idx])
        self._state_changed()

    def set_joint_state(self, env_ids: Tensor, pos: Tensor, vel: Tensor) -> None:
        ids = env_ids.to(self.device)
        pos_d = pos.detach().to(self._joint_q)
        vel_d = vel.detach().to(self._joint_qd)
        self._joint_q[ids[:, None], self._q_idx] = pos_d
        self._joint_qd[ids[:, None], self._qd_idx] = vel_d
        if self._servos is not None:
            self._servos.reset(ids, pos_d)
        self._state_changed()

    def set_marker_pos(self, name: str, env_ids: Tensor, pos: Tensor) -> None:
        ids = env_ids.to(self.device)
        pos_d = pos.detach().to(self._body_q)
        self._body_q[ids, self._loaded.markers[name], :3] = pos_d
        if name in self._marker_mocap:
            wp.to_torch(self.solver.mjw_data.mocap_pos)[ids, self._marker_mocap[name]] = pos_d
        self._state_changed()

    # --- free bodies -----------------------------------------------------------------------------
    def body_state(self, name: str) -> Tensor:
        self._sync()
        if name not in self._body_states:
            fb = self._loaded.free_bodies[name]
            q = self._joint_q[:, fb.q_start : fb.q_start + 7]
            qd = self._joint_qd[:, fb.qd_start : fb.qd_start + 6]
            # Convert Warp (x, y, z, w) -> Sim (w, x, y, z).
            quat_wxyz = torch.cat([q[:, 6:7], q[:, 3:6]], dim=-1)
            self._body_states[name] = torch.cat([q[:, :3], quat_wxyz, qd[:, :3], qd[:, 3:6]], dim=-1)
        return self._body_states[name].clone()

    def set_body_state(self, name: str, env_ids: Tensor, state: Tensor) -> None:
        fb = self._loaded.free_bodies[name]
        ids = env_ids.to(self.device)
        s = state.detach().to(self._joint_q)
        quat_wxyz = s[:, 3:7] / s[:, 3:7].norm(dim=-1, keepdim=True)
        quat_xyzw = torch.cat([quat_wxyz[:, 1:4], quat_wxyz[:, 0:1]], dim=-1)
        self._joint_q[ids, fb.q_start : fb.q_start + 3] = s[:, :3]
        self._joint_q[ids, fb.q_start + 3 : fb.q_start + 7] = quat_xyzw
        self._joint_qd[ids, fb.qd_start : fb.qd_start + 6] = s[:, 7:13]
        self._body_q[ids, fb.body_idx, :3] = s[:, :3]
        self._body_q[ids, fb.body_idx, 3:7] = quat_xyzw
        self._body_qd[ids, fb.body_idx, :6] = s[:, 7:13]
        self._state_changed()

    def set_body_size_and_mass(
        self,
        name: str,
        env_ids: Tensor,
        size: Tensor,
        mass: Tensor,
        hollowness: Tensor | None = None,
    ) -> None:
        if self._fields is None or name not in self._mjw_body_names:
            raise NotImplementedError(f"NewtonSim cannot resize body {name!r} in this scene")
        mj_name = self._mjw_body_names[name]
        body, envs = self._fields.bodies[mj_name], env_ids.tolist()
        size_np = size.detach().cpu().double().numpy()
        mass_np = mass.detach().cpu().double().numpy()
        hollow_np = np.zeros(len(mass_np)) if hollowness is None else hollowness.detach().cpu().double().numpy()
        for k, env in enumerate(envs):
            body.set_size_and_mass(env, size_np[k], float(mass_np[k]), float(hollow_np[k]))
        self._fields.queue_body(mj_name, envs)
        self._state_changed()

    def set_contact_properties(
        self,
        name: str,
        env_ids: Tensor,
        friction: Tensor | None = None,
        timeconst: Tensor | None = None,
        dampratio: Tensor | None = None,
    ) -> None:
        if self._fields is None:
            raise NotImplementedError("NewtonSim cannot vary contact properties in this scene")
        envs = env_ids.tolist()
        mj_name = self._resolve_mj_contact_name(name)
        fric_np = None if friction is None else friction.detach().cpu().double().numpy()
        tc_np = None if timeconst is None else timeconst.detach().cpu().double().numpy()
        dr_np = None if dampratio is None else dampratio.detach().cpu().double().numpy()
        self._fields.contacts.set(mj_name, envs, fric_np, tc_np, dr_np)
        self._fields.queue_contacts(envs, fric_np is not None, tc_np is not None or dr_np is not None)
        self._state_changed()

    def _resolve_mj_contact_name(self, name: str) -> str:
        """Resolve a bare body or geom name to its name in `solver.mj_model` (which Newton may prefix)."""
        if name in self._mjw_body_names:
            return self._mjw_body_names[name]
        mj_m = self.solver.mj_model
        for accessor, count in ((mj_m.geom, mj_m.ngeom), (mj_m.body, mj_m.nbody)):
            names = [accessor(i).name for i in range(count)]
            if name in names:
                return name
            for cand in names:
                if cand.endswith((f"_{name}", f"/{name}")) or f"/{name}_" in cand:
                    return cand
        return name

    # --- rendering -------------------------------------------------------------------------------
    def _ensure_renderer(self) -> WarpCameraRenderer | OvrtxCameraRenderer:
        if self._renderer_impl is None:
            if self._renderer_kind == "rtx":
                self._renderer_impl = OvrtxCameraRenderer(
                    self.model, self._bodies_per_world, self.num_envs, self.device
                )
            else:
                self._renderer_impl = WarpCameraRenderer(
                    self.model, self.num_envs, self.device, backend=self._renderer_kind
                )
        return self._renderer_impl

    def render(self, camera: str, env_ids: Tensor | None = None, width: int = 256, height: int = 256) -> Tensor:
        self._sync()
        if camera not in self._loaded.cameras:
            raise KeyError(f"camera {camera!r} not in scene.cameras ({self.scene.cameras})")
        return self._ensure_renderer().render(self.state_0, self._loaded.cameras[camera], env_ids, width, height)

    def close(self) -> None:
        self._forget_graphs()
        if self._renderer_impl is not None:
            self._renderer_impl.close()
            self._renderer_impl = None
