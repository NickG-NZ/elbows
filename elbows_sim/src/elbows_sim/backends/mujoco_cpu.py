"""MuJoCo CPU backend: one MjData per env, stepped in groups on a few threads, each with its own MjModel copy.

This is the reference backend. It runs anywhere (including macOS) and is fast enough for small
state-based tasks with tens to hundreds of envs. For thousands of envs on a GPU, use `mjx.py`.
MuJoCo releases Python's GIL while it steps, so the threads run the physics in parallel. ELBOWS_SIM_THREADS sets
their number (default up to 4); each env is stepped the same way on any number of threads.
"""

from __future__ import annotations

import copy
import os
from concurrent.futures import ThreadPoolExecutor

import mujoco
import numpy as np
import torch
from jaxtyping import Float, Int, UInt8
from torch import Tensor

from ..core.actions import ActionMapping
from ..core.actuators import PositionServo
from ..core.setpoint import SetpointProfile
from ..core.sim import Sim
from ..core.spec import SceneSpec
from ..formats.urdf import urdf_links
from .mujoco_bodies import FreeBody
from .mujoco_geoms import GeomContacts
from .mujoco_model import load_model


def servo_limits(actuators: list, field: str, default: float = 0.0) -> np.ndarray:
    """Each joint's setpoint setting `field` if a position servo drives it, else `default` (off)."""
    return np.array([getattr(a, field) if isinstance(a, PositionServo) else default for a in actuators])


def stepping_threads(num_envs: int) -> int:
    """How many threads step the envs: ELBOWS_SIM_THREADS, else up to 4 (more gained little on an M-series Mac)."""
    requested = os.environ.get("ELBOWS_SIM_THREADS")
    threads = int(requested) if requested else min(4, os.cpu_count() or 1)
    return max(1, min(threads, num_envs))


class MujocoSim(Sim):
    REQUIRES = "mujoco"
    MAX_DELAY_CONTROL_STEPS = 2  # the longest command delay, in control steps

    def __init__(self, scene: SceneSpec, num_envs: int, device: str | torch.device | None = None):
        super().__init__(scene, num_envs, torch.device(device or "cpu"))
        m = self.model = load_model(scene)
        self.datas = [mujoco.MjData(m) for _ in range(num_envs)]

        jids = [self._id(mujoco.mjtObj.mjOBJ_JOINT, j) for j in scene.actuated_joints]
        for name, jid in zip(scene.actuated_joints, jids):
            if int(m.jnt_type[jid]) not in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE)):
                raise ValueError(f"actuated joint {name!r} must be a hinge or slide joint")
        self._qpos_adr = np.array([m.jnt_qposadr[j] for j in jids])
        self._qvel_adr = np.array([m.jnt_dofadr[j] for j in jids])

        self._act_ids = np.array([self._actuator_for(jid, name) for jid, name in zip(jids, scene.actuated_joints)])
        lo, hi = m.actuator_ctrlrange[self._act_ids].T
        if not np.all(m.actuator_ctrllimited[self._act_ids]):
            raise ValueError("every actuator needs a ctrlrange so normalised actions can be mapped onto it")
        # target = offset + gain * a, with its own gain for a < 0 and a >= 0 (see PositionServo.action_origin).
        acts = scene.robot.actuators if scene.robot else {}
        zero = np.array([getattr(acts.get(n), "action_origin", "middle") == "zero" for n in scene.actuated_joints])
        self.action_mapping = ActionMapping(torch.tensor(lo), torch.tensor(hi), torch.tensor(zero))
        self._ctrl_offset = self.action_mapping.offset.numpy()
        self._ctrl_gain_neg = self.action_mapping.negative.numpy()
        self._ctrl_gain_pos = self.action_mapping.positive.numpy()

        # Position servos whose setpoint is speed- or acceleration-limited move it every physics step.
        servos = [acts.get(n) for n in scene.actuated_joints]
        self._profile = SetpointProfile(
            num_envs,
            servo_limits(servos, "max_speed"),
            servo_limits(servos, "max_acceleration"),
            servo_limits(servos, "response_frequency"),
            servo_limits(servos, "response_damping", default=1.0),
        )
        self._goal = np.zeros((num_envs, len(scene.actuated_joints)))
        # Command delay (`set_action_delay`): each env's in physics steps, and the goals of the last control steps,
        # newest first, for envs whose delay reaches back past the current one.
        self._delay_substeps = np.zeros(num_envs, int)
        self._goal_history = np.zeros((self.MAX_DELAY_CONTROL_STEPS + 1, num_envs, len(scene.actuated_joints)))

        limited = m.jnt_limited[jids].astype(bool)
        rng = m.jnt_range[jids]
        self._limits = torch.tensor(
            np.where(limited[:, None], rng, [-np.inf, np.inf]), dtype=torch.float32, device=self.device
        )

        self._frames: dict[str, tuple[str, int]] = {}
        for name in scene.frames:
            sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, name)
            self._frames[name] = ("site", sid) if sid >= 0 else ("body", self._id(mujoco.mjtObj.mjOBJ_BODY, name))
        self._markers = {}
        for name in scene.markers:
            mocap_id = m.body_mocapid[self._id(mujoco.mjtObj.mjOBJ_BODY, name)]
            if mocap_id < 0:
                raise ValueError(f"marker {name!r} must be a mocap body")
            self._markers[name] = mocap_id
        for cam in scene.cameras:
            self._id(mujoco.mjtObj.mjOBJ_CAMERA, cam)
        self._bodies = {name: FreeBody(m, name, num_envs) for name in scene.bodies}
        self._contacts = GeomContacts(m, num_envs)

        self._robot_body = np.zeros(m.nbody, bool)  # bodies that came from the URDF
        if scene.robot is not None:
            for link in urdf_links(scene.robot.urdf):
                bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, link)
                if bid >= 0:
                    self._robot_body[bid] = True

        # One model copy per stepping thread, each stepping its own group of envs.
        threads = stepping_threads(num_envs)
        self._thread_models = [m, *(copy.copy(m) for _ in range(threads - 1))]
        self._env_groups = [group.tolist() for group in np.array_split(np.arange(num_envs), threads)]
        self._pool = ThreadPoolExecutor(threads) if threads > 1 else None

        self._renderers: dict[tuple[int, int], mujoco.Renderer] = {}
        self._dirty: set[int] = set()
        # Each free body's state in every env, as read since the last step; `_sync` refreshes the envs changed since.
        self._body_states: dict[str, np.ndarray] = {}
        for d in self.datas:
            mujoco.mj_forward(m, d)

    # --- helpers ---------------------------------------------------------------------------------
    def _id(self, kind: mujoco.mjtObj, name: str) -> int:
        i = mujoco.mj_name2id(self.model, kind, name)
        if i < 0:
            raise KeyError(f"{kind.name} {name!r} not found in {self.scene.name}")
        return i

    def _actuator_for(self, jid: int, name: str) -> int:
        m = self.model
        ids = [
            a
            for a in range(m.nu)
            if int(m.actuator_trntype[a]) == int(mujoco.mjtTrn.mjTRN_JOINT) and m.actuator_trnid[a, 0] == jid
        ]
        if len(ids) != 1:
            raise ValueError(f"joint {name!r} needs exactly one actuator, found {len(ids)}")
        return ids[0]

    def _use_env_model(self, i: int, model: mujoco.MjModel | None = None) -> None:
        """Write env `i`'s own body sizes, masses and contact properties into `model` (default: the main one) before
        using it for that env."""
        model = self.model if model is None else model
        for body in self._bodies.values():
            body.apply(model, i)
        self._contacts.apply(model, i)

    def _sync(self) -> None:
        for i in self._dirty:
            self._use_env_model(i)
            mujoco.mj_forward(self.model, self.datas[i])
            for name, states in self._body_states.items():
                states[i] = self._bodies[name].state(self.datas[i])
        self._dirty.clear()

    def _tensor(self, arr: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(arr, dtype=torch.float32, device=self.device)

    @staticmethod
    def _np(x: torch.Tensor) -> np.ndarray:
        return x.detach().to("cpu", torch.float64).numpy()

    # --- Sim interface ---------------------------------------------------------------------------
    def set_action(self, action: Float[Tensor, "num_envs num_joints"]) -> None:
        a = self._np(action.clamp(-1, 1))
        ctrl = self._ctrl_offset + np.where(a < 0, self._ctrl_gain_neg, self._ctrl_gain_pos) * a
        self._goal = ctrl
        self._goal_history[1:] = self._goal_history[:-1]
        self._goal_history[0] = ctrl
        if self._profile.active or self._delay_substeps.any():
            return  # `step` applies it, through the setpoints and after any delay
        for d, c in zip(self.datas, ctrl):
            d.ctrl[self._act_ids] = c

    def target_of(self, action: Float[Tensor, "*batch num_joints"]) -> Float[Tensor, "*batch num_joints"]:
        return self.action_mapping.target_of(action.to(self.device, torch.float32))

    def action_of(self, q: Float[Tensor, "*batch num_joints"]) -> Float[Tensor, "*batch num_joints"]:
        return self.action_mapping.action_of(q.to(self.device, torch.float32))

    def step(self) -> None:
        self._sync()
        if self._profile.active or self._delay_substeps.any():
            # The setpoint profile is open-loop in the goals, so each substep's setpoints can be computed up front
            # and each env stepped through all its substeps in turn.
            goals = [self._delayed_goal(substep) for substep in range(self.scene.decimation)]
            if self._profile.active:
                substeps = [self._profile.step(goal, self.scene.physics_dt) for goal in goals]
            else:
                substeps = goals
        else:
            substeps = [None] * self.scene.decimation
        if self._pool is None:
            self._step_group(self.model, self._env_groups[0], substeps)
        else:
            groups = [(model, group, substeps) for model, group in zip(self._thread_models, self._env_groups)]
            list(self._pool.map(lambda args: self._step_group(*args), groups))
        self._body_states.clear()

    def _step_group(self, model: mujoco.MjModel, env_ids: list[int], substeps: list[np.ndarray | None]) -> None:
        """Step envs `env_ids` through one control step with `model`, setting their controls to each substep's
        setpoints (None: leave them)."""
        for i in env_ids:
            d = self.datas[i]
            self._use_env_model(i, model)
            for setpoints in substeps:
                if setpoints is not None:
                    d.ctrl[self._act_ids] = setpoints[i]
                mujoco.mj_step(model, d)
            mujoco.mj_kinematics(model, d)  # mj_step leaves positions one substep stale; refresh frames

    def _delayed_goal(self, substep: int) -> np.ndarray:
        """The goal each env's servos see at physics step `substep` of this control step: the one set
        `_delay_substeps` physics steps earlier."""
        decimation = self.scene.decimation
        age = np.maximum(np.ceil((self._delay_substeps - substep) / decimation).astype(int), 0)
        return self._goal_history[age, np.arange(self.num_envs)]

    def set_action_delay(self, env_ids: Int[Tensor, " num_ids"], delay: Float[Tensor, " num_ids"]) -> None:
        substeps = np.rint(self._np(delay) / self.scene.physics_dt).astype(int)
        longest = self.MAX_DELAY_CONTROL_STEPS * self.scene.decimation
        if np.any(substeps < 0) or np.any(substeps > longest):
            raise ValueError(f"action delays must be within [0, {longest * self.scene.physics_dt:.3f}] s")
        self._delay_substeps[env_ids.tolist()] = substeps

    def set_servo_response_scale(
        self,
        env_ids: Int[Tensor, " num_ids"],
        frequency: Float[Tensor, "num_ids num_joints"],
        damping: Float[Tensor, "num_ids num_joints"],
    ) -> None:
        if not self._profile.responding.any():
            raise ValueError("no actuator in this scene has a response stage to scale")
        self._profile.set_response(env_ids.tolist(), self._np(frequency), self._np(damping))

    def set_contact_properties(
        self,
        name: str,
        env_ids: Int[Tensor, " num_ids"],
        friction: Float[Tensor, "num_ids 3"] | None = None,
        timeconst: Float[Tensor, " num_ids"] | None = None,
        dampratio: Float[Tensor, " num_ids"] | None = None,
    ) -> None:
        envs = env_ids.tolist()
        self._contacts.set(
            name,
            envs,
            None if friction is None else self._np(friction),
            None if timeconst is None else self._np(timeconst),
            None if dampratio is None else self._np(dampratio),
        )
        self._dirty.update(envs)

    def joint_pos(self) -> Float[Tensor, "num_envs num_joints"]:
        return self._tensor(np.stack([d.qpos[self._qpos_adr] for d in self.datas]))

    def joint_vel(self) -> Float[Tensor, "num_envs num_joints"]:
        return self._tensor(np.stack([d.qvel[self._qvel_adr] for d in self.datas]))

    def frame_pos(self, name: str) -> Float[Tensor, "num_envs 3"]:
        self._sync()
        kind, i = self._frames[name]
        attr = "site_xpos" if kind == "site" else "xpos"
        return self._tensor(np.stack([getattr(d, attr)[i] for d in self.datas]))

    def frame_rot(self, name: str) -> Float[Tensor, "num_envs 3 3"]:
        self._sync()
        kind, i = self._frames[name]
        attr = "site_xmat" if kind == "site" else "xmat"
        return self._tensor(np.stack([getattr(d, attr)[i].reshape(3, 3) for d in self.datas]))

    def robot_contacts(self) -> Float[Tensor, "num_envs 2"]:
        self._sync()
        out = np.zeros((self.num_envs, 2))
        rb, gb = self._robot_body, self.model.geom_bodyid
        for i, d in enumerate(self.datas):
            if d.ncon:
                g = d.contact.geom[: d.ncon]
                pen = d.contact.dist[: d.ncon] < 0
                r1, r2 = rb[gb[g[:, 0]]], rb[gb[g[:, 1]]]
                out[i, 0] = (pen & r1 & r2).sum()
                out[i, 1] = (pen & (r1 ^ r2)).sum()
        return self._tensor(out)

    def robot_contact_force(self, allowed_bodies: tuple[str, ...] = ()) -> Float[Tensor, " num_envs"]:
        self._sync()
        allowed = np.zeros(self.model.nbody, bool)
        for name in allowed_bodies:
            allowed[self._id(mujoco.mjtObj.mjOBJ_BODY, name)] = True
        rb, gb = self._robot_body, self.model.geom_bodyid
        out = np.zeros(self.num_envs)
        wrench = np.zeros(6)
        for i, d in enumerate(self.datas):
            if not d.ncon:
                continue
            b1, b2 = gb[d.contact.geom[: d.ncon, 0]], gb[d.contact.geom[: d.ncon, 1]]
            robot = rb[b1] | rb[b2]
            counted = robot & ~allowed[b1] & ~allowed[b2] & (d.contact.dist[: d.ncon] < 0)
            for j in np.flatnonzero(counted):
                mujoco.mj_contactForce(self.model, d, int(j), wrench)
                out[i] += wrench[0]
        return self._tensor(out)

    def joint_limits(self) -> Float[Tensor, "num_joints 2"]:
        return self._limits

    def reset(self, env_ids: Int[Tensor, " num_ids"]) -> None:
        for i in env_ids.tolist():
            mujoco.mj_resetData(self.model, self.datas[i])
            self._dirty.add(i)
        self._hold_setpoints(env_ids.tolist())

    def _hold_setpoints(self, env_ids: list[int]) -> None:
        """Setpoints and goals at the envs' joint positions, at rest (after a reset or a set state)."""
        positions = np.stack([self.datas[i].qpos[self._qpos_adr] for i in env_ids]) if env_ids else None
        if positions is None:
            return
        self._profile.reset(env_ids, positions)
        self._goal[env_ids] = positions
        self._goal_history[:, env_ids] = positions

    def set_joint_state(
        self,
        env_ids: Int[Tensor, " num_ids"],
        pos: Float[Tensor, "num_ids num_joints"],
        vel: Float[Tensor, "num_ids num_joints"],
    ) -> None:
        pos, vel = self._np(pos), self._np(vel)
        for k, i in enumerate(env_ids.tolist()):
            self.datas[i].qpos[self._qpos_adr] = pos[k]
            self.datas[i].qvel[self._qvel_adr] = vel[k]
            self._dirty.add(i)
        self._hold_setpoints(env_ids.tolist())

    def set_marker_pos(self, name: str, env_ids: Int[Tensor, " num_ids"], pos: Float[Tensor, "num_ids 3"]) -> None:
        mocap_id, pos = self._markers[name], self._np(pos)
        for k, i in enumerate(env_ids.tolist()):
            self.datas[i].mocap_pos[mocap_id] = pos[k]
            self._dirty.add(i)

    def body_state(self, name: str) -> Float[Tensor, "num_envs 13"]:
        self._sync()
        if name not in self._body_states:
            body = self._bodies[name]
            self._body_states[name] = np.stack([body.state(d) for d in self.datas])
        return self._tensor(self._body_states[name])

    def set_body_state(self, name: str, env_ids: Int[Tensor, " num_ids"], state: Float[Tensor, "num_ids 13"]) -> None:
        body, state = self._bodies[name], self._np(state)
        for k, i in enumerate(env_ids.tolist()):
            body.set_state(self.datas[i], state[k])
            self._dirty.add(i)

    def set_body_size_and_mass(
        self,
        name: str,
        env_ids: Int[Tensor, " num_ids"],
        size: Float[Tensor, "num_ids 3"],
        mass: Float[Tensor, " num_ids"],
        hollowness: Float[Tensor, " num_ids"] | None = None,
    ) -> None:
        body, size, mass = self._bodies[name], self._np(size), self._np(mass)
        hollow = np.zeros(len(mass)) if hollowness is None else self._np(hollowness)
        for k, i in enumerate(env_ids.tolist()):
            body.set_size_and_mass(i, size[k], float(mass[k]), float(hollow[k]))
            self._dirty.add(i)

    def _renderer(self, width: int, height: int):
        key = (width, height)
        if key not in self._renderers:
            self._renderers[key] = mujoco.Renderer(self.model, height=height, width=width)
        return self._renderers[key]

    def render_geom_ids(self, camera: str, width: int, height: int, env_id: int = 0) -> np.ndarray:
        """Visible MuJoCo geometry IDs for one camera, with -1 for background and other object types."""
        self._sync()
        self._use_env_model(env_id)
        renderer = self._renderer(width, height)
        renderer.enable_segmentation_rendering()
        try:
            renderer.update_scene(self.datas[env_id], camera=camera)
            ids = renderer.render()
            return np.where(ids[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM), ids[..., 0], -1)
        finally:
            renderer.disable_segmentation_rendering()

    def render(
        self, camera: str, env_ids: Int[Tensor, " num_ids"] | None = None, width: int = 256, height: int = 256
    ) -> UInt8[Tensor, "num_ids height width 3"]:
        self._sync()
        r = self._renderer(width, height)
        ids = range(self.num_envs) if env_ids is None else env_ids.tolist()
        frames = []
        for i in ids:
            self._use_env_model(i)
            r.update_scene(self.datas[i], camera=camera)
            frames.append(r.render())
        return torch.as_tensor(np.stack(frames), device=self.device)

    def close(self) -> None:
        if self._pool is not None:
            self._pool.shutdown()
        for r in self._renderers.values():
            r.close()
        self._renderers.clear()
