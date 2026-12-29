"""MuJoCo Warp. One batched simulation, with Torch views of Warp's device buffers.

Install with `uv sync --extra mjwarp`. CUDA replays a graph of a whole control step.
CPU runs the same kernels eagerly for contract tests. Only rendering uses CPU MuJoCo.
"""

from __future__ import annotations

import mujoco
import mujoco_warp as mjw
import numpy as np
import torch
import warp as wp
from torch import Tensor

from ..core.sim import Sim
from ..core.spec import SceneSpec
from .mjwarp_fields import WorldFields, quaternion_matrix
from .mjwarp_servos import Servos
from .mjwarp_trace import SubstepTrace
from .mujoco_cpu import MujocoSim


@wp.kernel
def _count_contacts(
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


class MjWarpSim(Sim):
    REQUIRES = "mujoco_warp"

    def __init__(self, scene: SceneSpec, num_envs: int, device: str | torch.device | None = None):
        dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        if dev.type not in ("cpu", "cuda"):
            raise ValueError("mjwarp requires a CPU or CUDA device")
        if dev.type == "cuda" and dev.index is None:
            dev = torch.device("cuda", torch.cuda.current_device())
        super().__init__(scene, num_envs, dev)
        # One host world supplies the validated model, name mappings and preview renderer.
        cpu = self._cpu = MujocoSim(scene, 1)
        self.model = cpu.model
        self._limits = cpu.joint_limits().to(dev)
        self._q = torch.as_tensor(cpu._qpos_adr, device=dev, dtype=torch.long)
        self._v = torch.as_tensor(cpu._qvel_adr, device=dev, dtype=torch.long)
        self._act = torch.as_tensor(cpu._act_ids, device=dev, dtype=torch.long)
        self._robot = torch.as_tensor(cpu._robot_body[cpu.model.geom_bodyid], device=dev)
        self._robot_body = torch.as_tensor(cpu._robot_body, device=dev)
        self._geom_body = torch.as_tensor(cpu.model.geom_bodyid, device=dev, dtype=torch.long)
        self._free = {name: (body.qpos, body.qvel) for name, body in cpu._bodies.items()}
        self.action_mapping = cpu.action_mapping.to(dev, torch.float32)
        wp.init()
        with self._scope():
            self._model = mjw.put_model(cpu.model)
            self.data = mjw.make_data(cpu.model, nworld=num_envs, njmax=scene.max_constraint_rows)
            self._qpos = wp.to_torch(self.data.qpos)
            self._qvel = wp.to_torch(self.data.qvel)
            self._ctrl = wp.to_torch(self.data.ctrl)
            self._servos = Servos(cpu, num_envs, dev) if cpu._profile.active else None
            self._fields = WorldFields(cpu.model, self._model, list(scene.bodies), num_envs, dev)
            self._contact_ids = wp.array(np.arange(self.data.naconmax), dtype=int)
            self._contact_forces = wp.zeros(self.data.naconmax, dtype=wp.spatial_vector)
            self._frames = {}
            for name, (kind, index) in cpu._frames.items():
                pos = self.data.site_xpos if kind == "site" else self.data.xpos
                rot = self.data.site_xmat if kind == "site" else self.data.xmat
                self._frames[name] = wp.to_torch(pos)[:, index], wp.to_torch(rot)[:, index]
        self._reset_mask = torch.zeros(num_envs, dtype=torch.bool, device=dev)
        self._reset_mask_wp = wp.from_torch(self._reset_mask)
        self._trace: SubstepTrace | None = None
        self._dirty = True
        self._body_states: dict[str, Tensor] = {}  # each free body's state, as read since the state last changed
        # CUDA graphs of whole operations (a control step, a forward pass, a reset), each captured after one eager run.
        self._graphs: dict[str, wp.Graph] = {}
        self._warmed: set[str] = set()
        if self._servos is not None:
            self._servos.reset(torch.arange(num_envs, device=dev), self.joint_pos())

    def _scope(self):
        # All writes and reads share the caller's Torch stream, including on non-default GPUs.
        if self.device.type == "cuda":
            return wp.ScopedStream(wp.stream_from_torch(self.device), sync_enter=False)
        return wp.ScopedDevice("cpu")

    def target_of(self, action: Tensor) -> Tensor:
        return self.action_mapping.target_of(action.to(self.device, torch.float32))

    def action_of(self, q: Tensor) -> Tensor:
        return self.action_mapping.action_of(q.to(self.device, torch.float32))

    def set_action(self, action: Tensor) -> None:
        goal = self.target_of(action.detach())
        if self._servos is None:
            self._ctrl[:, self._act] = goal
        else:
            self._servos.command(goal)

    def set_action_delay(self, env_ids: Tensor, delay: Tensor) -> None:
        if self._servos is None:
            with self._scope():
                self._servos = Servos(self._cpu, self.num_envs, self.device)
            self._servos.reset(torch.arange(self.num_envs, device=self.device), self.joint_pos())
            self._forget_graphs()
        self._servos.set_delay(env_ids, delay)

    def set_servo_response_scale(self, env_ids: Tensor, frequency: Tensor, damping: Tensor) -> None:
        if self._servos is None or not self._cpu._profile.responding.any():
            raise ValueError("no actuator in this scene has a response stage to scale")
        self._servos.set_response(env_ids, frequency, damping)

    def trace_substeps(self, labels: Tensor, geom: str, body: str) -> SubstepTrace:
        """Opt into per-physics-step contact flags, geometry position and linear velocity."""
        with self._scope():
            self._trace = SubstepTrace(self, labels, geom, body)
        self._forget_graphs()
        return self._trace

    def _advance(self) -> None:
        for i in range(self.scene.decimation):
            if self._servos is not None:
                self._servos.apply(i, self.data.ctrl)
            mjw.step(self._model, self.data)
            if self._trace is not None:
                self._trace.record(self.data, i)
        mjw.kinematics(self._model, self.data)

    def _launch(self, name: str, operation) -> None:
        """Run `operation`: eagerly on the CPU and the first time, then as a captured CUDA graph."""
        with self._scope():
            if self.device.type == "cpu" or name not in self._warmed:
                operation()
                self._warmed.add(name)
                return
            if name not in self._graphs:
                # CUDA cannot capture on the default stream. Capture records launches only.
                with wp.ScopedStream(wp.Stream()), wp.ScopedCapture() as capture:
                    operation()
                self._graphs[name] = capture.graph
            wp.capture_launch(self._graphs[name])

    def _forget_graphs(self) -> None:
        self._graphs.clear()
        self._warmed.clear()

    def step(self) -> None:
        self._apply_model_changes()
        self._launch("step", self._advance)
        self._dirty = False
        self._body_states.clear()

    def _state_changed(self) -> None:
        self._dirty = True
        self._body_states.clear()

    def _sync(self) -> None:
        if self._dirty:
            self._apply_model_changes()
            self._launch("forward", lambda: mjw.forward(self._model, self.data))
            self._dirty = False

    def joint_pos(self) -> Tensor:
        return self._qpos[:, self._q]

    def joint_vel(self) -> Tensor:
        return self._qvel[:, self._v]

    def joint_limits(self) -> Tensor:
        return self._limits

    def frame_pos(self, name: str) -> Tensor:
        self._sync()
        return self._frames[name][0].clone()

    def frame_rot(self, name: str) -> Tensor:
        self._sync()
        return self._frames[name][1].clone()

    def robot_contacts(self) -> Tensor:
        result = torch.zeros(self.num_envs, 2, device=self.device)
        if self.scene.robot is not None:
            self._sync()
            c = self.data.contact
            with self._scope():
                wp.launch(
                    _count_contacts,
                    dim=self.data.naconmax,
                    inputs=[self.data.nacon, c.worldid, c.geom, c.dist, wp.from_torch(self._robot)],
                    outputs=[wp.from_torch(result)],
                )
        return result

    def robot_contact_force(self, allowed_bodies: tuple[str, ...] = ()) -> Tensor:
        result = torch.zeros(self.num_envs, device=self.device)
        if self.scene.robot is None:
            return result
        self._sync()
        allowed = torch.zeros_like(self._robot_body)
        for name in allowed_bodies:
            allowed[self._cpu._id(mujoco.mjtObj.mjOBJ_BODY, name)] = True
        c = self.data.contact
        with self._scope():
            self._contact_forces.zero_()
            mjw.contact_force(self._model, self.data, self._contact_ids, False, self._contact_forces)
        normal = wp.to_torch(self._contact_forces)[:, 0]
        geoms = wp.to_torch(c.geom).long()
        bodies = self._geom_body[geoms.clamp(min=0)]
        robot = self._robot_body[bodies] & (geoms >= 0)
        counted = (
            (torch.arange(len(normal), device=self.device) < wp.to_torch(self.data.nacon))
            & (robot[:, 0] | robot[:, 1])
            & ~allowed[bodies].any(-1)
            & (wp.to_torch(c.dist) < 0)
        )
        worlds = wp.to_torch(c.worldid).long().clamp(0, self.num_envs - 1)
        # Select rather than multiply: a contact left out may hold a stale or NaN force.
        return result.index_add_(0, worlds, torch.where(counted, normal, 0.0))

    def body_state(self, name: str) -> Tensor:
        if name not in self._body_states:
            q, v = self._free[name]
            quaternion = self._qpos[:, q + 3 : q + 7]
            # A free joint's angular velocity is in the body's frame.
            angular = (quaternion_matrix(quaternion) @ self._qvel[:, v + 3 : v + 6, None])[..., 0]
            state = torch.cat([self._qpos[:, q : q + 3], quaternion, self._qvel[:, v : v + 3], angular], dim=-1)
            self._body_states[name] = state
        return self._body_states[name].clone()

    def set_body_state(self, name: str, env_ids: Tensor, state: Tensor) -> None:
        q, v = self._free[name]
        ids = env_ids.to(self.device)
        state = state.to(self._qpos)
        quaternion = state[:, 3:7] / state[:, 3:7].norm(dim=-1, keepdim=True)
        angular = (quaternion_matrix(quaternion).transpose(-1, -2) @ state[:, 10:13, None])[..., 0]
        self._qpos[ids, q : q + 3] = state[:, :3]
        self._qpos[ids, q + 3 : q + 7] = quaternion
        self._qvel[ids, v : v + 3] = state[:, 7:10]
        self._qvel[ids, v + 3 : v + 6] = angular
        self._state_changed()

    def set_body_size_and_mass(
        self, name: str, env_ids: Tensor, size: Tensor, mass: Tensor, hollowness: Tensor | None = None
    ) -> None:
        body, envs = self._fields.bodies[name], env_ids.tolist()
        size, mass = size.detach().cpu().double().numpy(), mass.detach().cpu().double().numpy()
        hollow = np.zeros(len(mass)) if hollowness is None else hollowness.detach().cpu().double().numpy()
        for k, env in enumerate(envs):
            body.set_size_and_mass(env, size[k], float(mass[k]), float(hollow[k]))
        self._fields.queue_body(name, envs)
        self._state_changed()

    def set_contact_properties(
        self,
        name: str,
        env_ids: Tensor,
        friction: Tensor | None = None,
        timeconst: Tensor | None = None,
        dampratio: Tensor | None = None,
    ) -> None:
        envs = env_ids.tolist()
        friction = None if friction is None else friction.detach().cpu().double().numpy()
        timeconst = None if timeconst is None else timeconst.detach().cpu().double().numpy()
        dampratio = None if dampratio is None else dampratio.detach().cpu().double().numpy()
        self._fields.contacts.set(name, envs, friction, timeconst, dampratio)
        self._fields.queue_contacts(envs, friction is not None, timeconst is not None or dampratio is not None)
        self._state_changed()

    def _apply_model_changes(self) -> None:
        """Write queued per-world model values before the physics uses them."""
        with self._scope():
            self._fields.flush()
        if self._fields.relaid:
            # A field now has a row per world, in a new array: recapture the graphs.
            self._fields.relaid = False
            self._forget_graphs()

    def reset(self, env_ids: Tensor) -> None:
        env_ids = env_ids.to(self.device)
        self._reset_mask.zero_()
        self._reset_mask[env_ids] = True
        self._launch("reset", lambda: mjw.reset_data(self._model, self.data, self._reset_mask_wp))
        if self._servos is not None:
            self._servos.reset(env_ids, self._qpos[env_ids[:, None], self._q])
        self._state_changed()

    def set_joint_state(self, env_ids: Tensor, pos: Tensor, vel: Tensor) -> None:
        ids = env_ids.to(self.device)
        self._qpos[ids[:, None], self._q] = pos.detach().to(self._qpos)
        self._qvel[ids[:, None], self._v] = vel.detach().to(self._qvel)
        if self._servos is not None:
            self._servos.reset(ids, pos.to(self._qpos))
        self._state_changed()

    def set_marker_pos(self, name: str, env_ids: Tensor, pos: Tensor) -> None:
        wp.to_torch(self.data.mocap_pos)[env_ids, int(self._cpu._markers[name])] = pos.to(self._qpos)
        self._state_changed()

    def render(self, camera: str, env_ids: Tensor | None = None, width: int = 256, height: int = 256) -> Tensor:
        ids = slice(None) if env_ids is None else env_ids
        worlds = range(self.num_envs) if env_ids is None else env_ids.tolist()
        q, v = self._qpos[ids].cpu().numpy(), self._qvel[ids].cpu().numpy()
        d = self._cpu.datas[0]
        if self.model.nmocap:
            mocap = wp.to_torch(self.data.mocap_pos)[ids].cpu().numpy()
        frames = []
        for i, world in enumerate(worlds):
            d.qpos[:], d.qvel[:] = q[i], v[i]
            if self.model.nmocap:
                d.mocap_pos[:] = mocap[i]
            for name, body in self._fields.bodies.items():  # each world's own object size
                size, mass = torch.as_tensor(body.size[world])[None], torch.tensor([body.mass[world]])
                self._cpu.set_body_size_and_mass(name, torch.tensor([0]), size, mass)
            self._cpu._dirty.add(0)
            frames.append(self._cpu.render(camera, None, width, height)[0])
        return torch.stack(frames).to(self.device)

    def close(self) -> None:
        self._forget_graphs()
        self._cpu.close()
