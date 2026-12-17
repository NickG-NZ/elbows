"""MuJoCo Warp. One batched simulation, with Torch views of Warp's device buffers.

Install with `uv sync --extra mjwarp`. CUDA replays a graph of a whole control step.
CPU runs the same kernels eagerly for contract tests. Only rendering uses CPU MuJoCo.
"""

from __future__ import annotations

import mujoco_warp as mjw
import torch
import warp as wp
from torch import Tensor

from ..core.sim import Sim
from ..core.spec import SceneSpec
from .mjwarp_servos import Servos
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
        self.action_mapping = cpu.action_mapping.to(dev, torch.float32)
        wp.init()
        with self._scope():
            self._model = mjw.put_model(cpu.model)
            # Deep SO-101 self-contacts at randomized starts exceed Warp's default 64 constraint rows.
            self.data = mjw.make_data(cpu.model, nworld=num_envs, njmax=1024 if scene.robot else None)
            self._qpos = wp.to_torch(self.data.qpos)
            self._qvel = wp.to_torch(self.data.qvel)
            self._ctrl = wp.to_torch(self.data.ctrl)
            self._servos = Servos(cpu, num_envs, dev) if cpu._profile.active else None
            self._frames = {}
            for name, (kind, index) in cpu._frames.items():
                pos = self.data.site_xpos if kind == "site" else self.data.xpos
                rot = self.data.site_xmat if kind == "site" else self.data.xmat
                self._frames[name] = wp.to_torch(pos)[:, index], wp.to_torch(rot)[:, index]
        self._reset_mask = torch.zeros(num_envs, dtype=torch.bool, device=dev)
        self._dirty = True
        self._graph = None
        self._warmed = False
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
            self._graph = None
            self._warmed = False
        self._servos.set_delay(env_ids, delay)

    def set_servo_response_scale(self, env_ids: Tensor, frequency: Tensor, damping: Tensor) -> None:
        if self._servos is None or not self._cpu._profile.responding.any():
            raise ValueError("no actuator in this scene has a response stage to scale")
        self._servos.set_response(env_ids, frequency, damping)

    def _advance(self) -> None:
        for i in range(self.scene.decimation):
            if self._servos is not None:
                self._servos.apply(i, self.data.ctrl)
            mjw.step(self._model, self.data)
        mjw.kinematics(self._model, self.data)

    def step(self) -> None:
        with self._scope():
            if self.device.type == "cpu" or not self._warmed:
                self._advance()
                self._warmed = True
            else:
                if self._graph is None:
                    # CUDA cannot capture on the default stream. Capture records launches only.
                    with wp.ScopedStream(wp.Stream()), wp.ScopedCapture() as capture:
                        self._advance()
                    self._graph = capture.graph
                wp.capture_launch(self._graph)
        self._dirty = False

    def _sync(self) -> None:
        if self._dirty:
            with self._scope():
                mjw.forward(self._model, self.data)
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

    def reset(self, env_ids: Tensor) -> None:
        env_ids = env_ids.to(self.device)
        self._reset_mask.zero_()
        self._reset_mask[env_ids] = True
        with self._scope():
            mjw.reset_data(self._model, self.data, wp.from_torch(self._reset_mask))
        if self._servos is not None:
            self._servos.reset(env_ids, self._qpos[env_ids[:, None], self._q])
        self._dirty = True

    def set_joint_state(self, env_ids: Tensor, pos: Tensor, vel: Tensor) -> None:
        ids = env_ids.to(self.device)
        self._qpos[ids[:, None], self._q] = pos.detach().to(self._qpos)
        self._qvel[ids[:, None], self._v] = vel.detach().to(self._qvel)
        if self._servos is not None:
            self._servos.reset(ids, pos.to(self._qpos))
        self._dirty = True

    def set_marker_pos(self, name: str, env_ids: Tensor, pos: Tensor) -> None:
        wp.to_torch(self.data.mocap_pos)[env_ids, int(self._cpu._markers[name])] = pos.to(self._qpos)
        self._dirty = True

    def render(self, camera: str, env_ids: Tensor | None = None, width: int = 256, height: int = 256) -> Tensor:
        ids = slice(None) if env_ids is None else env_ids
        q, v = self._qpos[ids].cpu().numpy(), self._qvel[ids].cpu().numpy()
        d = self._cpu.datas[0]
        if self.model.nmocap:
            mocap = wp.to_torch(self.data.mocap_pos)[ids].cpu().numpy()
        frames = []
        for i in range(len(q)):
            d.qpos[:], d.qvel[:] = q[i], v[i]
            if self.model.nmocap:
                d.mocap_pos[:] = mocap[i]
            self._cpu._dirty.add(0)
            frames.append(self._cpu.render(camera, None, width, height)[0])
        return torch.stack(frames).to(self.device)

    def close(self) -> None:
        self._graph = None
        self._cpu.close()
