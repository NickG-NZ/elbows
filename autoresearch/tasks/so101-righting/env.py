"""Frozen task, scene, reward defaults, and Warp kernel cache shared by train.py and eval.py.

Import this before anything that imports warp.
"""

from __future__ import annotations

import atexit
import os
import shutil

KERNEL_CACHE = os.path.join(
    os.environ.get("AR_CACHE_DIR", os.path.expanduser("~/.cache/autoresearch")), "warp-kernels-righting"
)
LOCAL_KERNEL_CACHE = "/tmp/warp-kernel-cache-righting"


def _save_kernels() -> None:
    if os.path.isdir(LOCAL_KERNEL_CACHE):
        shutil.copytree(LOCAL_KERNEL_CACHE, KERNEL_CACHE, dirs_exist_ok=True)


if os.path.isdir(KERNEL_CACHE):
    shutil.copytree(KERNEL_CACHE, LOCAL_KERNEL_CACHE, dirs_exist_ok=True)
os.environ.setdefault("WARP_CACHE_PATH", LOCAL_KERNEL_CACHE)
atexit.register(_save_kernels)

import dataclasses
import math
from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import numpy as np
import torch
from elbows_sim.core.sim import Sim
from elbows_sim.core.spec import TensorSpec
from elbows_sim.tasks.pose import GRIPPER_FRAME
from elbows_sim.tasks.so101_catch_roll import (
    GRIPPER_BODIES,
    LOW_TABLE_FRICTION,
    TABLE,
    TABLE_X,
    TABLE_Y,
    RandomisationConfig,
    RewardConfig,
    So101CatchRoll,
    SpawnConfig,
    _config,
    body_z_axis,
    horizontal_axis_quaternion,
    uniform_sampler,
)
from elbows_sim.tasks.so101_reactive import TOUCH_FORCE, body_x_axis, body_y_axis, quaternion_multiply
from torch import Tensor

from elbows_sim import TaskEnv, make_sim

HERE = Path(__file__).resolve().parent
RIGHTING_SCENE_XML = HERE / "righting_tabletop.xml"

ACTION_DIM = 6
CONTROL_HZ = 50
RIGHT_SHAPES = ("cylinder", "box", "cup", "mug", "bottle")
CYLINDER, BOX, CUP, MUG, BOTTLE = range(len(RIGHT_SHAPES))
RIGHT_BODIES = ("object", "object_box", "object_cup", "object_mug", "object_bottle")
RESIZABLE_BODIES = ("object", "object_box")

UPRIGHT_DEG = 10.0
UPRIGHT_COS = math.cos(math.radians(UPRIGHT_DEG))
NEAR_UPRIGHT_COS = math.cos(math.radians(25.0))
REST_ANGULAR_SPEED = 0.20  # rad/s
BASE_HEIGHT_TOL = 0.016  # m
MAX_CONSTRAINT_ROWS = 256
POLICY_DIM = 54
PRIVILEGED_SIZE = 24

COMPOUND_SPECS: dict[int, tuple[tuple[float, float, float], tuple[float, float, float], float]] = {
    CUP: ((0.023, 0.023, 0.055), (0.023, 0.0046, 0.0), 0.090),
    MUG: ((0.022, 0.022, 0.050), (0.022, 0.0046, 0.0475), 0.112),
    BOTTLE: ((0.0235, 0.0235, 0.075), (0.0135, 0.0, 0.0), 0.095),
}

DEFAULT_RANDOMISATION = RandomisationConfig(
    action_delay=(0.005, 0.03),
    object_delay=(0.02, 0.08),
    servo_response_scale=0.2,
    joint_offset=0.025,
    object_friction=(0.35, 1.3),
    object_rolling_friction=(1e-4, 4e-4),
    robot_friction=(0.40, 1.0),
    gripper_timeconst=(0.02, 0.05),
    contact_dampratio=(0.35, 1.0),
    size_noise=0.08,
    observe_mass=False,
)

DEFAULT_REWARD = RewardConfig(
    rest_speed=0.03,
    smooth_rest_speed=0.05,
    fall_penalty=5.0,
    speed_penalty=0.0,
    proximity_reward=0.0,
    velocity_penalty=0.001,
    action_rate_penalty=0.01,
    approach_reward=0.0,
    contact_penalty=0.3,
    settle_penalty=0.0,
    still_arm_speed=0.2,
)


@dataclass(frozen=True, kw_only=True)
class RightingConfig:
    shape_weights: dict[str, float] = field(default_factory=lambda: {s: 0.2 for s in RIGHT_SHAPES})
    spawn_distance: tuple[float, float] = (0.16, 0.27)
    spawn_bearing_deg: float = 42.0
    cyl_radius: tuple[float, float] = (0.0115, 0.0155)
    cyl_half_height: tuple[float, float] = (0.055, 0.100)
    cyl_hollowness: tuple[float, float] = (0.0, 1.0)
    box_half_width: tuple[float, float] = (0.0120, 0.0165)
    box_half_height: tuple[float, float] = (0.055, 0.100)
    min_aspect: float = 3.2
    mass_range: tuple[float, float] = (0.045, 0.160)
    start_noise: float = 0.08
    reach_weight: float = 0.06
    orient_weight: float = 0.25
    placed_weight: float = 0.55
    free_upright_weight: float = 2.0
    clearance_weight: float = 0.30


class RightingTask(So101CatchRoll):
    instruction = "stand the lying object upright on its base with its target end up, then release"
    object_bodies = RIGHT_BODIES

    def __init__(
        self,
        *args,
        max_episode_steps: int = 300,
        righting: RightingConfig | dict | None = None,
        reward: RewardConfig | dict | None = DEFAULT_REWARD,
        randomisation: RandomisationConfig | dict | None = DEFAULT_RANDOMISATION,
        **overrides,
    ):
        self.righting = _config(RightingConfig, righting, overrides)
        unknown = set(self.righting.shape_weights) - set(RIGHT_SHAPES)
        if unknown:
            raise ValueError(f"unknown shapes {sorted(unknown)}; known: {RIGHT_SHAPES}")
        spawn = SpawnConfig(start_noise=self.righting.start_noise)
        super().__init__(
            *args,
            max_episode_steps=max_episode_steps,
            spawn=spawn,
            reward=reward,
            randomisation=randomisation,
            **overrides,
        )
        self.scene = dataclasses.replace(
            self.scene,
            name=self.scene.name.replace("so101_roll", "so101_righting"),
            assets={"mjcf": RIGHTING_SCENE_XML},
            bodies=RESIZABLE_BODIES,
            max_constraint_rows=MAX_CONSTRAINT_ROWS,
        )
        self._joint_addrs: dict[str, tuple[int, int]] | None = None

    def bind(self, num_envs: int, device: torch.device) -> None:
        super().bind(num_envs, device)
        self.shape = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.half_extents = torch.full((num_envs, 3), 0.02, device=device)
        self.grasp_dims = torch.zeros(num_envs, 3, device=device)
        self.mass = torch.full((num_envs,), 0.09, device=device)
        self.observed_half_extents = torch.zeros(num_envs, 3, device=device)
        self.observed_grasp_dims = torch.zeros(num_envs, 3, device=device)
        self.observed_mass = torch.zeros(num_envs, device=device)
        self.touched = torch.zeros(num_envs, dtype=torch.bool, device=device)
        self.all_envs = torch.arange(num_envs, device=device)
        self._joint_addrs = None

    def observation_spec(self) -> dict[str, TensorSpec]:
        return {"policy": TensorSpec((POLICY_DIM,)), "critic": TensorSpec((POLICY_DIM + PRIVILEGED_SIZE,))}

    def _ensure_addrs(self, sim: Sim) -> dict[str, tuple[int, int]]:
        if self._joint_addrs is None:
            m = sim.model
            addrs: dict[str, tuple[int, int]] = {}
            for name in RIGHT_BODIES:
                bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, name)
                jid = int(m.body_jntadr[bid])
                addrs[name] = (int(m.jnt_qposadr[jid]), int(m.jnt_dofadr[jid]))
            self._joint_addrs = addrs
        return self._joint_addrs

    def _read_body_state(self, sim: Sim, name: str) -> Tensor:
        q, v = self._ensure_addrs(sim)[name]
        if hasattr(sim, "_qpos"):
            qpos = sim._qpos[:, q : q + 7]
            qvel = sim._qvel[:, v : v + 6]
            angular = (_quaternion_matrix(qpos[:, 3:7]) @ qvel[:, 3:6, None])[..., 0]
            return torch.cat([qpos, qvel[:, :3], angular], dim=-1)
        sim._sync()
        rows = []
        rotation = np.empty(9)
        for d in sim.datas:
            pos = d.qpos[q : q + 3]
            quat = d.qpos[q + 3 : q + 7]
            lin = d.qvel[v : v + 3]
            mujoco.mju_quat2Mat(rotation, quat)
            ang = rotation.reshape(3, 3) @ d.qvel[v + 3 : v + 6]
            rows.append(np.concatenate([pos, quat, lin, ang]))
        return torch.as_tensor(np.stack(rows), dtype=torch.float32, device=self.device)

    def _write_body_state(self, sim: Sim, name: str, env_ids: Tensor, state: Tensor) -> None:
        q, v = self._ensure_addrs(sim)[name]
        if hasattr(sim, "_qpos"):
            ids = env_ids.to(sim.device)
            st = state.to(sim._qpos)
            quat = st[:, 3:7] / st[:, 3:7].norm(dim=-1, keepdim=True)
            ang_body = (_quaternion_matrix(quat).transpose(-1, -2) @ st[:, 10:13, None])[..., 0]
            sim._qpos[ids, q : q + 3] = st[:, :3]
            sim._qpos[ids, q + 3 : q + 7] = quat
            sim._qvel[ids, v : v + 3] = st[:, 7:10]
            sim._qvel[ids, v + 3 : v + 6] = ang_body
            sim._state_changed()
            return
        arr = state.detach().to("cpu", torch.float64).numpy()
        rotation = np.empty(9)
        for k, i in enumerate(env_ids.tolist()):
            d = sim.datas[i]
            quat = arr[k, 3:7] / np.linalg.norm(arr[k, 3:7])
            mujoco.mju_quat2Mat(rotation, quat)
            d.qpos[q : q + 3] = arr[k, :3]
            d.qpos[q + 3 : q + 7] = quat
            d.qvel[v : v + 3] = arr[k, 7:10]
            d.qvel[v + 3 : v + 6] = rotation.reshape(3, 3).T @ arr[k, 10:13]
            sim._dirty.add(i)
        sim._body_states.clear()

    def object_state(self, sim: Sim) -> Tensor:
        states = torch.stack([self._read_body_state(sim, body) for body in RIGHT_BODIES])
        return states[self.shape, self.all_envs]

    def advance(self, sim: Sim) -> None:
        if len(self.object_history) > 1:
            self.object_history = torch.cat([self.object_state(sim)[None], self.object_history[:-1]])

    def reset(self, sim: Sim, env_ids: Tensor, rng: torch.Generator) -> None:
        cfg = self.righting
        n = len(env_ids)
        sim.reset(env_ids)
        weights = torch.tensor([cfg.shape_weights.get(s, 0.0) for s in RIGHT_SHAPES], dtype=torch.float64)
        shape = torch.multinomial(weights, n, replacement=True, generator=rng)
        uniform = uniform_sampler(rng, n)

        bearing_lim = math.radians(cfg.spawn_bearing_deg)
        dist = uniform(cfg.spawn_distance)
        bearing = uniform((-bearing_lim, bearing_lim))
        xy = torch.stack([dist * bearing.cos(), dist * bearing.sin()], dim=-1)
        xy[:, 0] = xy[:, 0].clamp(TABLE_X[0] + 0.09, TABLE_X[1] - 0.09)
        xy[:, 1] = xy[:, 1].clamp(TABLE_Y[0] + 0.09, TABLE_Y[1] - 0.09)
        heading = uniform((-math.pi, math.pi))

        half_extents = torch.zeros(n, 3)
        grasp_dims = torch.zeros(n, 3)
        mass = torch.zeros(n)
        state = torch.zeros(n, 13)

        for kind in range(len(RIGHT_SHAPES)):
            group = (shape == kind).nonzero().squeeze(-1)
            if len(group) == 0:
                continue
            m = len(group)
            u = uniform_sampler(rng, m)
            ids = env_ids[group.to(env_ids.device)]
            xy_g, head_g = xy[group], heading[group]

            if kind == CYLINDER:
                r = u(cfg.cyl_radius)
                hz = torch.maximum(u(cfg.cyl_half_height), cfg.min_aspect * r)
                mass_g = _log_uniform(u, cfg.mass_range)
                hollow_g = u(cfg.cyl_hollowness)
                size_g = torch.stack([r, hz, torch.zeros(m)], dim=-1)
                sim.set_body_size_and_mass(
                    "object", ids, size_g.to(sim.device), mass_g.to(sim.device), hollow_g.to(sim.device)
                )
                half_extents[group] = torch.stack([r, r, hz], dim=-1)
                grasp_dims[group] = torch.stack([r, torch.zeros(m), torch.zeros(m)], dim=-1)
                mass[group] = mass_g
                state[group] = _lying_state(xy_g, head_g, u((-math.pi, math.pi)), r)

            elif kind == BOX:
                wx = u(cfg.box_half_width)
                wy = u(cfg.box_half_width)
                hz = torch.maximum(u(cfg.box_half_height), cfg.min_aspect * torch.maximum(wx, wy))
                mass_g = _log_uniform(u, cfg.mass_range)
                size_g = torch.stack([wx, wy, hz], dim=-1)
                sim.set_body_size_and_mass("object_box", ids, size_g.to(sim.device), mass_g.to(sim.device))
                half_extents[group] = size_g
                face = (u((0.0, 1.0)) * 4).long().clamp(max=3)
                roll = face.float() * (math.pi / 2)
                resting_half = torch.where((face % 2) == 0, wx, wy)
                upper_half = torch.where((face % 2) == 0, wy, wx)
                grasp_dims[group] = torch.stack([upper_half, torch.zeros(m), torch.zeros(m)], dim=-1)
                mass[group] = mass_g
                state[group] = _lying_state(xy_g, head_g, roll, resting_half)

            else:
                he, gd, mass_val = COMPOUND_SPECS[kind]
                half_extents[group] = torch.tensor(he).expand(m, 3)
                grasp_dims[group] = torch.tensor(gd).expand(m, 3)
                mass[group] = mass_val
                if kind == MUG:
                    max_roll = math.radians(115.0)
                    roll = u((-max_roll, max_roll))
                    handle_drop = (-0.0475 * roll.cos()).clamp(min=0.0)
                    z_rest = torch.maximum(torch.full((m,), he[0]), handle_drop) + 0.001
                else:
                    roll = u((-math.pi, math.pi))
                    z_rest = torch.full((m,), he[0] + 0.0005)
                state[group] = _lying_state(xy_g, head_g, roll, z_rest)

            self._write_body_state(sim, RIGHT_BODIES[kind], ids, state[group])

        self.object_shape[env_ids] = torch.stack([half_extents[:, 0], half_extents[:, 2], mass], dim=-1).to(self.device)
        self._start_arm(sim, env_ids, rng)
        self._randomise(sim, env_ids, rng)

        obs_he = half_extents.clone()
        obs_gd = grasp_dims.clone()
        if self.randomisation.size_noise:
            noise = self.randomisation.size_noise
            scale = uniform_sampler(rng, n)((1 - noise, 1 + noise), n, 3)
            obs_he *= scale
            obs_gd *= scale[:, :1]
        self.shape[env_ids] = shape.to(self.device)
        self.half_extents[env_ids] = half_extents.to(self.device)
        self.grasp_dims[env_ids] = grasp_dims.to(self.device)
        self.mass[env_ids] = mass.to(self.device)
        self.observed_half_extents[env_ids] = obs_he.to(self.device)
        self.observed_grasp_dims[env_ids] = obs_gd.to(self.device)
        self.observed_mass[env_ids] = (mass if self.randomisation.observe_mass else torch.zeros(n)).to(self.device)
        self.touched[env_ids] = False
        self.object_history[:, env_ids] = self.object_state(sim)[env_ids]

    def observe(self, sim: Sim) -> dict[str, Tensor]:
        positions = (sim.joint_pos() + self.observed_joint_offset - self.joint_middle) / self.joint_half_range
        gripper = sim.frame_pos(GRIPPER_FRAME)
        if len(self.object_history) > 1:
            state = self.object_history[self.object_delay, self.all_envs]
        else:
            state = self.object_state(sim)
        pos, quat = state[:, :3], state[:, 3:7]
        shape_oh = torch.nn.functional.one_hot(self.shape, len(RIGHT_SHAPES)).float()
        parts = [
            positions,
            0.1 * sim.joint_vel(),
            self.previous_action,
            gripper,
            pos,
            state[:, 7:10],
            0.1 * state[:, 10:13],
            body_z_axis(quat),
            body_x_axis(quat),
            shape_oh,
            10.0 * self.observed_half_extents,
            10.0 * self.observed_grasp_dims,
            self.observed_mass[:, None],
            pos - gripper,
            torch.zeros(self.num_envs, 3, device=self.device),
        ]
        policy = torch.cat(parts, dim=-1)
        true_state = self.object_state(sim)
        privileged = [
            true_state[:, :3],
            true_state[:, 7:10],
            0.1 * true_state[:, 10:13],
            body_z_axis(true_state[:, 3:7]),
            body_x_axis(true_state[:, 3:7]),
            10.0 * self.half_extents,
            self.mass[:, None],
            shape_oh,
        ]
        return {"policy": policy, "critic": torch.cat([policy, *privileged], dim=-1)}

    def mirror_observation(self, observation, mirror_action):
        raise NotImplementedError("RightingTask does not use mirror augmentation")

    def _outcome(self, sim: Sim) -> dict[str, Tensor]:
        state = self.object_state(sim)
        pos, quat = state[:, :3], state[:, 3:7]
        speed = state[:, 7:10].norm(dim=-1)
        ang_speed = state[:, 10:13].norm(dim=-1)
        on_table = (
            (pos[:, 2] > -0.02)
            & (pos[:, 0] > TABLE_X[0] - 0.02)
            & (pos[:, 0] < TABLE_X[1] + 0.02)
            & (pos[:, 1] > TABLE_Y[0] - 0.02)
            & (pos[:, 1] < TABLE_Y[1] + 0.02)
        )
        z_axis = body_z_axis(quat)
        tilt_cos = z_axis[:, 2]
        hz = self.half_extents[:, 2]
        upright = tilt_cos > UPRIGHT_COS
        base_on_table = (pos[:, 2] - hz).abs() < BASE_HEIGHT_TOL
        at_rest = (speed < self.reward_config.rest_speed) & (ang_speed < REST_ANGULAR_SPEED)
        total_force = sim.robot_contact_force()
        other_force = sim.robot_contact_force(allowed_bodies=RIGHT_BODIES)
        touching_object = (total_force - other_force) > TOUCH_FORCE
        any_contact = total_force > TOUCH_FORCE
        return {
            "state": state,
            "pos": pos,
            "z_axis": z_axis,
            "tilt_cos": tilt_cos,
            "speed": speed,
            "ang_speed": ang_speed,
            "on_table": on_table,
            "upright": upright,
            "base_on_table": base_on_table,
            "at_rest": at_rest,
            "touching_object": touching_object,
            "any_contact": any_contact,
            "other_force": other_force,
        }

    def reward(self, sim: Sim, action: Tensor) -> Tensor:
        rc = self.reward_config
        cfg = self.righting
        out = self._outcome(sim)
        pos, z_axis, tilt_cos, speed = out["pos"], out["z_axis"], out["tilt_cos"], out["speed"]
        on_table = out["on_table"]
        self.touched |= out["touching_object"]

        hz = self.half_extents[:, 2]
        gripper = sim.frame_pos(GRIPPER_FRAME)
        grasp_point = pos + 0.25 * hz[:, None] * z_axis
        gap = (grasp_point - gripper).norm(dim=-1)

        standing_free = on_table & out["upright"] & out["base_on_table"] & ~out["any_contact"]
        reach = cfg.reach_weight * torch.exp(-gap / 0.10) * (~standing_free).float()
        up_progress = tilt_cos.clamp(min=0.0)
        lifted = (pos[:, 2] / hz).clamp(0.0, 1.0)
        orient = cfg.orient_weight * (up_progress**2) * (0.25 + 0.75 * lifted) * on_table.float()

        near_up = ((tilt_cos - NEAR_UPRIGHT_COS) / (1.0 - NEAR_UPRIGHT_COS)).clamp(0.0, 1.0)
        placed = cfg.placed_weight * near_up * (on_table & out["base_on_table"]).float()

        arm_speed = sim.joint_vel().norm(dim=-1)
        still_scale = rc.still_arm_speed or 0.2
        rest_scale = rc.smooth_rest_speed or rc.rest_speed
        settle = torch.exp(-((speed / rest_scale) ** 2)) * torch.exp(-((arm_speed / still_scale) ** 2))
        free_bonus = cfg.free_upright_weight * settle * standing_free.float()
        clearance = cfg.clearance_weight * ((pos - gripper).norm(dim=-1) / 0.06).clamp(0.0, 1.0) * standing_free.float()

        reward = (
            reach
            + orient
            + placed
            + free_bonus
            + clearance
            - rc.fall_penalty * (~on_table).float()
            - rc.contact_penalty * (out["other_force"] / 10.0).clamp(max=5.0)
            - rc.velocity_penalty * (sim.joint_vel() ** 2).sum(-1)
            - rc.action_rate_penalty * ((action - self.previous_action) ** 2).sum(-1)
        )
        self.previous_action = action.detach().clone()
        return reward

    def terminated(self, sim: Sim) -> Tensor:
        return ~self._outcome(sim)["on_table"]

    def metrics(self, sim: Sim) -> dict[str, Tensor]:
        out = self._outcome(sim)
        arm_speed = sim.joint_vel().norm(dim=-1)
        still_lim = self.reward_config.still_arm_speed or 0.2
        arm_still = arm_speed < still_lim
        standing_free = out["on_table"] & out["upright"] & out["base_on_table"] & ~out["any_contact"]
        success = standing_free & out["at_rest"] & arm_still
        propped_upright = (
            out["on_table"] & (out["tilt_cos"] > NEAR_UPRIGHT_COS) & out["base_on_table"] & out["any_contact"]
        )
        upside_down = out["on_table"] & (out["tilt_cos"] < -UPRIGHT_COS)
        tilt_deg = torch.rad2deg(torch.acos(out["tilt_cos"].clamp(-1.0, 1.0)))
        return {
            "success": success.float(),
            "standing_free": standing_free.float(),
            "propped_upright": propped_upright.float(),
            "upside_down": upside_down.float(),
            "fell_off": (~out["on_table"]).float(),
            "touched": self.touched.float(),
            "shape": self.shape.float(),
            "final_tilt_deg": tilt_deg,
            "final_speed": out["speed"],
            "final_arm_speed": arm_speed,
        }


def _quaternion_matrix(quaternion: Tensor) -> Tensor:
    w, x, y, z = quaternion.unbind(-1)
    rows = [
        1 - 2 * (y * y + z * z),
        2 * (x * y - w * z),
        2 * (x * z + w * y),
        2 * (x * y + w * z),
        1 - 2 * (x * x + z * z),
        2 * (y * z - w * x),
        2 * (x * z - w * y),
        2 * (y * z + w * x),
        1 - 2 * (x * x + y * y),
    ]
    return torch.stack(rows, -1).reshape(*quaternion.shape[:-1], 3, 3)


def _log_uniform(uniform, bounds: tuple[float, float]) -> Tensor:
    return uniform((math.log(bounds[0]), math.log(bounds[1]))).exp()


def _lying_state(xy: Tensor, heading: Tensor, roll: Tensor, z_centre: Tensor) -> Tensor:
    n = len(heading)
    axis = torch.stack([heading.cos(), heading.sin(), torch.zeros(n)], dim=-1)
    q_horiz = horizontal_axis_quaternion(axis)
    x_world = body_x_axis(q_horiz)
    y_world = body_y_axis(q_horiz)
    alpha = torch.atan2(y_world[:, 2], x_world[:, 2]) + roll
    half = alpha / 2
    q_roll = torch.stack([half.cos(), torch.zeros(n), torch.zeros(n), half.sin()], dim=-1)
    quat = quaternion_multiply(q_horiz, q_roll)
    pos = torch.cat([xy, z_centre[:, None]], dim=-1)
    return torch.cat([pos, quat, torch.zeros(n, 6)], dim=-1)


EVAL_WEIGHTS = {name: 1.0 for name in RIGHT_SHAPES}
TASK_KWARGS: dict = {
    "max_episode_steps": 300,
    "righting": RightingConfig(),
    "reward": DEFAULT_REWARD,
    "randomisation": DEFAULT_RANDOMISATION,
}


def device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def make_env(num_envs: int, seed: int, task_kwargs: dict | None = None, backend: str | None = None) -> TaskEnv:
    task = RightingTask(**(TASK_KWARGS if task_kwargs is None else task_kwargs))
    if backend is None:
        backend = "mjwarp" if torch.cuda.is_available() else "mujoco"
    dev = torch.device("cpu") if backend == "mujoco" else device()
    return TaskEnv(task, make_sim(backend, task.scene, num_envs, dev), seed=seed)


def eval_task_kwargs() -> dict:
    return {**TASK_KWARGS, "righting": dataclasses.replace(TASK_KWARGS["righting"], shape_weights=EVAL_WEIGHTS)}


class _ResetRecorder:
    """Transparent Sim proxy used only during `reset_and_record` to capture domain-randomisation draws."""

    def __init__(self, sim: Sim, num_envs: int, robot_link0: str):
        self._sim = sim
        self._n = num_envs
        self._robot_link0 = robot_link0
        self.hollowness = torch.zeros(num_envs)
        self.action_delay: Tensor | None = None
        self.servo_frequency_scale: Tensor | None = None
        self.servo_damping_scale: Tensor | None = None
        self.object_friction: Tensor | None = None
        self.robot_friction: Tensor | None = None
        self.gripper_timeconst: Tensor | None = None
        self.contact_dampratio: Tensor | None = None

    def __getattr__(self, name: str):
        return getattr(self._sim, name)

    def set_body_size_and_mass(
        self, name: str, env_ids: Tensor, size: Tensor, mass: Tensor, hollowness: Tensor | None = None
    ) -> None:
        self._sim.set_body_size_and_mass(name, env_ids, size, mass, hollowness)
        if name == "object" and hollowness is not None:
            self.hollowness[env_ids.detach().cpu()] = hollowness.detach().cpu()

    def set_action_delay(self, env_ids: Tensor, delay: Tensor) -> None:
        self._sim.set_action_delay(env_ids, delay)
        if self.action_delay is None:
            self.action_delay = torch.zeros(self._n)
        self.action_delay[env_ids.detach().cpu()] = delay.detach().cpu()

    def set_servo_response_scale(self, env_ids: Tensor, frequency: Tensor, damping: Tensor) -> None:
        self._sim.set_servo_response_scale(env_ids, frequency, damping)
        if self.servo_frequency_scale is None:
            self.servo_frequency_scale = torch.ones(self._n, frequency.shape[-1])
            self.servo_damping_scale = torch.ones(self._n, damping.shape[-1])
        ids = env_ids.detach().cpu()
        self.servo_frequency_scale[ids] = frequency.detach().cpu()
        self.servo_damping_scale[ids] = damping.detach().cpu()

    def set_contact_properties(
        self,
        name: str,
        env_ids: Tensor,
        friction: Tensor | None = None,
        timeconst: Tensor | None = None,
        dampratio: Tensor | None = None,
    ) -> None:
        self._sim.set_contact_properties(name, env_ids, friction=friction, timeconst=timeconst, dampratio=dampratio)
        ids = env_ids.detach().cpu()
        if friction is not None:
            if name == RIGHT_BODIES[0]:
                if self.object_friction is None:
                    self.object_friction = torch.zeros(self._n, 3)
                self.object_friction[ids] = friction.detach().cpu()
            elif name == self._robot_link0:
                if self.robot_friction is None:
                    self.robot_friction = torch.zeros(self._n)
                self.robot_friction[ids] = friction[:, 0].detach().cpu()
        if timeconst is not None and name == GRIPPER_BODIES[0]:
            if self.gripper_timeconst is None:
                self.gripper_timeconst = torch.zeros(self._n)
            self.gripper_timeconst[ids] = timeconst.detach().cpu()
        if dampratio is not None and name == TABLE:
            if self.contact_dampratio is None:
                self.contact_dampratio = torch.zeros(self._n)
            self.contact_dampratio[ids] = dampratio.detach().cpu()


def reset_and_record(env: TaskEnv, seed: int) -> tuple[dict[str, Tensor], dict[str, Tensor | None]]:
    """Reset `env` with `seed` (exact same RNG stream as `env.reset(seed=seed)`) and snapshot every per-episode
    config on CPU so successful eval episodes can be saved and replayed locally without allocating all worlds."""
    task = env.task
    if not isinstance(task, RightingTask):
        raise TypeError(f"expected RightingTask, got {type(task).__name__}")
    raw_sim = env.sim
    recorder = _ResetRecorder(raw_sim, env.num_envs, task.robot_links[0])
    env.sim = recorder  # type: ignore[assignment]
    try:
        obs = env.reset(seed=seed)
    finally:
        env.sim = raw_sim
    snapshot: dict[str, Tensor | None] = {
        "shape": task.shape.detach().cpu(),
        "half_extents": task.half_extents.detach().cpu(),
        "grasp_dims": task.grasp_dims.detach().cpu(),
        "mass": task.mass.detach().cpu(),
        "hollowness": recorder.hollowness,
        "object_state": task.object_state(raw_sim).detach().cpu(),
        "joint_pos": raw_sim.joint_pos().detach().cpu(),
        "observed_half_extents": task.observed_half_extents.detach().cpu(),
        "observed_grasp_dims": task.observed_grasp_dims.detach().cpu(),
        "observed_mass": task.observed_mass.detach().cpu(),
        "observed_joint_offset": task.observed_joint_offset.detach().cpu(),
        "object_delay": task.object_delay.detach().cpu(),
        "action_delay": recorder.action_delay,
        "servo_frequency_scale": recorder.servo_frequency_scale,
        "servo_damping_scale": recorder.servo_damping_scale,
        "object_friction": recorder.object_friction,
        "robot_friction": recorder.robot_friction,
        "gripper_timeconst": recorder.gripper_timeconst,
        "contact_dampratio": recorder.contact_dampratio,
    }
    return obs, snapshot


def extract_episode_config(
    snapshot: dict[str, Tensor | None], env_id: int, *, outcome: dict[str, float] | None = None
) -> dict:
    """Serialize one episode's initial state and randomisation parameters from a `reset_and_record` snapshot."""
    shape_idx = int(snapshot["shape"][env_id].item())  # type: ignore[index]
    cfg: dict = {
        "env_id": int(env_id),
        "shape": shape_idx,
        "shape_name": RIGHT_SHAPES[shape_idx],
        "half_extents": [float(v) for v in snapshot["half_extents"][env_id].tolist()],  # type: ignore[index]
        "grasp_dims": [float(v) for v in snapshot["grasp_dims"][env_id].tolist()],  # type: ignore[index]
        "mass": float(snapshot["mass"][env_id].item()),  # type: ignore[index]
        "hollowness": float(snapshot["hollowness"][env_id].item()),  # type: ignore[index]
        "object_state": [float(v) for v in snapshot["object_state"][env_id].tolist()],  # type: ignore[index]
        "joint_pos": [float(v) for v in snapshot["joint_pos"][env_id].tolist()],  # type: ignore[index]
        "observed_half_extents": [float(v) for v in snapshot["observed_half_extents"][env_id].tolist()],  # type: ignore[index]
        "observed_grasp_dims": [float(v) for v in snapshot["observed_grasp_dims"][env_id].tolist()],  # type: ignore[index]
        "observed_mass": float(snapshot["observed_mass"][env_id].item()),  # type: ignore[index]
        "observed_joint_offset": [float(v) for v in snapshot["observed_joint_offset"][env_id].tolist()],  # type: ignore[index]
        "object_delay": int(snapshot["object_delay"][env_id].item()),  # type: ignore[index]
    }
    for key in ("action_delay", "robot_friction", "gripper_timeconst", "contact_dampratio"):
        tensor = snapshot.get(key)
        if tensor is not None:
            cfg[key] = float(tensor[env_id].item())
    for key in ("servo_frequency_scale", "servo_damping_scale", "object_friction"):
        tensor = snapshot.get(key)
        if tensor is not None:
            cfg[key] = [float(v) for v in tensor[env_id].tolist()]
    if outcome is not None:
        cfg["outcome"] = outcome
    return cfg


def apply_episode_configs(env: TaskEnv, configs: list[dict]) -> dict[str, Tensor]:
    """Restore recorded episode configs into `env` for fast local replay/rendering."""
    task = env.task
    if not isinstance(task, RightingTask):
        raise TypeError(f"expected RightingTask, got {type(task).__name__}")
    n = len(configs)
    if n == 0 or n > env.num_envs:
        raise ValueError(f"expected 1..{env.num_envs} episode configs, got {n}")
    sim = env.sim
    env_ids = torch.arange(n, device=env.device)
    sim.reset(env_ids)

    shape = torch.tensor([int(c["shape"]) for c in configs], dtype=torch.long)
    half_extents = torch.tensor([c["half_extents"] for c in configs], dtype=torch.float32)
    grasp_dims = torch.tensor([c["grasp_dims"] for c in configs], dtype=torch.float32)
    mass = torch.tensor([float(c["mass"]) for c in configs], dtype=torch.float32)
    hollowness = torch.tensor([float(c.get("hollowness", 0.0)) for c in configs], dtype=torch.float32)
    obj_state = torch.tensor([c["object_state"] for c in configs], dtype=torch.float32)
    joint_pos = torch.tensor([c["joint_pos"] for c in configs], dtype=torch.float32)

    for kind in range(len(RIGHT_SHAPES)):
        group = (shape == kind).nonzero().squeeze(-1)
        if len(group) == 0:
            continue
        ids = env_ids[group.to(env.device)]
        if kind == CYLINDER:
            size_g = torch.stack([half_extents[group, 0], half_extents[group, 2], torch.zeros(len(group))], dim=-1)
            sim.set_body_size_and_mass(
                "object", ids, size_g.to(sim.device), mass[group].to(sim.device), hollowness[group].to(sim.device)
            )
        elif kind == BOX:
            sim.set_body_size_and_mass(
                "object_box", ids, half_extents[group].to(sim.device), mass[group].to(sim.device)
            )
        task._write_body_state(sim, RIGHT_BODIES[kind], ids, obj_state[group])

    task.object_shape[env_ids] = torch.stack([half_extents[:, 0], half_extents[:, 2], mass], dim=-1).to(task.device)
    q = joint_pos.to(sim.device)
    sim.set_joint_state(env_ids, q, torch.zeros_like(q))
    task.previous_action[env_ids] = sim.action_of(q)
    task.approach_potential[env_ids] = math.nan

    if all("action_delay" in c for c in configs):
        delay = torch.tensor([float(c["action_delay"]) for c in configs], dtype=torch.float32, device=sim.device)
        sim.set_action_delay(env_ids, delay)
    if all("object_delay" in c for c in configs):
        task.object_delay[env_ids] = torch.tensor(
            [int(c["object_delay"]) for c in configs], dtype=torch.long, device=task.device
        )
    if all("servo_frequency_scale" in c and "servo_damping_scale" in c for c in configs):
        freq = torch.tensor([c["servo_frequency_scale"] for c in configs], dtype=torch.float32, device=sim.device)
        damp = torch.tensor([c["servo_damping_scale"] for c in configs], dtype=torch.float32, device=sim.device)
        sim.set_servo_response_scale(env_ids, freq, damp)
    if all("observed_joint_offset" in c for c in configs):
        task.observed_joint_offset[env_ids] = torch.tensor(
            [c["observed_joint_offset"] for c in configs], dtype=torch.float32, device=task.device
        )
    has_obj_fric = all("object_friction" in c for c in configs)
    has_rob_fric = all("robot_friction" in c for c in configs)
    if has_obj_fric or has_rob_fric:
        table = torch.tensor(LOW_TABLE_FRICTION, dtype=torch.float32, device=sim.device).expand(n, 3)
        sim.set_contact_properties(TABLE, env_ids, friction=table)
    if has_obj_fric:
        obj_fric = torch.tensor([c["object_friction"] for c in configs], dtype=torch.float32, device=sim.device)
        for name in task.object_bodies:
            sim.set_contact_properties(name, env_ids, friction=obj_fric)
    if has_rob_fric:
        rob_s = torch.tensor([float(c["robot_friction"]) for c in configs], dtype=torch.float32, device=sim.device)
        rob_fric = torch.stack([rob_s, torch.zeros_like(rob_s), torch.zeros_like(rob_s)], dim=-1)
        for link in task.robot_links:
            sim.set_contact_properties(link, env_ids, friction=rob_fric)
    if all("gripper_timeconst" in c for c in configs):
        tc = torch.tensor([float(c["gripper_timeconst"]) for c in configs], dtype=torch.float32, device=sim.device)
        for body in GRIPPER_BODIES:
            sim.set_contact_properties(body, env_ids, timeconst=tc)
    if all("contact_dampratio" in c for c in configs):
        dr = torch.tensor([float(c["contact_dampratio"]) for c in configs], dtype=torch.float32, device=sim.device)
        for name in (*task.object_bodies, TABLE, *task.robot_links):
            sim.set_contact_properties(name, env_ids, dampratio=dr)

    task.shape[env_ids] = shape.to(task.device)
    task.half_extents[env_ids] = half_extents.to(task.device)
    task.grasp_dims[env_ids] = grasp_dims.to(task.device)
    task.mass[env_ids] = mass.to(task.device)
    task.observed_half_extents[env_ids] = torch.tensor(
        [c.get("observed_half_extents", c["half_extents"]) for c in configs], dtype=torch.float32, device=task.device
    )
    task.observed_grasp_dims[env_ids] = torch.tensor(
        [c.get("observed_grasp_dims", c["grasp_dims"]) for c in configs], dtype=torch.float32, device=task.device
    )
    task.observed_mass[env_ids] = torch.tensor(
        [float(c.get("observed_mass", 0.0)) for c in configs], dtype=torch.float32, device=task.device
    )
    task.touched[env_ids] = False
    task.object_history[:, env_ids] = task.object_state(sim)[env_ids]
    env.episode_len[env_ids] = 0
    env.episode_return[env_ids] = 0.0
    return task.observe(sim)
