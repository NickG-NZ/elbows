"""SO-101 catch + righting task across the 5 graspable tabletop shapes (cylinder, box, cup, mug, bottle).

One goal-free policy handles three scenarios on the same 54-D observation layout as `so101-righting` (so policies
trained on `so101-righting`, e.g. `afcae951`, warm-start directly with zero observation changes):
- `tip`:    object starts standing, tilted just past its true COM tipping angle about its base edge and falling.
            Episodes do NOT terminate when the object hits the table — the arm can either catch it mid-fall and
            push it back upright (< 10 deg, standing free, no contact) OR recover it from the table and stand it up.
- `wobble`: object starts tilted below its tipping angle with sub-barrier kinetic energy, rocking and settling
            upright on its own. Success requires leaving it completely untouched.
- `still`:  object starts standing upright and at rest. Success requires leaving it completely untouched.
- `fallen`: (optional, 0 weight at eval) object starts lying flat on the table (as in `so101-righting`), useful as a
            small training anchor so floor-recovery skill stays sharp while learning fast mid-fall catches.
"""

from __future__ import annotations

import atexit
import dataclasses
import math
import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path

# Reuse the righting Warp kernel cache when available (must run before warp is imported).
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
from elbows_sim.tasks.so101_reactive import (
    GRAVITY,
    NEAR_GRIPPER_SPREAD_DEG,
    READY_GRIPPER_XY,
    TOUCH_FORCE,
    body_x_axis,
    body_y_axis,
    quaternion_multiply,
)
from torch import Tensor

from elbows_sim import TaskEnv, make_sim

HERE = Path(__file__).resolve().parent
# Look next to this file first (Modal bundle), else in the autoresearch task directory.
SCENE_XML = (
    HERE / "righting_tabletop.xml"
    if (HERE / "righting_tabletop.xml").is_file()
    else HERE.parents[3] / "autoresearch" / "tasks" / "so101-righting" / "righting_tabletop.xml"
)

ACTION_DIM = 6
CONTROL_HZ = 50
RIGHT_SHAPES = ("cylinder", "box", "cup", "mug", "bottle")
CYLINDER, BOX, CUP, MUG, BOTTLE = range(len(RIGHT_SHAPES))
RIGHT_BODIES = (
    "object",
    "object_box",
    "object_cup",
    "object_cup_short_wide",
    "object_cup_short_thin",
    "object_mug",
    "object_mug_short_wide",
    "object_mug_short_thin",
    "object_bottle",
    "object_bottle_short_wide",
    "object_bottle_short_thin",
)
SHAPE_BODY_IDS: dict[int, tuple[int, ...]] = {
    CYLINDER: (0,),
    BOX: (1,),
    CUP: (2, 3, 4),
    MUG: (5, 6, 7),
    BOTTLE: (8, 9, 10),
}
BODY_TO_SHAPE: tuple[int, ...] = (CYLINDER, BOX, CUP, CUP, CUP, MUG, MUG, MUG, BOTTLE, BOTTLE, BOTTLE)
RESIZABLE_BODIES = ("object", "object_box")

SCENARIOS = ("tip", "wobble", "still", "fallen")
TIP, WOBBLE, STILL, FALLEN = range(len(SCENARIOS))

UPRIGHT_DEG = 10.0
UPRIGHT_COS = math.cos(math.radians(UPRIGHT_DEG))
NEAR_UPRIGHT_COS = math.cos(math.radians(25.0))
FALLEN_TILT_DEG = 75.0
FALLEN_TILT_COS = math.cos(math.radians(FALLEN_TILT_DEG))
REST_ANGULAR_SPEED = 0.20  # rad/s
BASE_HEIGHT_TOL = 0.016  # m
MAX_CONSTRAINT_ROWS = 256
POLICY_DIM = 54
# Critic adds exact object state (15) + half_extents (3) + mass (1) + shape_oh (5) + scenario_oh (4) = 28.
PRIVILEGED_SIZE = 28

# Compound bodies keyed by `body_idx` in `RIGHT_BODIES`:
#   (half_extents, grasp_dims, total_mass, base_radius, handle_outer_r)
# Exact COM, inertia, base bottom z, and support vertices are read directly from `sim.model` in `_ensure_compound_geom`.
COMPOUND_SPECS: dict[int, tuple[tuple[float, float, float], tuple[float, float, float], float, float, float]] = {
    2: ((0.0230, 0.0230, 0.055), (0.0230, 0.0046, 0.0), 0.090, 0.0230, 0.0),  # cup tall
    3: ((0.0320, 0.0320, 0.032), (0.0320, 0.0044, 0.0), 0.087, 0.0320, 0.0),  # cup short+wide
    4: ((0.0170, 0.0170, 0.029), (0.0170, 0.0038, 0.0), 0.055, 0.0170, 0.0),  # cup short+thin
    5: ((0.0220, 0.0220, 0.050), (0.0220, 0.0046, 0.0475), 0.111, 0.0220, 0.0475),  # mug tall
    6: ((0.0320, 0.0320, 0.038), (0.0320, 0.0046, 0.0585), 0.135, 0.0320, 0.0585),  # mug short+wide
    7: ((0.0180, 0.0180, 0.031), (0.0180, 0.0040, 0.0395), 0.080, 0.0180, 0.0395),  # mug short+thin
    8: ((0.0235, 0.0235, 0.075), (0.0135, 0.0, 0.0), 0.095, 0.0235, 0.0),  # bottle tall
    9: ((0.0320, 0.0320, 0.046), (0.0140, 0.0, 0.0), 0.114, 0.0320, 0.0),  # bottle short+wide
    10: ((0.0170, 0.0170, 0.042), (0.0100, 0.0, 0.0), 0.055, 0.0170, 0.0),  # bottle short+thin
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
class CatchRightingConfig:
    scenario_weights: dict[str, float] = field(
        default_factory=lambda: {"tip": 0.55, "wobble": 0.15, "still": 0.10, "fallen": 0.20}
    )
    shape_weights: dict[str, float] = field(default_factory=lambda: {s: 0.2 for s in RIGHT_SHAPES})
    # Standing spawns (tip / wobble / still): base edge this far from READY_GRIPPER_XY=(0.226, 0).
    tip_near_gripper: tuple[float, float] = (0.075, 0.13)
    min_base_dist: float = 0.15
    table_margin: float = 0.08
    # Standing objects never tip within this cone of straight away from the arm base.
    tip_away_cone_deg: float = 45.0
    # Tip starts: tilt beyond true COM tipping angle + initial angular velocity toward the fall.
    fall_tilt_beyond_deg: tuple[float, float] = (0.4, 2.0)
    fall_rate: tuple[float, float] = (0.02, 0.16)
    # Wobble starts: fraction of true tipping angle and sub-barrier kinetic energy (rock & self-settle cleanly).
    wobble_tilt: tuple[float, float] = (0.15, 0.40)
    wobble_energy: tuple[float, float] = (0.0, 0.10)
    # Standing base friction high enough to pivot cleanly on tipping/wobble (like so101_reactive).
    tip_friction: tuple[float, float] = (0.6, 1.3)
    # Fallen spawns (matching so101-righting).
    fallen_distance: tuple[float, float] = (0.16, 0.27)
    fallen_bearing_deg: float = 42.0
    # Resizable cylinder & box geometry: covers short+thin, short+wide, medium, and tall proportions.
    cyl_radius: tuple[float, float] = (0.0080, 0.0220)
    cyl_half_height: tuple[float, float] = (0.0250, 0.1000)
    cyl_hollowness: tuple[float, float] = (0.0, 1.0)
    box_half_width: tuple[float, float] = (0.0085, 0.0215)
    box_half_height: tuple[float, float] = (0.0260, 0.1000)
    min_aspect: float = 1.35
    mass_range: tuple[float, float] = (0.025, 0.220)
    start_noise: float = 0.08


class CatchRightingTask(So101CatchRoll):
    instruction = "catch tipping objects and stand them upright free of contact (or recover them if they fall); leave wobbles and still objects alone"
    object_bodies = RIGHT_BODIES

    def __init__(
        self,
        *args,
        max_episode_steps: int = 300,
        catch_righting: CatchRightingConfig | dict | None = None,
        reward: RewardConfig | dict | None = DEFAULT_REWARD,
        randomisation: RandomisationConfig | dict | None = DEFAULT_RANDOMISATION,
        **overrides,
    ):
        self.cr = _config(CatchRightingConfig, catch_righting, overrides)
        unknown_sc = set(self.cr.scenario_weights) - set(SCENARIOS)
        if unknown_sc:
            raise ValueError(f"unknown scenarios {sorted(unknown_sc)}; known: {SCENARIOS}")
        unknown_sh = set(self.cr.shape_weights) - set(RIGHT_SHAPES)
        if unknown_sh:
            raise ValueError(f"unknown shapes {sorted(unknown_sh)}; known: {RIGHT_SHAPES}")
        spawn = SpawnConfig(start_noise=self.cr.start_noise)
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
            name=self.scene.name.replace("so101_roll", "so101_catch_righting"),
            assets={"mjcf": SCENE_XML},
            bodies=RESIZABLE_BODIES,
            max_constraint_rows=MAX_CONSTRAINT_ROWS,
        )
        self._joint_addrs: dict[str, tuple[int, int]] | None = None
        self._compound_geom: dict[int, dict[str, Tensor | float]] | None = None

    def bind(self, num_envs: int, device: torch.device) -> None:
        super().bind(num_envs, device)
        self.scenario = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.shape = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.body_idx = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.half_extents = torch.full((num_envs, 3), 0.02, device=device)
        self.grasp_dims = torch.zeros(num_envs, 3, device=device)
        self.mass = torch.full((num_envs,), 0.09, device=device)
        self.observed_half_extents = torch.zeros(num_envs, 3, device=device)
        self.observed_grasp_dims = torch.zeros(num_envs, 3, device=device)
        self.observed_mass = torch.zeros(num_envs, device=device)
        self.touched = torch.zeros(num_envs, dtype=torch.bool, device=device)
        self.ever_fell_flat = torch.zeros(num_envs, dtype=torch.bool, device=device)
        self.max_tilt_deg = torch.zeros(num_envs, device=device)
        self.all_envs = torch.arange(num_envs, device=device)
        self._joint_addrs = None
        self._compound_geom = None

    def observation_spec(self) -> dict[str, TensorSpec]:
        return {"policy": TensorSpec((POLICY_DIM,)), "critic": TensorSpec((POLICY_DIM + PRIVILEGED_SIZE,))}

    def _ensure_compound_geom(self, sim: Sim) -> dict[int, dict[str, Tensor | float]]:
        """Read exact COM, inertia, base height, and bottom support vertices directly from MuJoCo's `sim.model`."""
        if self._compound_geom is not None:
            return self._compound_geom
        m = sim.model
        out: dict[int, dict[str, Tensor | float]] = {}
        theta24 = np.linspace(0.0, 2.0 * math.pi, 24, endpoint=False)
        rot = np.empty(9)
        for bidx in COMPOUND_SPECS:
            bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, RIGHT_BODIES[bidx])
            pts: list[np.ndarray] = []
            for g in range(m.ngeom):
                if int(m.geom_bodyid[g]) != bid or int(m.geom_contype[g]) == 0:
                    continue
                mujoco.mju_quat2Mat(rot, m.geom_quat[g])
                R = rot.reshape(3, 3)
                pos = m.geom_pos[g]
                sz = m.geom_size[g]
                gtype = int(m.geom_type[g])
                if gtype == int(mujoco.mjtGeom.mjGEOM_BOX):
                    for sx in (-sz[0], sz[0]):
                        for sy in (-sz[1], sz[1]):
                            for sz_v in (-sz[2], sz[2]):
                                pts.append(pos + R @ np.array([sx, sy, sz_v]))
                elif gtype == int(mujoco.mjtGeom.mjGEOM_CYLINDER):
                    for sz_v in (-sz[1], sz[1]):
                        for th in theta24:
                            pts.append(pos + R @ np.array([sz[0] * math.cos(th), sz[0] * math.sin(th), sz_v]))
            arr = np.stack(pts)
            z_bot = float(arr[:, 2].min())
            bottom_xy = arr[arr[:, 2] <= z_bot + 1e-3, :2]
            mass_val = float(m.body_mass[bid])
            ipos = m.body_ipos[bid]
            i_cm = float(max(m.body_inertia[bid][0], m.body_inertia[bid][1]) / max(mass_val, 1e-6))
            out[bidx] = {
                "bottom_xy": torch.as_tensor(bottom_xy, dtype=torch.float32),
                "z_bot": z_bot,
                "x_com": float(ipos[0]),
                "y_com": float(ipos[1]),
                "z_com": float(ipos[2]),
                "i_cm": i_cm,
            }
        self._compound_geom = out
        return out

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
        return states[self.body_idx, self.all_envs]

    def advance(self, sim: Sim) -> None:
        if len(self.object_history) > 1:
            self.object_history = torch.cat([self.object_state(sim)[None], self.object_history[:-1]])

    def _place_standing(self, uniform, n: int, base_radius: Tensor) -> Tensor:
        """Place standing object base near READY_GRIPPER_XY, kept inside table margins and clear of the arm base."""
        cfg = self.cr
        spread = math.radians(NEAR_GRIPPER_SPREAD_DEG)
        dist = uniform(cfg.tip_near_gripper) + base_radius
        direction = uniform((-spread, spread))
        pos = torch.tensor(READY_GRIPPER_XY) + torch.stack([dist * direction.cos(), dist * direction.sin()], dim=-1)
        x = pos[:, 0].clamp(TABLE_X[0] + cfg.table_margin, TABLE_X[1] - cfg.table_margin)
        y = pos[:, 1].clamp(TABLE_Y[0] + cfg.table_margin, TABLE_Y[1] - cfg.table_margin)
        xy = torch.stack([x, y], dim=-1)
        # Push radially outward if too close to the robot base mount at (0, 0).
        r = xy.norm(dim=-1).clamp(min=1e-6)
        too_close = r < cfg.min_base_dist
        if bool(too_close.any()):
            xy[too_close] = xy[too_close] * (cfg.min_base_dist / r[too_close])[:, None]
            xy[:, 0] = xy[:, 0].clamp(TABLE_X[0] + cfg.table_margin, TABLE_X[1] - cfg.table_margin)
            xy[:, 1] = xy[:, 1].clamp(TABLE_Y[0] + cfg.table_margin, TABLE_Y[1] - cfg.table_margin)
        return xy

    def reset(self, sim: Sim, env_ids: Tensor, rng: torch.Generator) -> None:
        cfg = self.cr
        n = len(env_ids)
        sim.reset(env_ids)

        sc_weights = torch.tensor([cfg.scenario_weights.get(s, 0.0) for s in SCENARIOS], dtype=torch.float64)
        sh_weights = torch.tensor([cfg.shape_weights.get(s, 0.0) for s in RIGHT_SHAPES], dtype=torch.float64)
        scenario = torch.multinomial(sc_weights, n, replacement=True, generator=rng)
        shape = torch.multinomial(sh_weights, n, replacement=True, generator=rng)
        body_idx = torch.zeros(n, dtype=torch.long)
        for sh_kind, variants in SHAPE_BODY_IDS.items():
            sh_mask = (shape == sh_kind).nonzero().squeeze(-1)
            if len(sh_mask) == 0:
                continue
            if len(variants) == 1:
                body_idx[sh_mask] = variants[0]
            else:
                pick = torch.randint(0, len(variants), (len(sh_mask),), generator=rng)
                body_idx[sh_mask] = torch.tensor(variants, dtype=torch.long)[pick]

        half_extents = torch.zeros(n, 3)
        grasp_dims = torch.zeros(n, 3)
        mass = torch.zeros(n)
        state = torch.zeros(n, 13)

        for bidx in range(len(RIGHT_BODIES)):
            group = (body_idx == bidx).nonzero().squeeze(-1)
            if len(group) == 0:
                continue
            kind = BODY_TO_SHAPE[bidx]
            m = len(group)
            u = uniform_sampler(rng, m)
            ids = env_ids[group.to(env_ids.device)]
            sc_g = scenario[group]
            handle_outer_r = 0.0

            # 1) Geometry, mass, COM and pivot-radius properties for this body variant.
            if kind == CYLINDER:
                r = u(cfg.cyl_radius)
                hz = torch.maximum(u(cfg.cyl_half_height), cfg.min_aspect * r)
                mass_g = _log_uniform(u, cfg.mass_range)
                hollow_g = u(cfg.cyl_hollowness)
                size_g = torch.stack([r, hz, torch.zeros(m)], dim=-1)
                sim.set_body_size_and_mass(
                    "object", ids, size_g.to(sim.device), mass_g.to(sim.device), hollow_g.to(sim.device)
                )
                he_g = torch.stack([r, r, hz], dim=-1)
                gd_g = torch.stack([r, torch.zeros(m), torch.zeros(m)], dim=-1)
                base_r = r
                z_bot = -hz
                x_com = torch.zeros(m)
                z_com = torch.zeros(m)
                i_cm = (3.0 * (1.0 + hollow_g) * r**2 + 4.0 * hz**2) / 12.0
            elif kind == BOX:
                wx = u(cfg.box_half_width)
                wy = u(cfg.box_half_width)
                hz = torch.maximum(u(cfg.box_half_height), cfg.min_aspect * torch.maximum(wx, wy))
                mass_g = _log_uniform(u, cfg.mass_range)
                size_g = torch.stack([wx, wy, hz], dim=-1)
                sim.set_body_size_and_mass("object_box", ids, size_g.to(sim.device), mass_g.to(sim.device))
                he_g = size_g
                gd_g = torch.stack([wy, torch.zeros(m), torch.zeros(m)], dim=-1)
                base_r = wx
                z_bot = -hz
                x_com = torch.zeros(m)
                z_com = torch.zeros(m)
                i_cm = (4.0 * wx**2 + 4.0 * hz**2) / 12.0
            else:
                he_val, gd_val, mass_val, br, handle_outer_r = COMPOUND_SPECS[bidx]
                cg = self._ensure_compound_geom(sim)[bidx]
                he_g = torch.tensor(he_val).expand(m, 3).clone()
                gd_g = torch.tensor(gd_val).expand(m, 3).clone()
                mass_g = torch.full((m,), mass_val)
                base_r = torch.full((m,), br)
                z_bot = torch.full((m,), float(cg["z_bot"]))
                x_com = torch.full((m,), float(cg["x_com"]))
                z_com = torch.full((m,), float(cg["z_com"]))
                i_cm = torch.full((m,), float(cg["i_cm"]))

            half_extents[group] = he_g
            grasp_dims[group] = gd_g
            mass[group] = mass_g

            # 2) Standing starts (tip, wobble, still) vs fallen starts.
            state_g = torch.zeros(m, 13)
            standing_mask = sc_g != FALLEN
            if bool(standing_mask.any()):
                sm_idx = standing_mask.nonzero().squeeze(-1)
                ms = len(sm_idx)
                us = uniform_sampler(rng, ms)
                pivot = self._place_standing(us, ms, base_r[sm_idx])
                toward_base = torch.atan2(-pivot[:, 1], -pivot[:, 0])
                spread = math.pi - math.radians(cfg.tip_away_cone_deg)
                heading = toward_base + us((-spread, spread))

                body_yaw_offset = torch.zeros(ms)
                if kind in (CUP, BOTTLE):
                    body_yaw_offset = us((-math.pi, math.pi))
                elif kind == MUG:
                    body_yaw_offset = us((math.radians(90.0), math.radians(270.0)))

                if bidx in COMPOUND_SPECS:
                    bxy = self._ensure_compound_geom(sim)[bidx]["bottom_xy"]
                    assert isinstance(bxy, Tensor)
                    alpha = -body_yaw_offset
                    eff_base_r = (bxy[None, :, 0] * alpha[:, None].cos() + bxy[None, :, 1] * alpha[:, None].sin()).amax(
                        dim=-1
                    )
                else:
                    eff_base_r = base_r[sm_idx]

                com_along_fall = x_com[sm_idx] * body_yaw_offset.cos()
                lever_horiz = (eff_base_r - com_along_fall).clamp(min=0.006)
                h_com = (z_com[sm_idx] - z_bot[sm_idx]).clamp(min=0.01)
                tip_angle = torch.atan2(lever_horiz, h_com)

                sc_s = sc_g[sm_idx]
                tilt = torch.zeros(ms)
                rate = torch.zeros(ms)

                is_tip = sc_s == TIP
                if bool(is_tip.any()):
                    tilt[is_tip] = tip_angle[is_tip] + torch.deg2rad(us(cfg.fall_tilt_beyond_deg)[is_tip])
                    rate[is_tip] = us(cfg.fall_rate)[is_tip]

                is_wob = sc_s == WOBBLE
                if bool(is_wob.any()):
                    tw = tip_angle[is_wob] * us(cfg.wobble_tilt)[is_wob]
                    arm = torch.sqrt(h_com[is_wob] ** 2 + lever_horiz[is_wob] ** 2)
                    barrier = GRAVITY * arm * (1.0 - torch.cos(tip_angle[is_wob] - tw))
                    rw = torch.sqrt(
                        (2.0 * us(cfg.wobble_energy)[is_wob] * barrier / (i_cm[sm_idx][is_wob] + arm**2)).clamp(min=0.0)
                    )
                    rw = torch.where(us((0.0, 1.0))[is_wob] < 0.5, rw, -rw)
                    tilt[is_wob] = tw
                    rate[is_wob] = rw

                state_g[sm_idx] = _standing_body_state(
                    pivot,
                    heading,
                    body_yaw_offset,
                    tilt,
                    rate,
                    eff_base_r,
                    -z_bot[sm_idx],
                    x_com[sm_idx],
                    z_com[sm_idx],
                )

            fallen_mask = ~standing_mask
            if bool(fallen_mask.any()):
                fm_idx = fallen_mask.nonzero().squeeze(-1)
                mf = len(fm_idx)
                uf = uniform_sampler(rng, mf)
                bearing_lim = math.radians(cfg.fallen_bearing_deg)
                dist_f = uf(cfg.fallen_distance)
                bearing_f = uf((-bearing_lim, bearing_lim))
                xy_f = torch.stack([dist_f * bearing_f.cos(), dist_f * bearing_f.sin()], dim=-1)
                xy_f[:, 0] = xy_f[:, 0].clamp(TABLE_X[0] + 0.09, TABLE_X[1] - 0.09)
                xy_f[:, 1] = xy_f[:, 1].clamp(TABLE_Y[0] + 0.09, TABLE_Y[1] - 0.09)
                head_f = uf((-math.pi, math.pi))
                if kind == CYLINDER:
                    state_g[fm_idx] = _lying_state(xy_f, head_f, uf((-math.pi, math.pi)), he_g[fm_idx, 0])
                elif kind == BOX:
                    face = (uf((0.0, 1.0)) * 4).long().clamp(max=3)
                    roll = face.float() * (math.pi / 2)
                    resting_half = torch.where((face % 2) == 0, he_g[fm_idx, 0], he_g[fm_idx, 1])
                    upper_half = torch.where((face % 2) == 0, he_g[fm_idx, 1], he_g[fm_idx, 0])
                    grasp_dims[group[fm_idx]] = torch.stack([upper_half, torch.zeros(mf), torch.zeros(mf)], dim=-1)
                    state_g[fm_idx] = _lying_state(xy_f, head_f, roll, resting_half)
                elif kind == MUG:
                    max_roll = math.radians(115.0)
                    roll = uf((-max_roll, max_roll))
                    handle_drop = (-handle_outer_r * roll.cos()).clamp(min=0.0)
                    z_rest = torch.maximum(he_g[fm_idx, 0], handle_drop) + 0.001
                    state_g[fm_idx] = _lying_state(xy_f, head_f, roll, z_rest)
                else:
                    state_g[fm_idx] = _lying_state(xy_f, head_f, uf((-math.pi, math.pi)), he_g[fm_idx, 0] + 0.0005)

            state[group] = state_g
            self._write_body_state(sim, RIGHT_BODIES[bidx], ids, state_g)

        self.object_shape[env_ids] = torch.stack([half_extents[:, 0], half_extents[:, 2], mass], dim=-1).to(self.device)
        self._start_arm(sim, env_ids, rng)
        self._randomise(sim, env_ids, rng)

        # Standing starts use pivot-grade base friction so tipping/wobbling objects pivot cleanly rather than skating.
        standing_all = scenario != FALLEN
        if bool(standing_all.any()):
            st_idx = standing_all.nonzero().squeeze(-1)
            st_ids = env_ids[st_idx.to(env_ids.device)]
            sliding = uniform_sampler(rng, len(st_idx))(cfg.tip_friction)
            fric = torch.stack([sliding, torch.full_like(sliding, 0.005), torch.full_like(sliding, 3e-4)], dim=-1)
            for name in self.object_bodies:
                sim.set_contact_properties(name, st_ids, friction=fric.to(sim.device))

        obs_he = half_extents.clone()
        obs_gd = grasp_dims.clone()
        if self.randomisation.size_noise:
            noise = self.randomisation.size_noise
            scale = uniform_sampler(rng, n)((1 - noise, 1 + noise), n, 3)
            obs_he *= scale
            obs_gd *= scale[:, :1]

        self.scenario[env_ids] = scenario.to(self.device)
        self.shape[env_ids] = shape.to(self.device)
        self.body_idx[env_ids] = body_idx.to(self.device)
        self.half_extents[env_ids] = half_extents.to(self.device)
        self.grasp_dims[env_ids] = grasp_dims.to(self.device)
        self.mass[env_ids] = mass.to(self.device)
        self.observed_half_extents[env_ids] = obs_he.to(self.device)
        self.observed_grasp_dims[env_ids] = obs_gd.to(self.device)
        self.observed_mass[env_ids] = (mass if self.randomisation.observe_mass else torch.zeros(n)).to(self.device)
        self.touched[env_ids] = False
        self.ever_fell_flat[env_ids] = (scenario == FALLEN).to(self.device)
        init_tilt_cos = body_z_axis(state[:, 3:7])[:, 2].clamp(-1.0, 1.0)
        self.max_tilt_deg[env_ids] = torch.rad2deg(torch.acos(init_tilt_cos)).to(self.device)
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
        scenario_oh = torch.nn.functional.one_hot(self.scenario, len(SCENARIOS)).float()
        privileged = [
            true_state[:, :3],
            true_state[:, 7:10],
            0.1 * true_state[:, 10:13],
            body_z_axis(true_state[:, 3:7]),
            body_x_axis(true_state[:, 3:7]),
            10.0 * self.half_extents,
            self.mass[:, None],
            shape_oh,
            scenario_oh,
        ]
        return {"policy": policy, "critic": torch.cat([policy, *privileged], dim=-1)}

    def mirror_observation(self, observation, mirror_action):
        raise NotImplementedError("CatchRightingTask does not use mirror augmentation")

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
        tilt_deg = torch.rad2deg(torch.acos(tilt_cos.clamp(-1.0, 1.0)))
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
            "tilt_deg": tilt_deg,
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
        """Minimal default reward (training script subclasses or customizes reward shaping)."""
        out = self._outcome(sim)
        self.touched |= out["touching_object"]
        self.ever_fell_flat |= out["tilt_cos"] < FALLEN_TILT_COS
        self.max_tilt_deg = torch.maximum(self.max_tilt_deg, out["tilt_deg"])
        standing_free = out["on_table"] & out["upright"] & out["base_on_table"] & ~out["any_contact"]
        arm_speed = sim.joint_vel().norm(dim=-1)
        rc = self.reward_config
        settle = torch.exp(-((out["speed"] / (rc.smooth_rest_speed or 0.05)) ** 2)) * torch.exp(
            -((arm_speed / (rc.still_arm_speed or 0.2)) ** 2)
        )
        rew = (
            2.0 * settle * standing_free.float()
            - rc.fall_penalty * (~out["on_table"]).float()
            - rc.contact_penalty * (out["other_force"] / 10.0).clamp(max=5.0)
            - rc.velocity_penalty * (sim.joint_vel() ** 2).sum(-1)
            - rc.action_rate_penalty * ((action - self.previous_action) ** 2).sum(-1)
        )
        self.previous_action = action.detach().clone()
        return rew

    def terminated(self, sim: Sim) -> Tensor:
        # Never terminate when a tipping object falls onto the table — only when it leaves the table!
        return ~self._outcome(sim)["on_table"]

    def metrics(self, sim: Sim) -> dict[str, Tensor]:
        out = self._outcome(sim)
        arm_speed = sim.joint_vel().norm(dim=-1)
        still_lim = self.reward_config.still_arm_speed or 0.2
        arm_still = arm_speed < still_lim
        standing_free = out["on_table"] & out["upright"] & out["base_on_table"] & ~out["any_contact"]
        upright_success = standing_free & out["at_rest"] & arm_still
        harmless = (self.scenario == WOBBLE) | (self.scenario == STILL)
        # Wobble & still require upright success WITHOUT ever touching the object!
        success = torch.where(harmless, upright_success & ~self.touched, upright_success)
        caught_midair = (self.scenario == TIP) & upright_success & ~self.ever_fell_flat
        recovered_floor = (self.scenario == TIP) & upright_success & self.ever_fell_flat
        propped_upright = (
            out["on_table"] & (out["tilt_cos"] > NEAR_UPRIGHT_COS) & out["base_on_table"] & out["any_contact"]
        )
        return {
            "success": success.float(),
            "upright_success": upright_success.float(),
            "standing_free": standing_free.float(),
            "caught_midair": caught_midair.float(),
            "recovered_floor": recovered_floor.float(),
            "ever_fell_flat": self.ever_fell_flat.float(),
            "propped_upright": propped_upright.float(),
            "fell_off": (~out["on_table"]).float(),
            "touched": self.touched.float(),
            "false_intervention": (harmless & self.touched).float(),
            "scenario": self.scenario.float(),
            "shape": self.shape.float(),
            "final_tilt_deg": out["tilt_deg"],
            "max_tilt_deg": self.max_tilt_deg,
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


def _standing_body_state(
    pivot: Tensor,
    heading: Tensor,
    body_yaw_offset: Tensor,
    tilt: Tensor,
    rate: Tensor,
    base_radius: Tensor,
    base_to_origin_z: Tensor,
    x_com: Tensor,
    z_com: Tensor,
) -> Tensor:
    """Free-body state of a body whose flat base sits at local z = -base_to_origin_z with support radius `base_radius`
    along `heading`, tilted by `tilt` toward `heading` about `pivot` with angular rate `rate`. Linear velocity is
    evaluated at the body's true COM (matching MuJoCo freejoint `qvel[0:3]` semantics)."""
    direction = torch.stack([heading.cos(), heading.sin(), torch.zeros_like(heading)], dim=-1)
    up = torch.tensor([0.0, 0.0, 1.0]).expand_as(direction)
    axis = tilt.sin()[:, None] * direction + tilt.cos()[:, None] * up
    down_edge = tilt.cos()[:, None] * direction - tilt.sin()[:, None] * up
    foot_point = torch.cat([pivot, torch.zeros_like(pivot[:, :1])], dim=-1)
    origin = foot_point + base_to_origin_z[:, None] * axis - base_radius[:, None] * down_edge
    turn = torch.stack([-heading.sin(), heading.cos(), torch.zeros_like(heading)], dim=-1)
    half_tilt = tilt / 2.0
    tilt_turn = torch.cat([half_tilt.cos()[:, None], half_tilt.sin()[:, None] * turn], dim=-1)
    total_yaw = (heading + body_yaw_offset) / 2.0
    zeros = torch.zeros_like(heading)
    yaw_q = torch.stack([total_yaw.cos(), zeros, zeros, total_yaw.sin()], dim=-1)
    quat = quaternion_multiply(tilt_turn, yaw_q)
    angular = rate[:, None] * turn
    com_local = torch.stack([x_com, zeros, z_com], dim=-1)
    com_world = origin + (_quaternion_matrix(quat) @ com_local[:, :, None])[..., 0]
    velocity = torch.cross(angular, com_world - foot_point, dim=-1)
    return torch.cat([origin, quat, velocity, angular], dim=-1)


EVAL_SCENARIO_WEIGHTS = {"tip": 0.50, "wobble": 0.25, "still": 0.25, "fallen": 0.0}
TASK_KWARGS: dict = {
    "max_episode_steps": 300,
    "catch_righting": CatchRightingConfig(),
    "reward": DEFAULT_REWARD,
    "randomisation": DEFAULT_RANDOMISATION,
}


def device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def eval_task_kwargs() -> dict:
    return {
        **TASK_KWARGS,
        "catch_righting": dataclasses.replace(TASK_KWARGS["catch_righting"], scenario_weights=EVAL_SCENARIO_WEIGHTS),
    }


def make_env(num_envs: int, seed: int, task_kwargs: dict | None = None, backend: str | None = None) -> TaskEnv:
    task = CatchRightingTask(**(TASK_KWARGS if task_kwargs is None else task_kwargs))
    if backend is None:
        backend = "mjwarp" if torch.cuda.is_available() else "mujoco"
    dev = torch.device("cpu") if backend == "mujoco" else device()
    return TaskEnv(task, make_sim(backend, task.scene, num_envs, dev), seed=seed)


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
    task = env.task
    if not isinstance(task, CatchRightingTask):
        raise TypeError(f"expected CatchRightingTask, got {type(task).__name__}")
    raw_sim = env.sim
    recorder = _ResetRecorder(raw_sim, env.num_envs, task.robot_links[0])
    env.sim = recorder  # type: ignore[assignment]
    try:
        obs = env.reset(seed=seed)
    finally:
        env.sim = raw_sim
    snapshot: dict[str, Tensor | None] = {
        "scenario": task.scenario.detach().cpu().clone(),
        "shape": task.shape.detach().cpu().clone(),
        "body_idx": task.body_idx.detach().cpu().clone(),
        "half_extents": task.half_extents.detach().cpu().clone(),
        "grasp_dims": task.grasp_dims.detach().cpu().clone(),
        "mass": task.mass.detach().cpu().clone(),
        "hollowness": recorder.hollowness.clone(),
        "object_state": task.object_state(raw_sim).detach().cpu().clone(),
        "joint_pos": raw_sim.joint_pos().detach().cpu().clone(),
        "observed_half_extents": task.observed_half_extents.detach().cpu().clone(),
        "observed_grasp_dims": task.observed_grasp_dims.detach().cpu().clone(),
        "observed_mass": task.observed_mass.detach().cpu().clone(),
        "observed_joint_offset": task.observed_joint_offset.detach().cpu().clone(),
        "object_delay": task.object_delay.detach().cpu().clone(),
        "action_delay": recorder.action_delay.clone() if recorder.action_delay is not None else None,
        "servo_frequency_scale": (
            recorder.servo_frequency_scale.clone() if recorder.servo_frequency_scale is not None else None
        ),
        "servo_damping_scale": (
            recorder.servo_damping_scale.clone() if recorder.servo_damping_scale is not None else None
        ),
        "object_friction": recorder.object_friction.clone() if recorder.object_friction is not None else None,
        "robot_friction": recorder.robot_friction.clone() if recorder.robot_friction is not None else None,
        "gripper_timeconst": recorder.gripper_timeconst.clone() if recorder.gripper_timeconst is not None else None,
        "contact_dampratio": recorder.contact_dampratio.clone() if recorder.contact_dampratio is not None else None,
    }
    return obs, snapshot


def extract_episode_config(
    snapshot: dict[str, Tensor | None], env_id: int, *, outcome: dict[str, float] | None = None
) -> dict:
    sc_idx = int(snapshot["scenario"][env_id].item())  # type: ignore[index]
    sh_idx = int(snapshot["shape"][env_id].item())  # type: ignore[index]
    b_idx = int(snapshot["body_idx"][env_id].item())  # type: ignore[index]
    cfg: dict = {
        "env_id": int(env_id),
        "scenario": sc_idx,
        "scenario_name": SCENARIOS[sc_idx],
        "shape": sh_idx,
        "shape_name": RIGHT_SHAPES[sh_idx],
        "body_idx": b_idx,
        "body_name": RIGHT_BODIES[b_idx],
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
    task = env.task
    if not isinstance(task, CatchRightingTask):
        raise TypeError(f"expected CatchRightingTask, got {type(task).__name__}")
    n = len(configs)
    if n == 0 or n > env.num_envs:
        raise ValueError(f"expected 1..{env.num_envs} configs, got {n}")
    sim = env.sim
    env_ids = torch.arange(n, device=env.device)
    sim.reset(env_ids)

    scenario = torch.tensor([int(c["scenario"]) for c in configs], dtype=torch.long)
    shape = torch.tensor([int(c["shape"]) for c in configs], dtype=torch.long)
    body_idx = torch.tensor(
        [int(c.get("body_idx", SHAPE_BODY_IDS[int(c["shape"])][0])) for c in configs], dtype=torch.long
    )
    half_extents = torch.tensor([c["half_extents"] for c in configs], dtype=torch.float32)
    grasp_dims = torch.tensor([c["grasp_dims"] for c in configs], dtype=torch.float32)
    mass = torch.tensor([float(c["mass"]) for c in configs], dtype=torch.float32)
    hollowness = torch.tensor([float(c.get("hollowness", 0.0)) for c in configs], dtype=torch.float32)
    obj_state = torch.tensor([c["object_state"] for c in configs], dtype=torch.float32)
    joint_pos = torch.tensor([c["joint_pos"] for c in configs], dtype=torch.float32)

    for bidx in range(len(RIGHT_BODIES)):
        group = (body_idx == bidx).nonzero().squeeze(-1)
        if len(group) == 0:
            continue
        kind = BODY_TO_SHAPE[bidx]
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
        task._write_body_state(sim, RIGHT_BODIES[bidx], ids, obj_state[group])

    task.object_shape[env_ids] = torch.stack([half_extents[:, 0], half_extents[:, 2], mass], dim=-1).to(task.device)
    q = joint_pos.to(sim.device)
    sim.set_joint_state(env_ids, q, torch.zeros_like(q))
    task.previous_action[env_ids] = sim.action_of(q)
    task.approach_potential[env_ids] = math.nan

    if all("action_delay" in c for c in configs):
        sim.set_action_delay(
            env_ids, torch.tensor([float(c["action_delay"]) for c in configs], dtype=torch.float32, device=sim.device)
        )
    if all("object_delay" in c for c in configs):
        task.object_delay[env_ids] = torch.tensor(
            [int(c["object_delay"]) for c in configs], dtype=torch.long, device=task.device
        )
    if all("servo_frequency_scale" in c and "servo_damping_scale" in c for c in configs):
        sim.set_servo_response_scale(
            env_ids,
            torch.tensor([c["servo_frequency_scale"] for c in configs], dtype=torch.float32, device=sim.device),
            torch.tensor([c["servo_damping_scale"] for c in configs], dtype=torch.float32, device=sim.device),
        )
    if all("observed_joint_offset" in c for c in configs):
        task.observed_joint_offset[env_ids] = torch.tensor(
            [c["observed_joint_offset"] for c in configs], dtype=torch.float32, device=task.device
        )
    has_obj_fric = all("object_friction" in c for c in configs)
    has_rob_fric = all("robot_friction" in c for c in configs)
    if has_obj_fric or has_rob_fric:
        sim.set_contact_properties(
            TABLE,
            env_ids,
            friction=torch.tensor(LOW_TABLE_FRICTION, dtype=torch.float32, device=sim.device).expand(n, 3),
        )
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

    task.scenario[env_ids] = scenario.to(task.device)
    task.shape[env_ids] = shape.to(task.device)
    task.body_idx[env_ids] = body_idx.to(task.device)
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
    task.ever_fell_flat[env_ids] = (scenario == FALLEN).to(task.device)
    init_tilt_cos = body_z_axis(obj_state[:, 3:7])[:, 2].clamp(-1.0, 1.0)
    task.max_tilt_deg[env_ids] = torch.rad2deg(torch.acos(init_tilt_cos)).to(task.device)
    task.object_history[:, env_ids] = task.object_state(sim)[env_ids]
    env.episode_len[env_ids] = 0
    env.episode_return[env_ids] = 0.0
    return task.observe(sim)
