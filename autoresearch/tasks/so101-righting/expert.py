"""Editable scripted 5-DoF righting expert and demonstration collector for DAPG.

Uses only `mujoco`, `numpy`, `torch`, and `elbows_sim` (no extra dependencies) so it runs directly inside Modal GPU
containers as well as locally. Demos collected on CPU are cached under `$AR_CACHE_DIR/so101-righting/` keyed by this
file's SHA-256 prefix, so edits to `expert.py` automatically collect fresh demonstrations.
"""

from __future__ import annotations

import hashlib
import itertools
import math
from dataclasses import dataclass
from pathlib import Path

import env as task_env
import mujoco
import numpy as np
import torch
from elbows_sim.backends.mujoco_model import load_model
from elbows_sim.tasks.pose import GRIPPER_FRAME
from elbows_sim.tasks.so101_catch_roll import body_z_axis
from elbows_sim.tasks.so101_reactive import body_x_axis

GRIP_CLOSED = -0.17
SHOULDER_PIVOT_XY = np.array([0.0388353, 0.0])


def gripper_open_for_half_width(half_width: float) -> float:
    """Gripper joint angle (rad) giving ~15 mm clearance beyond `2 * half_width` (capped at 0.85 rad)."""
    desired_gap_mm = 2000.0 * half_width + 15.0
    return float(np.clip((desired_gap_mm - 12.1) / 50.8, 0.25, 0.85))


class ArmKinematics:
    """5-DoF damped-least-squares IK for `so101_soft_fin` using an isolated MuJoCo model."""

    def __init__(self, task: task_env.RightingTask):
        self.model = load_model(task.scene)
        self.data = mujoco.MjData(self.model)
        self.body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, GRIPPER_FRAME)
        jids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, j) for j in task.scene.actuated_joints[:5]]
        self.q_adr = np.array([self.model.jnt_qposadr[j] for j in jids])
        self.v_adr = np.array([self.model.jnt_dofadr[j] for j in jids])
        self.lower = np.array([self.model.jnt_range[j, 0] for j in jids])
        self.upper = np.array([self.model.jnt_range[j, 1] for j in jids])

    def fk(self, q5: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        self.data.qpos[self.q_adr] = q5
        mujoco.mj_kinematics(self.model, self.data)
        return self.data.xpos[self.body_id].copy(), self.data.xmat[self.body_id].reshape(3, 3).copy()

    def solve_pose(
        self,
        target_pos: np.ndarray,
        target_rot: np.ndarray,
        seed_q5: np.ndarray,
        *,
        rot_weight: float = 0.35,
        damping: float = 1e-3,
        steps: int = 60,
    ) -> tuple[np.ndarray, float]:
        q = np.clip(seed_q5.astype(float).copy(), self.lower, self.upper)
        jacp = np.zeros((3, self.model.nv))
        jacr = np.zeros((3, self.model.nv))
        eye5 = np.eye(5)
        for _ in range(steps):
            self.data.qpos[self.q_adr] = q
            mujoco.mj_kinematics(self.model, self.data)
            mujoco.mj_comPos(self.model, self.data)
            pos = self.data.xpos[self.body_id]
            rot = self.data.xmat[self.body_id].reshape(3, 3)
            pos_err = target_pos - pos
            rot_err = 0.85 * np.cross(rot[:, 1], target_rot[:, 1]) + 0.25 * np.cross(rot[:, 2], target_rot[:, 2])
            if np.linalg.norm(pos_err) < 4e-4 and np.linalg.norm(rot_err) < 3e-3:
                break
            mujoco.mj_jacBody(self.model, self.data, jacp, jacr, self.body_id)
            j = np.vstack([jacp[:, self.v_adr], rot_weight * jacr[:, self.v_adr]])
            err = np.concatenate([pos_err, rot_weight * rot_err])
            dq = np.linalg.solve(j.T @ j + damping * eye5, j.T @ err)
            q = np.clip(q + np.clip(dq, -0.35, 0.35), self.lower, self.upper)
        pos, _ = self.fk(q)
        return q, float(np.linalg.norm(target_pos - pos))


@dataclass(frozen=True)
class WaypointPlan:
    targets: np.ndarray  # [max_steps, 6] joint targets in rad
    ik_pos_err: float
    strategy: str


def build_righting_plan(
    ik: ArmKinematics,
    start_q: np.ndarray,
    obj_pos: np.ndarray,
    z_axis: np.ndarray,
    x_axis: np.ndarray,
    half_extents: np.ndarray,
    grasp_dims: np.ndarray,
    shape: int,
    max_steps: int,
    variant: str = "auto",
) -> WaypointPlan:
    hx, hz = float(half_extents[0]), float(half_extents[2])
    upper_hw = float(grasp_dims[0]) if grasp_dims[0] > 0 else hx

    z_horiz = np.array([z_axis[0], z_axis[1], 0.0])
    z_norm = np.linalg.norm(z_horiz)
    z_dir = z_horiz / z_norm if z_norm > 1e-6 else np.array([1.0, 0.0, 0.0])

    strategy = variant
    radial_extra = 0.0
    if variant == "auto":
        if shape == task_env.BOTTLE:
            strategy = "neck"
        elif shape == task_env.CUP:
            strategy = "rim"
        elif shape == task_env.MUG and x_axis[2] > 0.40:
            strategy = "handle"
        elif shape == task_env.MUG:
            strategy = "rim"
        else:
            strategy = "body"

    if strategy == "neck" and shape == task_env.BOTTLE:
        along_z = 0.24 * hz
        grasp_hw = 0.0135
        grasp_z_world = 0.018
    elif strategy == "handle" and shape == task_env.MUG:
        along_z = 0.10 * hz
        grasp_hw = 0.0050
        handle_pt = obj_pos + along_z * z_dir + 0.043 * x_axis
        grasp_z_world = max(0.022, float(handle_pt[2]) - 0.018)
        radial_extra = 0.043
    elif strategy == "rim" and shape in (task_env.CUP, task_env.MUG):
        along_z = 0.78 * hz
        grasp_hw = 0.0035
        grasp_z_world = max(0.024, float(obj_pos[2]) + hx - 0.014)
        radial_extra = -(hx - 0.0023)
    else:
        strategy = "body"
        along_z = 0.22 * hz
        grasp_hw = upper_hw
        grasp_z_world = max(0.013, float(obj_pos[2]) - 0.002)

    if strategy == "handle" and shape == task_env.MUG:
        grasp_xy = (obj_pos + along_z * z_dir + 0.043 * x_axis)[:2]
    else:
        grasp_xy = (obj_pos + along_z * z_dir)[:2]

    rel = grasp_xy - SHOULDER_PIVOT_XY
    pan_angle = math.atan2(rel[1], rel[0])
    y_g_zero = np.array([-math.sin(pan_angle), math.cos(pan_angle), 0.0])
    sign = 1.0 if float(np.dot(z_dir, y_g_zero)) >= 0.0 else -1.0

    z_g_down = np.array([0.0, 0.0, -1.0])
    y_g_down = sign * z_dir
    x_g_down = np.cross(y_g_down, z_g_down)
    rot_down = np.column_stack([x_g_down, y_g_down, z_g_down])

    if shape == task_env.MUG and strategy == "body" and float(np.dot(x_axis[:2], -x_g_down[:2])) > 0.35:
        wr_alt = abs(math.atan2(float(np.cross(y_g_zero, -sign * z_dir)[2]), float(np.dot(y_g_zero, -sign * z_dir))))
        if wr_alt < 2.35:
            sign = -sign
            y_g_down = sign * z_dir
            x_g_down = np.cross(y_g_down, z_g_down)
            rot_down = np.column_stack([x_g_down, y_g_down, z_g_down])

    open_q = gripper_open_for_half_width(grasp_hw)
    open_gap_m = (12.1 + 50.8 * open_q) / 1000.0
    frame_grasp_open = np.array([grasp_xy[0], grasp_xy[1], grasp_z_world]) + (0.5 * open_gap_m + 0.0008) * x_g_down
    frame_grasp_close = np.array([grasp_xy[0], grasp_xy[1], grasp_z_world]) + (grasp_hw + 0.0015) * x_g_down
    frame_pre = frame_grasp_open + np.array([0.0, 0.0, 0.055])
    frame_lift = frame_grasp_close + np.array([0.0, 0.0, 0.065])

    q0_seed = float(np.clip(-pan_angle, -1.9, 1.9))
    wr_est = math.atan2(float(np.dot(np.cross(y_g_down, y_g_zero), [0, 0, 1])), float(np.dot(y_g_down, y_g_zero)))
    seed_down = np.array([q0_seed, -0.35, 0.65, 1.27, np.clip(wr_est, -2.5, 2.5)])
    q_pre, err_pre = ik.solve_pose(frame_pre, rot_down, seed_down, rot_weight=0.35, steps=60)
    q_grasp_open, err_grasp = ik.solve_pose(frame_grasp_open, rot_down, q_pre, rot_weight=0.35, steps=60)
    q_grasp_close, _ = ik.solve_pose(frame_grasp_close, rot_down, q_grasp_open, rot_weight=0.35, steps=40)
    q_lift, err_lift = ik.solve_pose(frame_lift, rot_down, q_grasp_close, rot_weight=0.30, steps=60)

    place_dist = float(np.clip(np.linalg.norm(rel) + 0.05, 0.255, 0.305))
    r_hat = np.array([math.cos(pan_angle), math.sin(pan_angle), 0.0])
    place_obj_xy = SHOULDER_PIVOT_XY + place_dist * r_hat[:2]

    z_g_side = r_hat
    y_g_side = np.array([0.0, 0.0, sign])
    x_g_side = np.cross(y_g_side, z_g_side)
    rot_side = np.column_stack([x_g_side, y_g_side, z_g_side])

    stand_grasp_z = hz + along_z
    depth_offset = 0.018 + radial_extra
    frame_place_high = (
        np.array([place_obj_xy[0], place_obj_xy[1], stand_grasp_z + 0.035])
        + (grasp_hw + 0.0015) * x_g_side
        - depth_offset * z_g_side
    )
    frame_place_low = (
        np.array([place_obj_xy[0], place_obj_xy[1], stand_grasp_z + 0.006])
        + (grasp_hw + 0.0015) * x_g_side
        - depth_offset * z_g_side
    )

    seed_side = np.array([q_lift[0], q_lift[1] - 0.25, q_lift[2] + 0.25, q_lift[3] - 1.45, -sign * (math.pi / 2)])
    q_reorient, err_reo = ik.solve_pose(frame_place_high, rot_side, seed_side, rot_weight=0.45, steps=70)
    q_place, err_place = ik.solve_pose(frame_place_low, rot_side, q_reorient, rot_weight=0.45, steps=70)
    frame_release = frame_place_low + 0.020 * x_g_side
    q_release, _ = ik.solve_pose(frame_release, rot_side, q_place, rot_weight=0.45, steps=40)
    q_retract = np.clip(q_release + np.array([0.0, -0.24, -0.10, 0.20, 0.0]), ik.lower + 0.08, ik.upper - 0.08)

    keyframes = [
        (0, np.append(start_q[:5], start_q[5])),
        (20, np.append(q_pre, open_q)),
        (42, np.append(q_grasp_open, open_q)),
        (58, np.append(q_grasp_open, open_q)),
        (80, np.append(q_grasp_close, GRIP_CLOSED)),
        (98, np.append(q_lift, GRIP_CLOSED)),
        (170, np.append(q_reorient, GRIP_CLOSED)),
        (200, np.append(q_place, GRIP_CLOSED)),
        (216, np.append(q_place, GRIP_CLOSED)),
        (234, np.append(q_release, 0.90)),
        (260, np.append(q_retract, 0.90)),
        (max_steps, np.append(q_retract, 0.90)),
    ]
    traj = np.zeros((max_steps, 6), dtype=np.float32)
    for (t0, q0), (t1, q1) in itertools.pairwise(keyframes):
        t0_c, t1_c = min(t0, max_steps), min(t1, max_steps)
        if t1_c <= t0_c:
            continue
        alphas = np.linspace(0.0, 1.0, t1_c - t0_c, endpoint=False)[:, None]
        smooth = 0.5 * (1.0 - np.cos(np.pi * alphas))
        traj[t0_c:t1_c] = (1.0 - smooth) * q0 + smooth * q1
    return WaypointPlan(
        targets=traj, ik_pos_err=max(err_pre, err_grasp, err_lift, err_reo, err_place), strategy=strategy
    )


def expert_hash() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:10]


def get_or_collect_demos(
    cache_dir: str | Path,
    target_episodes: int = 128,
    *,
    seed: int = 100,
    batch_envs: int = 64,
    variants: tuple[str, ...] = ("auto", "body"),
) -> dict[str, torch.Tensor]:
    """Load cached successful demos matching this exact `expert.py` hash, or collect them on CPU."""
    cache_path = Path(cache_dir) / "so101-righting" / f"demos_{expert_hash()}_n{target_episodes}.pt"
    if cache_path.is_file():
        return torch.load(cache_path, map_location="cpu", weights_only=True)

    env = task_env.make_env(batch_envs, seed, backend="mujoco")
    task, sim = env.task, env.sim
    ik = ArmKinematics(task)

    obs_list, critic_list, act_list, shape_list = [], [], [], []
    kept, attempted, batch_idx = 0, 0, 0
    max_attempts = max(target_episodes * 15, 2000)

    while kept < target_episodes and attempted < max_attempts:
        batch_seed = seed + batch_idx * 997
        batch_idx += 1
        obs = env.reset(seed=batch_seed)
        state0 = task.object_state(sim).cpu().numpy().copy()
        quat0 = torch.as_tensor(state0[:, 3:7])
        z0 = body_z_axis(quat0).numpy()
        x0 = body_x_axis(quat0).numpy()
        he0 = task.half_extents.cpu().numpy().copy()
        gd0 = task.grasp_dims.cpu().numpy().copy()
        sh0 = task.shape.cpu().numpy().copy()
        q_start = sim.joint_pos().cpu().numpy().copy()

        variant = variants[(batch_idx - 1) % len(variants)]
        plans = [
            build_righting_plan(
                ik,
                q_start[i],
                state0[i, :3],
                z0[i],
                x0[i],
                he0[i],
                gd0[i],
                int(sh0[i]),
                task.max_episode_steps,
                variant,
            )
            for i in range(batch_envs)
        ]
        all_targets = torch.tensor(np.stack([p.targets for p in plans], axis=1), dtype=torch.float32)

        traj_p, traj_c, traj_a = [], [], []
        done_seen = np.zeros(batch_envs, dtype=bool)
        ep_succ = np.zeros(batch_envs, dtype=np.float32)
        for t in range(task.max_episode_steps):
            act = sim.action_of(all_targets[t]).clamp(-1.0, 1.0)
            traj_p.append(obs["policy"].clone())
            traj_c.append(obs["critic"].clone())
            traj_a.append(act.clone())
            step = env.step(act)
            obs = step.obs
            done = (step.terminated | step.truncated).cpu().numpy()
            if done.any() and "episode" in step.info:
                done_ids = np.flatnonzero(done)
                s_arr = np.atleast_1d(step.info["episode"]["success"].cpu().numpy())
                for slot, env_idx in enumerate(done_ids):
                    if not done_seen[env_idx]:
                        ep_succ[env_idx] = s_arr[slot]
                done_seen[done_ids] = True

        attempted += batch_envs
        succ_ids = torch.as_tensor(np.flatnonzero(ep_succ > 0.5), dtype=torch.long)
        if len(succ_ids) > 0:
            take = succ_ids[: target_episodes - kept]
            p_stack = torch.stack(traj_p, dim=0)[:, take]
            c_stack = torch.stack(traj_c, dim=0)[:, take]
            a_stack = torch.stack(traj_a, dim=0)[:, take]
            obs_list.append(p_stack.transpose(0, 1).reshape(-1, p_stack.shape[-1]))
            critic_list.append(c_stack.transpose(0, 1).reshape(-1, c_stack.shape[-1]))
            act_list.append(a_stack.transpose(0, 1).reshape(-1, a_stack.shape[-1]))
            shape_list.append(torch.as_tensor(sh0[take.numpy()]))
            kept += len(take)
            print(f"[expert] collected {kept}/{target_episodes} demos ({attempted} attempted)", flush=True)

    env.close()
    if kept == 0:
        raise RuntimeError("expert collected zero successful demonstrations")
    payload = {
        "policy_obs": torch.cat(obs_list, dim=0),
        "critic_obs": torch.cat(critic_list, dim=0),
        "actions": torch.cat(act_list, dim=0),
        "episode_shapes": torch.cat(shape_list, dim=0),
        "episodes": kept,
        "attempted": attempted,
        "steps_per_episode": task.max_episode_steps,
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, cache_path)
    return payload
