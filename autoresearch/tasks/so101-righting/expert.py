"""Editable closed-loop 5-DoF righting expert and balanced multi-shape demonstration collector for DAPG.

Uses only `mujoco`, `numpy`, `torch`, and `elbows_sim` so it runs directly inside Modal GPU containers and locally.
Demos are cached under `$AR_CACHE_DIR/so101-righting/` keyed by this file's SHA-256 prefix and written atomically so
parallel seed containers never corrupt the cache.
"""

from __future__ import annotations

import dataclasses
import hashlib
import itertools
import math
import os
import time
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


def jaw_gap_m(qg: float) -> float:
    """Calibrated inner jaw gap (m) at z_gf = -5 mm for `so101_soft_fin`."""
    if qg <= 0.60:
        return max(0.0, (12.1 + 70.3 * qg) / 1000.0)
    return (54.3 + 111.2 * (qg - 0.60)) / 1000.0


def jaw_mid_offset_m(qg: float) -> float:
    """Shift (+x_g) of `gripper_frame_link` so the open jaw midpoint lands on target."""
    return 0.0008 + 0.5 * jaw_gap_m(qg)


def qg_for_gap(gap_m: float, max_q: float = 0.72) -> float:
    mm = gap_m * 1000.0
    if mm <= 54.3:
        q = (mm - 12.1) / 70.3
    else:
        q = 0.60 + (mm - 54.3) / 111.2
    return float(np.clip(q, 0.12, max_q))


def smooth_interp(q0: np.ndarray, q1: np.ndarray, alpha: float) -> np.ndarray:
    a = float(np.clip(alpha, 0.0, 1.0))
    s = 0.5 * (1.0 - math.cos(math.pi * a))
    return (1.0 - s) * q0 + s * q1


def make_rot_pitched(pan_angle: float, z_dir: np.ndarray, pitch_from_horiz_deg: float, sign: float) -> np.ndarray:
    r_hat = np.array([math.cos(pan_angle), math.sin(pan_angle), 0.0])
    th = math.radians(pitch_from_horiz_deg)
    z_g = math.cos(th) * r_hat + math.sin(th) * np.array([0.0, 0.0, -1.0])
    z_g /= np.linalg.norm(z_g)
    y_raw = sign * z_dir - np.dot(sign * z_dir, z_g) * z_g
    if np.linalg.norm(y_raw) < 1e-4:
        y_raw = np.array([-math.sin(pan_angle), math.cos(pan_angle), 0.0])
    y_g = y_raw / np.linalg.norm(y_raw)
    x_g = np.cross(y_g, z_g)
    return np.column_stack([x_g, y_g, z_g])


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
        steps: int = 55,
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
            if np.linalg.norm(pos_err) < 6e-4 and np.linalg.norm(rot_err) < 4e-3:
                break
            mujoco.mj_jacBody(self.model, self.data, jacp, jacr, self.body_id)
            j = np.vstack([jacp[:, self.v_adr], rot_weight * jacr[:, self.v_adr]])
            err = np.concatenate([pos_err, rot_weight * rot_err])
            dq = np.linalg.solve(j.T @ j + damping * eye5, j.T @ err)
            q = np.clip(q + np.clip(dq, -0.35, 0.35), self.lower, self.upper)
        pos, _ = self.fk(q)
        return q, float(np.linalg.norm(target_pos - pos))

    def solve_best(
        self,
        target_pos: np.ndarray,
        target_rot: np.ndarray,
        seeds: list[np.ndarray],
        *,
        rot_weight: float = 0.35,
        steps: int = 55,
    ) -> tuple[np.ndarray, float]:
        best_q, best_e = seeds[0], 1e9
        for s in seeds:
            q, e = self.solve_pose(target_pos, target_rot, s, rot_weight=rot_weight, steps=steps)
            if e < best_e:
                best_q, best_e = q, e
                if e < 1.5e-3:
                    break
        return best_q, best_e


class RightingController:
    """Closed-loop scripted 5-DoF righting expert tailored across all 5 shapes."""

    def __init__(
        self,
        ik: ArmKinematics,
        q0: np.ndarray,
        obj_pos: np.ndarray,
        z_axis: np.ndarray,
        x_axis: np.ndarray,
        he: np.ndarray,
        gd: np.ndarray,
        shape: int,
        variant: str = "auto",
    ):
        self.ik = ik
        self.shape = shape
        self.hz = float(he[2])
        self.hx = float(he[0])
        self.upper_hw = float(gd[0]) if gd[0] > 0 else self.hx
        zh = np.array([z_axis[0], z_axis[1], 0.0])
        z_dir = zh / max(np.linalg.norm(zh), 1e-6)
        self.z_dir = z_dir
        self.wide_mode = shape in (task_env.CUP, task_env.MUG)

        if variant == "auto":
            if shape == task_env.BOTTLE:
                strat = "neck"
            elif shape == task_env.CUP:
                strat = "body"
            elif shape == task_env.MUG:
                strat = "handle" if x_axis[2] > 0.35 else "rim"
            else:
                strat = "body"
        else:
            strat = variant
        self.strat = strat

        hz, hx = self.hz, self.hx
        if strat == "neck" and shape == task_env.BOTTLE:
            along_z, grasp_hw, grasp_z, clearance = 0.038, 0.0135, 0.017, 0.016
            grasp_xy = (obj_pos + along_z * z_dir)[:2]
        elif strat == "handle" and shape == task_env.MUG:
            along_z, grasp_hw, clearance = 0.002, 0.0050, 0.016
            handle_pt = obj_pos + along_z * z_dir + 0.043 * x_axis
            grasp_z = max(0.016, float(handle_pt[2]) - 0.012)
            grasp_xy = handle_pt[:2]
        elif strat == "rim" and shape in (task_env.CUP, task_env.MUG):
            along_z, grasp_hw, clearance = 0.78 * hz, 0.0035, 0.015
            grasp_z = max(0.022, float(obj_pos[2]) + hx - 0.014)
            grasp_xy = (obj_pos + along_z * z_dir)[:2]
        elif shape == task_env.CYLINDER:
            along_z, grasp_hw, grasp_z, clearance = 0.35 * hz, hx, 0.0062, 0.016
            grasp_xy = (obj_pos + along_z * z_dir)[:2]
        elif shape == task_env.CUP:
            along_z, grasp_hw, clearance = 0.42 * hz, hx, 0.012
            grasp_z = max(0.015, float(obj_pos[2]) - 0.004)
            grasp_xy = (obj_pos + along_z * z_dir)[:2]
        else:
            along_z, grasp_hw, clearance = 0.25 * hz, self.upper_hw, 0.016
            grasp_z = max(0.009, float(obj_pos[2]) - 0.003)
            grasp_xy = (obj_pos + along_z * z_dir)[:2]

        self.grasp_hw = grasp_hw
        self.along_z = along_z
        rel = grasp_xy - SHOULDER_PIVOT_XY
        dist_g = float(np.linalg.norm(rel))
        pan_angle = math.atan2(rel[1], rel[0])
        r_hat = np.array([math.cos(pan_angle), math.sin(pan_angle), 0.0])
        t_hat = np.array([-math.sin(pan_angle), math.cos(pan_angle), 0.0])
        self.r_hat = r_hat
        self.t_hat = t_hat

        sign = 1.0 if float(np.dot(z_dir, t_hat)) >= 0.0 else -1.0
        self.sign = sign
        z_g_down = np.array([0.0, 0.0, -1.0])
        y_g_down = sign * z_dir
        x_g_down = np.cross(y_g_down, z_g_down)
        if dist_g <= 0.25:
            rot_grasp = np.column_stack([x_g_down, y_g_down, z_g_down])
        else:
            rot_grasp = make_rot_pitched(pan_angle, z_dir, 65.0, sign)
            x_g_down, y_g_down, z_g_down = rot_grasp[:, 0], rot_grasp[:, 1], rot_grasp[:, 2]

        open_q = qg_for_gap(2.0 * grasp_hw + clearance, max_q=0.70)
        self.rel_open_q = min(0.86, open_q + 0.18)

        frame_open = np.array([grasp_xy[0], grasp_xy[1], grasp_z]) + jaw_mid_offset_m(open_q) * x_g_down
        frame_close = np.array([grasp_xy[0], grasp_xy[1], grasp_z]) + (grasp_hw + 0.0010) * x_g_down
        frame_pre = frame_open + np.array([0.0, 0.0, 0.055])
        frame_lift = np.array([frame_close[0], frame_close[1], min(0.115, grasp_z + 0.068)])

        q0_seed = float(np.clip(-pan_angle, -1.9, 1.9))
        wr_est = math.atan2(float(np.dot(np.cross(y_g_down, t_hat), [0, 0, 1])), float(np.dot(y_g_down, t_hat)))
        seed_down = np.array([q0_seed, -0.35, 0.65, 1.27, np.clip(wr_est, -2.5, 2.5)])
        q_pre, _ = ik.solve_best(frame_pre, rot_grasp, [seed_down], rot_weight=0.35)
        q_open, _ = ik.solve_best(frame_open, rot_grasp, [q_pre, seed_down], rot_weight=0.35)
        q_close, _ = ik.solve_best(frame_close, rot_grasp, [q_open], rot_weight=0.35, steps=45)
        q_lift, _ = ik.solve_best(frame_lift, rot_grasp, [q_close], rot_weight=0.25)

        z_g_side = r_hat
        y_g_side = np.array([0.0, 0.0, sign])
        x_g_side = np.cross(y_g_side, z_g_side)
        self.rot_side = np.column_stack([x_g_side, y_g_side, z_g_side])
        self.x_g_side = x_g_side

        if self.wide_mode:
            r_place = float(np.clip(dist_g + 0.035, 0.258, 0.296))
        else:
            r_place = float(np.clip(dist_g + 0.04, 0.272, 0.298))
        place_xy = SHOULDER_PIVOT_XY + r_place * r_hat[:2]
        if place_xy[0] > 0.32:
            r_place = min(r_place, (0.32 - SHOULDER_PIVOT_XY[0]) / max(r_hat[0], 0.3))
        if abs(place_xy[1]) > 0.24:
            r_place = min(r_place, 0.24 / max(abs(r_hat[1]), 0.3))
        r_place = max(r_place, 0.258)
        self.place_xy = SHOULDER_PIVOT_XY + r_place * r_hat[:2]

        stand_grasp_z = hz + along_z
        extra_z = 0.045 if self.wide_mode else 0.036
        self.reo_z = min(0.245, stand_grasp_z + extra_z)
        frame_reo = np.array([self.place_xy[0], self.place_xy[1], self.reo_z]) + (grasp_hw + 0.0010) * x_g_side

        seed_side_a = np.array([q_lift[0], -0.6, 0.8, -0.2, -sign * (math.pi / 2)])
        seed_side_b = np.array([q_lift[0], q_lift[1] - 0.25, q_lift[2] + 0.25, q_lift[3] - 1.45, -sign * (math.pi / 2)])
        q_reo, _ = ik.solve_best(frame_reo, self.rot_side, [seed_side_a, seed_side_b], rot_weight=0.45, steps=70)
        self.q_reo = q_reo
        self.q_hov = q_reo.copy()
        self.q_level = q_reo.copy()
        self.phase = "pre"
        self.hover_kfs: list[tuple[int, np.ndarray]] = []
        self.level_kfs: list[tuple[int, np.ndarray]] = []
        self.post_kfs: list[tuple[int, np.ndarray]] = []

        if self.wide_mode:
            self.t_hover = 144
            self.t_level1 = 144
            self.t_level2 = 164
            self.t_kiss = 164
            self.pre_kfs = [
                (0, q0.copy()),
                (16, np.append(q_pre, open_q)),
                (34, np.append(q_open, open_q)),
                (40, np.append(q_open, open_q)),
                (58, np.append(q_close, GRIP_CLOSED)),
                (78, np.append(q_lift, GRIP_CLOSED)),
                (132, np.append(q_reo, GRIP_CLOSED)),
                (self.t_hover, np.append(q_reo, GRIP_CLOSED)),
            ]
        else:
            self.t_hover = 124
            self.t_level1 = 150
            self.t_level2 = 164
            self.t_kiss = 178
            self.pre_kfs = [
                (0, q0.copy()),
                (14, np.append(q_pre, open_q)),
                (30, np.append(q_open, open_q)),
                (36, np.append(q_open, open_q)),
                (54, np.append(q_close, GRIP_CLOSED)),
                (112, np.append(q_reo, GRIP_CLOSED)),
                (self.t_hover, np.append(q_reo, GRIP_CLOSED)),
            ]

    def _plan_hover_low(self, obj_pos: np.ndarray, z_axis: np.ndarray) -> None:
        cmd_pos, _ = self.ik.fk(self.q_reo)
        if float(z_axis[2]) > 0.65:
            clr = float(obj_pos[2]) - self.hz
            drop = max(0.0, clr - 0.022)
            z_hov = float(np.clip(cmd_pos[2] - drop, 0.030, 0.240))
        else:
            z_hov = float(np.clip(self.hz + self.along_z + 0.022, 0.040, 0.235))
        hov_pos = np.array([self.place_xy[0], self.place_xy[1], z_hov]) + (self.grasp_hw + 0.0010) * self.x_g_side
        q_hov, _ = self.ik.solve_pose(hov_pos, self.rot_side, self.q_reo, rot_weight=0.45, steps=55)
        self.q_hov = q_hov
        self.q_level = q_hov.copy()
        self.hover_kfs = [
            (self.t_hover, np.append(self.q_reo, GRIP_CLOSED)),
            (self.t_hover + 20, np.append(q_hov, GRIP_CLOSED)),
            (self.t_level1, np.append(q_hov, GRIP_CLOSED)),
        ]
        self.phase = "hover"

    def _tilt_dq(self, cur_q5: np.ndarray, z_axis: np.ndarray) -> np.ndarray:
        if float(z_axis[2]) < 0.60:
            return np.zeros(2)
        _, r0 = self.ik.fk(cur_q5)
        z_in_g = r0.T @ z_axis
        eps = 0.05
        q3 = cur_q5.copy()
        q3[3] += eps
        _, r3 = self.ik.fk(q3)
        q4 = cur_q5.copy()
        q4[4] += eps
        _, r4 = self.ik.fk(q4)
        dz3 = (r3 @ z_in_g - z_axis) / eps
        dz4 = (r4 @ z_in_g - z_axis) / eps
        jac = np.array(
            [
                [float(np.dot(dz3, self.r_hat)), float(np.dot(dz4, self.r_hat))],
                [float(np.dot(dz3, self.t_hat)), float(np.dot(dz4, self.t_hat))],
            ]
        )
        err = np.array([float(np.dot(z_axis, self.r_hat)), float(np.dot(z_axis, self.t_hat))])
        dq = np.linalg.solve(jac.T @ jac + 0.02 * np.eye(2), -jac.T @ err)
        return np.clip(dq, -0.45, 0.45)

    def _start_level(
        self, t_start: int, t_end: int, q_from: np.ndarray, cur_q5: np.ndarray, z_axis: np.ndarray, gain: float
    ) -> None:
        dq = gain * self._tilt_dq(cur_q5, z_axis)
        q_rot = q_from.copy()
        q_rot[3] = float(np.clip(q_from[3] + dq[0], self.ik.lower[3] + 0.05, self.ik.upper[3] - 0.05))
        q_rot[4] = float(np.clip(q_from[4] + dq[1], self.ik.lower[4] + 0.05, self.ik.upper[4] - 0.05))
        if self.wide_mode:
            q_to = q_rot
        else:
            pos_keep, _ = self.ik.fk(q_from)
            _, rot_want = self.ik.fk(q_rot)
            q_to, _ = self.ik.solve_pose(pos_keep, rot_want, q_rot, rot_weight=0.55, steps=45)
        self.q_level = q_to
        self.level_kfs = [
            (t_start, np.append(q_from, GRIP_CLOSED)),
            (t_start + (12 if self.wide_mode else 8), np.append(q_to, GRIP_CLOSED)),
            (t_end, np.append(q_to, GRIP_CLOSED)),
        ]

    def _plan_kiss_and_release(self, t: int, obj_pos: np.ndarray, z_axis: np.ndarray) -> None:
        p0, r0 = self.ik.fk(self.q_level)
        if float(z_axis[2]) > 0.70:
            clr = float(obj_pos[2]) - self.hz
            max_drop = 0.085 if self.wide_mode else 0.045
            drop = max(0.0, min(max_drop, clr - 0.0015))
            z_end = float(np.clip(p0[2] - drop, 0.018, 0.240))
        else:
            z_end = max(0.025, float(p0[2]) - 0.018)

        place_pos = np.array([p0[0], p0[1], z_end])
        rw = 0.50 if self.wide_mode else 0.60
        q_place, _ = self.ik.solve_pose(place_pos, r0, self.q_level, rot_weight=rw, steps=55)
        place_pos, r_pl = self.ik.fk(q_place)

        nudge_pos = place_pos + 0.015 * r_pl[:, 0]
        q_nudge, _ = self.ik.solve_pose(nudge_pos, r_pl, q_place, rot_weight=0.45, steps=35)
        mid_pos = nudge_pos - 0.025 * self.r_hat + np.array([0.0, 0.0, 0.035])
        q_mid, _ = self.ik.solve_pose(mid_pos, r_pl, q_nudge, rot_weight=0.45, steps=35)
        ret_pos = nudge_pos - 0.055 * self.r_hat + np.array([0.0, 0.0, 0.065]) + 0.015 * r_pl[:, 0]
        ret_pos[2] = min(0.255, ret_pos[2])
        q_ret_raw, _ = self.ik.solve_pose(ret_pos, r_pl, q_mid, rot_weight=0.40, steps=45)
        q_retract = np.clip(q_ret_raw, self.ik.lower + 0.15, self.ik.upper - 0.15)

        dt_down = 28 if self.wide_mode else 16
        self.t_rel_start = t + dt_down
        self.post_kfs = [
            (t, np.append(self.q_level, GRIP_CLOSED)),
            (t + dt_down, np.append(q_place, GRIP_CLOSED)),
            (t + dt_down + 8, np.append(q_place, GRIP_CLOSED)),
            (t + dt_down + 20, np.append(q_place, self.rel_open_q)),
            (t + dt_down + 30, np.append(q_nudge, self.rel_open_q)),
            (t + dt_down + 54, np.append(q_retract, self.rel_open_q)),
            (300, np.append(q_retract, self.rel_open_q)),
        ]
        self.phase = "release"

    def target_at(
        self, t: int, obj_pos: np.ndarray, z_axis: np.ndarray, cur_q5: np.ndarray, joint_vel: np.ndarray
    ) -> np.ndarray:
        if t < self.t_hover:
            target = self.pre_kfs[-1][1]
            for (t0, q0), (t1, q1) in itertools.pairwise(self.pre_kfs):
                if t0 <= t < t1:
                    target = smooth_interp(q0, q1, (t - t0) / max(t1 - t0, 1))
                    break
            if not self.wide_mode and t >= self.t_hover - 18:
                target = target.copy()
                target[:5] = np.clip(target[:5] - 0.08 * joint_vel[:5], self.ik.lower, self.ik.upper)
            return target

        if t < self.t_level1:
            if self.phase == "pre":
                self._plan_hover_low(obj_pos, z_axis)
            target = self.hover_kfs[-1][1]
            for (t0, q0), (t1, q1) in itertools.pairwise(self.hover_kfs):
                if t0 <= t < t1:
                    target = smooth_interp(q0, q1, (t - t0) / max(t1 - t0, 1))
                    break
            target = target.copy()
            target[:5] = np.clip(target[:5] - 0.08 * joint_vel[:5], self.ik.lower, self.ik.upper)
            return target

        if t < self.t_level2:
            if self.phase in ("pre", "hover"):
                self._start_level(self.t_level1, self.t_level2, self.q_hov, cur_q5, z_axis, gain=0.85)
                self.phase = "level1"
            target = self.level_kfs[-1][1]
            for (t0, q0), (t1, q1) in itertools.pairwise(self.level_kfs):
                if t0 <= t < t1:
                    target = smooth_interp(q0, q1, (t - t0) / max(t1 - t0, 1))
                    break
            if not self.wide_mode:
                target = target.copy()
                target[:5] = np.clip(target[:5] - 0.08 * joint_vel[:5], self.ik.lower, self.ik.upper)
            return target

        if t < self.t_kiss:
            if self.phase == "level1":
                self._start_level(self.t_level2, self.t_kiss, self.q_level, cur_q5, z_axis, gain=0.75)
                self.phase = "level2"
            target = self.level_kfs[-1][1]
            for (t0, q0), (t1, q1) in itertools.pairwise(self.level_kfs):
                if t0 <= t < t1:
                    target = smooth_interp(q0, q1, (t - t0) / max(t1 - t0, 1))
                    break
            target = target.copy()
            target[:5] = np.clip(target[:5] - 0.08 * joint_vel[:5], self.ik.lower, self.ik.upper)
            return target

        if self.phase in ("level1", "level2"):
            self._plan_kiss_and_release(t, obj_pos, z_axis)

        target = self.post_kfs[-1][1]
        for (t0, q0), (t1, q1) in itertools.pairwise(self.post_kfs):
            if t0 <= t < t1:
                target = smooth_interp(q0, q1, (t - t0) / max(t1 - t0, 1))
                break
        if t >= self.t_rel_start + 50 or t <= self.t_rel_start + 8:
            target = target.copy()
            target[:5] = np.clip(target[:5] - 0.08 * joint_vel[:5], self.ik.lower, self.ik.upper)
        return target


def expert_hash() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:10]


def get_or_collect_demos(
    cache_dir: str | Path,
    target_episodes: int = 250,
    *,
    seed: int = 100,
    batch_envs: int = 64,
    variants: tuple[str, ...] = ("auto",),
) -> dict[str, torch.Tensor]:
    """Load cached balanced per-shape demos matching this `expert.py` hash, or collect them on CPU."""
    cache_path = Path(cache_dir) / "so101-righting" / f"demos_{expert_hash()}_n{target_episodes}.pt"
    if cache_path.is_file():
        return torch.load(cache_path, map_location="cpu", weights_only=True)

    t0 = time.perf_counter()
    n_shapes = len(task_env.RIGHT_SHAPES)
    quotas = [target_episodes // n_shapes + (1 if i < target_episodes % n_shapes else 0) for i in range(n_shapes)]

    obs_list, critic_list, act_list, shape_list = [], [], [], []
    total_kept, total_attempted = 0, 0

    for shape_idx, (shape_name, quota) in enumerate(zip(task_env.RIGHT_SHAPES, quotas)):
        if quota <= 0:
            continue
        weights = {s: (1.0 if s == shape_name else 0.0) for s in task_env.RIGHT_SHAPES}
        tk = {
            **task_env.TASK_KWARGS,
            "righting": dataclasses.replace(task_env.TASK_KWARGS["righting"], shape_weights=weights),
        }
        env = task_env.make_env(batch_envs, seed + shape_idx * 10007, task_kwargs=tk, backend="mujoco")
        task, sim = env.task, env.sim
        ik = ArmKinematics(task)

        kept, attempted, batch_idx = 0, 0, 0
        max_attempts = max(quota * 20, 640)
        while kept < quota and attempted < max_attempts:
            batch_seed = seed + shape_idx * 10007 + batch_idx * 997
            batch_idx += 1
            obs = env.reset(seed=batch_seed)
            st0 = task.object_state(sim).cpu().numpy().copy()
            q0_obj = torch.as_tensor(st0[:, 3:7])
            z0 = body_z_axis(q0_obj).numpy()
            x0 = body_x_axis(q0_obj).numpy()
            he0 = task.half_extents.cpu().numpy().copy()
            gd0 = task.grasp_dims.cpu().numpy().copy()
            sh0 = task.shape.cpu().numpy().copy()
            q_start = sim.joint_pos().cpu().numpy().copy()

            variant = variants[(batch_idx - 1) % len(variants)]
            ctrls = [
                RightingController(ik, q_start[i], st0[i, :3], z0[i], x0[i], he0[i], gd0[i], int(sh0[i]), variant)
                for i in range(batch_envs)
            ]

            traj_p, traj_c, traj_a = [], [], []
            done_seen = np.zeros(batch_envs, dtype=bool)
            ep_succ = np.zeros(batch_envs, dtype=np.float32)
            for t in range(task.max_episode_steps):
                st = task.object_state(sim).cpu().numpy()
                zt = body_z_axis(torch.as_tensor(st[:, 3:7])).numpy()
                qn = sim.joint_pos().cpu().numpy()[:, :5]
                jv = sim.joint_vel().cpu().numpy()
                targets = np.stack(
                    [ctrls[i].target_at(t, st[i, :3], zt[i], qn[i], jv[i]) for i in range(batch_envs)], axis=0
                )
                act = sim.action_of(torch.as_tensor(targets, dtype=torch.float32)).clamp(-1.0, 1.0)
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
                take = succ_ids[: quota - kept]
                p_stack = torch.stack(traj_p, dim=0)[:, take]
                c_stack = torch.stack(traj_c, dim=0)[:, take]
                a_stack = torch.stack(traj_a, dim=0)[:, take]
                obs_list.append(p_stack.transpose(0, 1).reshape(-1, p_stack.shape[-1]))
                critic_list.append(c_stack.transpose(0, 1).reshape(-1, c_stack.shape[-1]))
                act_list.append(a_stack.transpose(0, 1).reshape(-1, a_stack.shape[-1]))
                shape_list.append(torch.as_tensor(sh0[take.numpy()]))
                kept += len(take)

        env.close()
        total_kept += kept
        total_attempted += attempted
        print(
            f"[expert] {shape_name:8s}: collected {kept}/{quota} demos "
            f"({attempted} attempted, {100.0 * kept / max(attempted, 1):.1f}% rate)",
            flush=True,
        )

    if total_kept == 0:
        raise RuntimeError("expert collected zero successful demonstrations")
    payload = {
        "policy_obs": torch.cat(obs_list, dim=0),
        "critic_obs": torch.cat(critic_list, dim=0),
        "actions": torch.cat(act_list, dim=0),
        "episode_shapes": torch.cat(shape_list, dim=0),
        "episodes": total_kept,
        "attempted": total_attempted,
        "steps_per_episode": task_env.TASK_KWARGS["max_episode_steps"],
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = cache_path.with_suffix(f".tmp.{os.getpid()}.pt")
    torch.save(payload, tmp_path)
    os.replace(tmp_path, cache_path)
    print(f"[expert] total {total_kept}/{target_episodes} balanced demos in {time.perf_counter() - t0:.1f}s", flush=True)
    return payload
