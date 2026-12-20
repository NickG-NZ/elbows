"""Scripted reachability check for the YAM's tip starts: is there a point on the falling object's fall side that the
gripper can reach, facing the object, before the object gets there?

For each start (from eval.py's episodes_*.npz), the untouched fall is predicted with the rigid pivot model of
`tip_expert.py` (I_pivot theta'' = m g R sin(theta - theta_tip), solid bodies). Candidate intercepts: the object at
20/30/40/50 deg tilt, the point 0.5-0.9 of its height up its fall-side face, 1.5 cm out. Inverse kinematics from the
ready pose (and 5 random perturbations of it) puts the gripper frame there with its approach axis against the point's motion (within 60 deg), the arm
clear of the table. An intercept counts as in time if the largest joint move, at the joint's speed limit plus a 50
ms start, takes no longer than the fall to that tilt. Optimistic: no path collision with the object, no settling.

    PYTHONPATH=elbows_learn/scripts/so101_reactive/ceiling/yam uv run python .../reachability.py EPISODES.npz [N]
"""

from __future__ import annotations

import math
import os
import sys

import mujoco
import numpy as np
import torch
from yam_tip.task import JOINTS, READY_POSE, YamReactive

from elbows_sim import make_sim

GRAVITY = 9.81
TILTS = np.radians([20.0, 30.0, 40.0, 50.0])
HEIGHTS = (0.5, 0.6, 0.7, 0.8, 0.9)
STANDOFF = 0.015
MAX_FACING_DEG = float(os.environ.get("MAX_FACING_DEG", "60"))
START_DELAY = 0.05
RESTARTS = 5  # IK restarts from random perturbations of the ready pose
SPEED_LIMITS = {
    "real": np.array([5.45, 5.45, 5.45, 20.9, 20.9, 20.9]),
    "ideal": np.full(6, 20.0),
}


def fall_times(tilt0: float, rate0: float, half_width: float, half_height: float, box: bool) -> np.ndarray:
    """Seconds until the untouched object reaches each of TILTS (inf if never)."""
    tipping = math.atan(half_width / half_height)
    arm = math.hypot(half_width, half_height)
    across = (4 * half_width**2 + 4 * half_height**2) / 12 if box else (3 * half_width**2 + 4 * half_height**2) / 12
    inertia = across + arm**2
    theta, rate, t, dt = tilt0, rate0, 0.0, 1e-3
    times = np.full(len(TILTS), np.inf)
    while t < 4.0 and theta < TILTS[-1]:
        rate += dt * GRAVITY * arm * math.sin(theta - tipping) / inertia
        theta += dt * rate
        t += dt
        for i, target in enumerate(TILTS):
            if theta >= target and times[i] == np.inf:
                times[i] = t
    return times


class Arm:
    def __init__(self) -> None:
        task = YamReactive()
        sim = make_sim("mujoco", task.scene, 1, torch.device("cpu"))
        self.model = sim.model
        self.data = mujoco.MjData(self.model)
        m = self.model
        self.site = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "gripper_frame_link")
        self.qpos_ids = [m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j)] for j in JOINTS[:6]]
        self.dof_ids = [m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j)] for j in JOINTS[:6]]
        self.lower, self.upper = task.joint_lower.numpy()[:6], task.joint_upper.numpy()[:6]
        self.table = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "table")
        self.robot_body = np.zeros(m.nbody, bool)
        for name in task.robot_links:
            self.robot_body[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, name)] = True
        self.ready = np.array(READY_POSE)

    def pose(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        d = self.data
        d.qpos[:] = self.model.qpos0
        d.qpos[self.qpos_ids] = q
        d.qpos[self.qpos_ids[-1] + 1] = READY_POSE[-1]
        mujoco.mj_kinematics(self.model, d)
        mujoco.mj_comPos(self.model, d)
        return d.site_xpos[self.site].copy(), d.site_xmat[self.site].reshape(3, 3)[:, 2].copy()

    def solve_all(self, target: np.ndarray, approach: np.ndarray, rng: np.random.Generator) -> list[np.ndarray]:
        """IK solutions (position within 1 cm, facing within MAX_FACING_DEG, clear of the table) from the ready pose
        and from RESTARTS perturbations of it."""
        solutions = []
        for attempt in range(RESTARTS + 1):
            start = self.ready[:6] + (rng.uniform(-0.8, 0.8, 6) if attempt else 0.0)
            q, error, facing = self.solve(target, approach, np.clip(start, self.lower, self.upper))
            if error <= 0.01 and facing <= MAX_FACING_DEG and self.clear_of_table(q):
                solutions.append(q)
        return solutions

    def solve(self, target: np.ndarray, approach: np.ndarray, start: np.ndarray) -> tuple[np.ndarray, float, float]:
        """IK from `start`; returns (q, position error m, facing error deg)."""
        q = start.copy()
        jac_position = np.zeros((3, self.model.nv))
        jac_rotation = np.zeros((3, self.model.nv))
        for _ in range(100):
            position, axis = self.pose(q)
            mujoco.mj_jacSite(self.model, self.data, jac_position, jac_rotation, self.site)
            jp, jr = jac_position[:, self.dof_ids], jac_rotation[:, self.dof_ids]
            # d(axis) = omega x axis
            skew = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
            ja = -skew @ jr
            error = np.concatenate([target - position, 0.05 * (approach - axis)])
            jac = np.vstack([jp, 0.05 * ja])
            step = np.linalg.solve(jac.T @ jac + 1e-4 * np.eye(6), jac.T @ error)
            q = np.clip(q + np.clip(step, -0.3, 0.3), self.lower, self.upper)
        position, axis = self.pose(q)
        facing = math.degrees(math.acos(np.clip(axis @ approach, -1, 1)))
        return q, float(np.linalg.norm(position - target)), facing

    def clear_of_table(self, q: np.ndarray) -> bool:
        self.pose(q)
        mujoco.mj_forward(self.model, self.data)
        for contact in self.data.contact[: self.data.ncon]:
            bodies = self.model.geom_bodyid[contact.geom]
            if self.table in contact.geom and self.robot_body[bodies].any() and contact.dist < 0:
                return False
        return True


def body_z(quaternion: np.ndarray) -> np.ndarray:
    w, x, y, z = quaternion
    return np.array([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)])


def main() -> None:
    episodes = np.load(sys.argv[1])
    count = int(sys.argv[2]) if len(sys.argv) > 2 else 512
    arm = Arm()
    rng = np.random.default_rng(0)
    rows = []
    for i in range(count):
        state, half = episodes["start_state"][i], episodes["half_extents"][i]
        box = episodes["shape"][i] == 1
        axis = body_z(state[3:7])
        tilt0 = math.acos(np.clip(axis[2], -1, 1))
        lean = axis[:2] / np.linalg.norm(axis[:2])
        rate0 = float(np.linalg.norm(state[10:13]))
        times = fall_times(tilt0, rate0, half[0], half[2], box)
        lean3 = np.array([lean[0], lean[1], 0.0])
        # The pivot: the base's lowest edge, below the centre.
        down_edge = math.cos(tilt0) * lean3 - math.sin(tilt0) * np.array([0, 0, 1.0])
        pivot = state[:3] - half[2] * axis + half[0] * down_edge
        reachable = {name: False for name in SPEED_LIMITS}
        reachable_any_time = False
        for tilt, t_fall in zip(TILTS, times, strict=True):
            obj_axis = math.sin(tilt) * lean3 + math.cos(tilt) * np.array([0, 0, 1.0])
            face = math.cos(tilt) * lean3 - math.sin(tilt) * np.array([0, 0, 1.0])  # fall side, out of the face
            for fraction in HEIGHTS:
                base_centre = pivot - half[0] * face
                point = base_centre + fraction * 2 * half[2] * obj_axis + (half[0] + STANDOFF) * face
                # Tilting further moves the object along `face`; the fingers point back against that motion.
                approach = -face
                for q in arm.solve_all(point, approach, rng):
                    reachable_any_time = True
                    move = np.abs(q - arm.ready[:6])
                    for name, limit in SPEED_LIMITS.items():
                        if (move / limit).max() + START_DELAY <= t_fall:
                            reachable[name] = True
        rows.append((reachable_any_time, reachable["real"], reachable["ideal"]))
    rows = np.array(rows)
    toward = episodes["off_toward_deg"][:count] < 45
    print(f"{count} starts: an intercept reachable facing the object (any time) {100 * rows[:, 0].mean():.1f}%")
    for column, name in ((1, "real"), (2, "ideal")):
        print(
            f"  in time, {name} speed limits: {100 * rows[:, column].mean():.1f}% "
            f"(toward {100 * rows[toward, column].mean():.1f}%, sideways {100 * rows[~toward, column].mean():.1f}%)"
        )
    np.save(sys.argv[1].replace(".npz", f"_reachable{round(MAX_FACING_DEG)}.npy"), rows)


if __name__ == "__main__":
    main()
