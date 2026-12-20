"""Solve the YAM's ready pose: gripper frame at the SO-101's ready gripper position, approach axis tilted as the
SO-101's is, finger travel along the arm's vertical plane. Prints the pose and checks it for contacts.

    uv run python elbows_learn/scripts/so101_reactive/ceiling/yam/ready_pose.py
"""

from __future__ import annotations

import sys

import mujoco
import numpy as np
import torch
from yam_tip.task import JOINTS, READY_POSE, YamReactive

from elbows_sim import make_sim

# The SO-101 at its ready pose (READY_POSE in so101_catch_roll): gripper frame position and its z axis (the fingers).
TARGET_HEIGHT = 0.1246  # m, the SO-101's ready gripper height
TARGET_APPROACH = np.array([0.4447, 0.0, -0.8957])
FINGER_OPENING = 0.022  # m of travel from closed, per finger: ~4.5 cm between the fingers


def solve(target_x: float) -> None:
    target_position = np.array([target_x, 0.0, TARGET_HEIGHT])
    task = YamReactive()
    sim = make_sim("mujoco", task.scene, 1, torch.device("cpu"))
    model = sim.model
    data = mujoco.MjData(model)
    site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "gripper_frame_link")
    qpos_ids = [model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j)] for j in JOINTS]
    lower, upper = task.joint_lower.numpy(), task.joint_upper.numpy()

    def residual(q: np.ndarray) -> np.ndarray:
        data.qpos[:] = model.qpos0
        data.qpos[qpos_ids] = q
        mujoco.mj_kinematics(model, data)
        rotation = data.site_xmat[site].reshape(3, 3)
        # Site axes: z approach; the fingers travel along link_6's x, which is the site's -y (site quat turns -90 deg).
        travel = rotation[:, 1]
        return np.concatenate(
            [10 * (data.site_xpos[site] - target_position), rotation[:, 2] - TARGET_APPROACH, [travel[1]]]
        )

    q = np.array(READY_POSE, dtype=float)
    q[-1] = FINGER_OPENING
    for _ in range(200):
        r = residual(q)
        jac = np.zeros((len(r), 6))
        for i in range(6):
            dq = np.zeros_like(q)
            dq[i] = 1e-6
            jac[:, i] = (residual(q + dq) - r) / 1e-6
        step = np.linalg.solve(jac.T @ jac + 1e-6 * np.eye(6), -jac.T @ r)
        q[:6] = np.clip(q[:6] + step, lower[:6], upper[:6])
    r = residual(q)
    print(f"x {target_x}: pose", np.round(q, 4).tolist(), "residual", np.abs(r).max())
    print("gripper frame", data.site_xpos[site].round(4), "approach", data.site_xmat[site].reshape(3, 3)[:, 2].round(3))
    for body in ("lf_down", "rf_down"):
        print(body, data.xpos[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body)].round(4))
    data.qpos[qpos_ids] = q
    data.qpos[model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "right_finger")]] = -q[-1]
    mujoco.mj_forward(model, data)
    names = [
        mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, model.geom_bodyid[c.geom[k]])
        for c in data.contact[: data.ncon]
        for k in (0, 1)
    ]
    print("contacts at the ready pose:", data.ncon, names)


def main() -> None:
    """Ready poses with the gripper frame at each x given (default: the SO-101's 0.2258 m) at the same height and tilt."""
    for target_x in [float(v) for v in sys.argv[1:]] or [0.2258]:
        solve(target_x)


if __name__ == "__main__":
    main()
