"""Local visual servo pilot on the paired, mask-selected soft-fin grasp scenes."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scripted_expert import OPEN, TIP
from varied_pickup import environment, reset_case, visible_mask

HOVER = 0.035
CLOSE = 0.010
IDS = torch.tensor([0])
ZERO = torch.zeros(1, 6)
# Coordinates of the learned error are world XYZ in metres and planar closing-axis yaw in radians.
SCALE = np.array([0.025, 0.025, 0.015, np.deg2rad(30)], np.float32)


def wrap_axis(x):
    return (x + np.pi / 2) % np.pi - np.pi / 2


def tool(sim):
    jaw = sim.frame_rot(TIP)[0, :, 0].numpy()
    return np.r_[sim.frame_pos(TIP)[0].numpy(), np.arctan2(jaw[1], jaw[0])]


def target_pose(sim, name, height=HOVER):
    short = sim.frame_rot(name)[0, :2, 1].numpy().copy()
    short /= np.linalg.norm(short)
    xy = sim.frame_pos(name)[0, :2].numpy() + 0.011 * short
    return np.r_[xy, height, np.arctan2(short[1], short[0])]


def difference(goal, current):
    delta = goal - current
    delta[3] = wrap_axis(delta[3])
    return delta


def cameras(sim):
    return np.stack([sim.render(c, width=128, height=96)[0].numpy() for c in ("front", "wrist")])


def request(sim, row):
    reset_case(sim, row)
    mask = visible_mask(sim, row["target"])
    front = sim.render("front", width=128, height=96)[0].numpy()
    y, x = np.nonzero(mask)
    if not len(y):
        raise ValueError("Target missing in initial mask")
    # Explicit mask features at reset, including the selected object's color for wrist-view association.
    xy = np.stack([x / 127, y / 95])
    covariance = np.cov(xy, bias=True)
    return np.r_[xy.mean(1), covariance.ravel() * 1000, front[mask].mean(0) / 255].astype(np.float32)


def start_pose(sim, row, arm):
    reset_case(sim, row)
    position = torch.tensor(np.r_[arm, OPEN][None], dtype=torch.float32)
    sim.set_joint_state(IDS, position, ZERO)
    return difference(target_pose(sim, row["target"]), tool(sim))


def starts(sim, ik, row, count):
    reset_case(sim, row)
    goal = target_pose(sim, row["target"])
    yaw = row["objects"][row["target"]][2]
    center = ik.solve(goal[:3], 22, yaw=yaw)
    rng = np.random.default_rng(row["seed"] + 509 * list(row["objects"]).index(row["target"]))
    # Use the local FK Jacobian to sample both signs of each translation and wrist perturbation.
    jac = np.stack([(ik.pose(center + d)[:3] - ik.pose(center - d)[:3]) / 0.002 for d in 0.001 * np.eye(5)], axis=1)
    inverse_position_jacobian = np.linalg.pinv(jac[:, :4])
    for _ in range(count):
        for _ in range(100):
            xyz = rng.uniform([-0.032, -0.032, -0.014], [0.032, 0.032, 0.020])
            arm = center.copy()
            arm[:4] += inverse_position_jacobian @ xyz
            arm[4] += rng.uniform(-0.74, 0.74)
            if np.all(arm >= ik.lower) and np.all(arm <= ik.upper) and ik.pose(arm)[2] > 0.017:
                yield arm
                break
        else:
            raise ValueError(f"Unable to sample valid open-jaw pose for {row['file']}")


def collect(root, dest, shard, total):
    sim, ik, _, _ = environment(2)
    out = {}
    rows = json.loads((root / "manifest.json").read_text())
    for row in rows[shard::total]:
        cue = request(sim, row)
        split = row["split"]
        data = out.setdefault(split, {k: [] for k in ("image", "cue", "q", "error")})
        for arm in starts(sim, ik, row, {"train": 24, "validation": 12, "test": 4}[split]):
            delta = start_pose(sim, row, arm)
            for k, v in zip(data, (cameras(sim), cue, sim.joint_pos()[0, :5].numpy().copy(), delta), strict=True):
                data[k].append(v)
    dest.mkdir(exist_ok=True, parents=True)
    for split, data in out.items():
        np.savez_compressed(dest / f"{split}-{shard:02d}.npz", **{k: np.stack(v) for k, v in data.items()})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("shard", type=int)
    p.add_argument("total", type=int)
    a = p.parse_args()
    collect(a.root, a.dest, a.shard, a.total)
