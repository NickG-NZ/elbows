"""Paired physical rollouts from the very same open-jaw perturbations for each controller."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from grasp_correction import (
    CLOSE,
    HOVER,
    SCALE,
    cameras,
    difference,
    request,
    start_pose,
    starts,
    target_pose,
    tool,
    wrap_axis,
)
from grasp_correction_train import VisualFeatures, load_heads
from placement import LIFT_HEIGHT_M, BrickContacts
from rollout import BRICK_HALF_HEIGHT_M, FPS
from scripted_expert import OPEN
from varied_pickup import environment, reset_case


def coordinates(ik, q):
    raw = ik.pose(q)
    return np.r_[raw[:3], np.arctan2(raw[7], raw[6]), np.arctan2(np.linalg.norm(raw[3:5]), -raw[5])]


def move_goal(ik, q, delta):
    """Damped local IK from joint encoders. Preserve approach pitch during each Cartesian move."""
    goal = coordinates(ik, q)
    goal[:4] += delta
    goal[2] = max(0.004, goal[2])
    weights = np.array([1.0, 1.0, 1.0, 0.05, 0.05])
    dq = 0.001 * np.eye(5)
    for _ in range(6):
        current = coordinates(ik, q)
        error = goal - current
        error[3] = wrap_axis(error[3])
        if np.linalg.norm(weights * error) < 0.00015:
            break
        cols = np.stack([coordinates(ik, q + d) - current for d in dq], axis=1)
        cols[3] = wrap_axis(cols[3])
        jac = weights[:, None] * cols / 0.001
        dq_cmd = np.linalg.solve(jac.T @ jac + 0.000018 * np.eye(5), jac.T @ (weights * error))
        q = np.clip(q + np.clip(dq_cmd, -0.16, 0.16), ik.lower, ik.upper)
    return q


class Driver:
    def __init__(self, sim, rig):
        self.sim = sim
        self.rig = rig
        self.previous = self.measured()
        self.command = self.previous.copy()
        self.trim = np.zeros(5)
        self.lag = np.zeros(6, dtype=int)
        self.stopped = False

    def measured(self):
        return self.sim.joint_pos()[0].numpy().astype(float)

    def tick(self, goal):
        if self.stopped:
            return
        joint = self.measured()
        self.trim = np.clip(self.trim + 0.055 * (goal[:5] - joint[:5]), -0.085, 0.085)
        target = goal.copy()
        target[:5] += self.trim - 2.5 * (joint[:5] - self.previous[:5])
        self.previous = joint
        step = self.rig["safety"]["max_speed_rad_s"] / FPS
        self.command = np.clip(
            np.clip(np.clip(target, joint - 0.14, joint + 0.14), self.command - step, self.command + step),
            self.rig["plan"]["q_min"],
            self.rig["plan"]["q_max"],
        )
        self.sim.set_action(self.sim.action_of(torch.tensor(self.command[None], dtype=torch.float32)))
        self.sim.step()
        limit = np.deg2rad(self.rig["safety"]["max_tracking_error_deg"])
        self.lag = np.where(np.abs(self.command - self.measured()) > limit, self.lag + 1, 0)
        self.stopped = bool(np.any(self.lag >= np.ceil(FPS * self.rig["safety"]["tracking_error_s"])))


def learned_delta(sim, cue, encoder, head):
    device = head.mean.device
    state = torch.tensor(np.r_[cue, sim.joint_pos()[0, :5].numpy()][None], device=device).float()
    if head.visual:
        feature = encoder(torch.from_numpy(cameras(sim)[None]).to(device))
    else:
        feature = None
    return head(feature, state)[0].cpu().numpy() * SCALE


def rollout(sim, ik, rig, row, arm, cue, mode, encoder=None, head=None, *, driver=None):
    name = row["target"]
    if driver is None:
        start_pose(sim, row, arm)
        driver = Driver(sim, rig)
    before = difference(target_pose(sim, name), tool(sim))
    hold_q = driver.measured()[:5]
    for _ in range(5):
        if mode == "hold":
            goal = hold_q
        else:
            delta = (
                difference(target_pose(sim, name), tool(sim))
                if mode == "oracle"
                else learned_delta(sim, cue, encoder, head)
            )
            step = np.clip(0.8 * delta, [-0.022, -0.022, -0.014, -0.36], [0.022, 0.022, 0.014, 0.36])
            goal = move_goal(ik, driver.measured()[:5], step)
        for _ in range(10):
            driver.tick(np.r_[goal, OPEN])
    after = difference(target_pose(sim, name), tool(sim))
    # Every arm gets the same relative descent, closure and vertical lift. No object pose is used in these commands.
    q = driver.measured()[:5]
    down = move_goal(ik, q, [0, 0, CLOSE - HOVER, 0])
    for u in np.linspace(0, 1, 22):
        driver.tick(np.r_[(1 - u) * q + u * down, OPEN])
    for _ in range(10):
        driver.tick(np.r_[down, OPEN])
    at_close = difference(target_pose(sim, name, CLOSE), tool(sim))
    for _ in range(28):
        driver.tick(np.r_[down, -0.015])
    hold = driver.measured()[:5]
    up = move_goal(ik, hold, [0, 0, 0.055, 0])
    probe = BrickContacts(sim, name)
    lift_run = longest = 0
    for u in np.r_[np.linspace(0, 1, 28), np.ones(12)]:
        driver.tick(np.r_[(1 - u) * hold + u * up, -0.015])
        airborne = sim.frame_pos(name)[0, 2].item() > BRICK_HALF_HEIGHT_M + LIFT_HEIGHT_M
        lift_run = lift_run + 1 if airborne and probe.read()[0] and not driver.stopped else 0
        longest = max(lift_run, longest)
    return {
        "before": before.tolist(),
        "after": after.tolist(),
        "at_close": at_close.tolist(),
        "lifted": longest >= 3,
        "max_lift_ticks": longest,
        "tracking_stop": driver.stopped,
    }


def full_approach(net, sim, ik, rig, row, cue, encoder, large):
    from varied_eval import rollout as approach

    prefix = []
    lag_at_close = None

    def record(_sim, _tick, _q, active, next_command, lag):
        nonlocal lag_at_close
        if active[5] >= 0.35 > next_command[5]:
            lag_at_close = lag.copy()
            return True
        prefix.append(next_command.copy())
        return False

    result = approach(net, row, stride=1, before_command=record, requested_target=row["target"])
    trials = []
    for mode in ("hold", "dino_192", "oracle"):
        trial = {
            "seed": row["seed"],
            "target": row["target"],
            "mode": mode,
            "handoff_tick": result.get("handoff_tick"),
            "lifted": False,
        }
        if lag_at_close is not None:
            reset_case(sim, row)
            previous = sim.joint_pos()[0].numpy().copy()
            for command in prefix:
                previous = sim.joint_pos()[0].numpy().copy()
                sim.set_action(sim.action_of(torch.tensor(command[None], dtype=torch.float32)))
                sim.step()
            driver = Driver(sim, rig)
            driver.previous = previous
            driver.command = prefix[-1].copy()
            driver.lag = lag_at_close.copy()
            # Open and return to the training height using tool FK and the known table plane.
            q = driver.measured()[:5]
            above = move_goal(ik, q, [0, 0, HOVER - coordinates(ik, q)[2], 0])
            for u in np.r_[np.linspace(0, 1, 20), np.ones(10)]:
                driver.tick(np.r_[(1 - u) * q + u * above, OPEN])
            trial.update(rollout(sim, ik, rig, row, None, cue, mode, encoder, large, driver=driver))
        trials.append(trial)
    return trials


def summarize(rows):
    summary = {
        "n": len(rows),
        "lifts": sum(r["lifted"] for r in rows),
        "tracking_stops": sum(r["tracking_stop"] for r in rows),
    }
    for when in ("before", "after", "at_close"):
        a = np.array([r[when] for r in rows])
        xy = 1000 * np.linalg.norm(a[:, :2], axis=1)
        yaw = np.abs(np.rad2deg(a[:, 3]))
        summary[when] = {
            "xy_median_mm": float(np.median(xy)),
            "xy_p90_mm": float(np.percentile(xy, 90)),
            "z_median_mm": float(np.median(1000 * np.abs(a[:, 2]))),
            "yaw_median_deg": float(np.median(yaw)),
            "yaw_p90_deg": float(np.percentile(yaw, 90)),
            "aligned": int(np.sum((xy <= 5) & (1000 * np.abs(a[:, 2]) <= 3) & (yaw <= 10))),
        }
    return summary


@torch.inference_mode()
def evaluate(data, root, shard, total):
    rows = [r for r in json.loads((data / "manifest.json").read_text()) if r["split"] == "test"][shard::total]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sim, ik, rig, _ = environment(2)
    encoder = VisualFeatures(root / "backbone").to(device).eval()
    heads = load_heads(root, device)
    timings = []
    from varied_bc import load_policy

    approach_policy = load_policy("/tmp/so101-approach.pt")
    out = []
    integration = []
    for completed, row in enumerate(rows, 1):
        cue = request(sim, row)
        for idx, arm in enumerate(starts(sim, ik, row, 4)):
            for mode in ("hold", "oracle", *heads):
                record = rollout(sim, ik, rig, row, arm, cue, mode, encoder, heads.get(mode))
                out.append(dict(seed=row["seed"], target=row["target"], perturbation=idx, mode=mode, **record))
        integration.extend(full_approach(approach_policy, sim, ik, rig, row, cue, encoder, heads["dino_192"]))
        print(f"Shard {shard}: scored {completed}/{len(rows)} target requests", flush=True)
        if not timings:
            # Batch one, both views, materialized camera frames. Includes device copies and a synchronous readback.
            image = torch.from_numpy(cameras(sim)[None])
            state_in = torch.tensor(np.r_[cue, sim.joint_pos()[0, :5].numpy()][None]).float()
            for i in range(60):
                t = time.perf_counter()
                heads["dino_192"](encoder(image.to(device)), state_in.to(device)).cpu()
                if i >= 10:
                    timings.append(1000 * (time.perf_counter() - t))
    (root / f"rollout-{shard:02d}.json").write_text(
        json.dumps({"rows": out, "forward_ms": timings, "full_approach": integration}, allow_nan=False)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("shard", type=int)
    p.add_argument("total", type=int)
    args = p.parse_args()
    evaluate(args.data, args.root, args.shard, args.total)
