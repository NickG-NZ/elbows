"""One round of on-policy approach corrections and matched ordinary expert supervision."""

import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from rollout import BASKET, RADIUS
from scripted_expert import DEFAULT_GRASP, TIP, UnreachablePose, follow_plan, pick_plan, run
from varied_bc import HISTORY, HORIZONS, load_policy, pose_label
from varied_eval import rollout
from varied_pickup import HEIGHT, WIDTH, environment, reset_case, sample_case

WINDOWS = 96


def candidate(parent, seed):
    """Fresh arm start and colors, with each block perturbed around a verified training layout."""
    count = len(parent["objects"])
    case = sample_case(seed, count)
    rng = np.random.default_rng([seed, 17])
    positions = []
    for name, original in parent["objects"].items():
        xy = np.asarray(original[:2]) + rng.uniform(-0.008, 0.008, 2)
        if (xy < [0.145, -0.115]).any() or (xy > [0.29, 0.085]).any():
            return None
        if np.linalg.norm(xy - BASKET) < RADIUS + 0.027 or any(np.linalg.norm(xy - p) < 0.043 for p in positions):
            return None
        yaw = (original[2] + rng.uniform(-0.15, 0.15) + np.pi / 2) % np.pi - np.pi / 2
        case["objects"][name] = [*xy, yaw]
        positions.append(xy)
    return case


def expert_from_start(case):
    sim, ik, rig, _ = environment(len(case["objects"]))
    return run(sim, ik, rig, "a", initial_q=case["initial_q"], objects=case["objects"], check_placement=True)


def verified(res):
    return res["success"] and res["placement_check"]["placed"]


def learner_takeover(case, net):
    target = case["target"]
    prefix = []
    handoff = {}
    earliest = 96 + case["seed"] % 48

    def before(sim, tick, q, active, nxt, error_ticks):
        if earliest <= tick <= 175 and q[5] > 0.22:
            brick = sim.frame_pos(target)[0].numpy()
            axis = sim.frame_rot(target)[0, :2, 1].numpy()
            tip = sim.frame_pos(TIP)[0].numpy()
            gap = np.linalg.norm(tip[:2] - brick[:2] - 0.011 * axis)
            if 0.004 <= gap <= 0.055 and tip[2] < 0.065 and brick[2] < 0.010:
                handoff.update(
                    tick=tick,
                    xy_mm=float(gap * 1000),
                    tool_z_mm=float(tip[2] * 1000),
                    q=q.copy(),
                    active=active.copy(),
                    errors=error_ticks.copy(),
                )
                return True
        prefix.append(nxt.copy())
        return False

    rollout(net, case, stride=1, before_command=before)
    return prefix, handoff


def correct(case, handoff, *, grasp=DEFAULT_GRASP):
    """Replan on the live brick, without resetting the learner's arm, contacts, velocities or commands."""
    sim, ik, rig, _ = environment(len(case["objects"]))
    target = case["target"]
    brick = sim.frame_pos(target)[0].numpy().astype(float)
    axis = sim.frame_rot(target)[0, :2, 0].numpy()
    yaw = float(np.arctan2(axis[1], axis[0]))
    stages, withdraw = pick_plan(ik, brick, yaw, verify=True, grasp=grasp)
    if handoff["tool_z_mm"] < 28 and handoff["xy_mm"] > 12:
        # Obtain clearance before crossing a brick that is already near the fingers.
        stages[0] = replace(stages[0], ramp=30, dwell=3)
    else:
        stages = stages[1:]
    return follow_plan(
        sim,
        rig,
        case["objects"],
        target,
        stages,
        withdraw,
        handoff["q"],
        handoff["active"],
        error_ticks=handoff["errors"],
    )


def supervision_ticks(start, end):
    # Every state just after the takeover, followed by evenly spaced windows through withdrawal.
    if end - start < WINDOWS:
        raise ValueError("Expert continuation too short")
    return np.r_[np.arange(start, start + 32), np.linspace(start + 32, end - 1, WINDOWS - 32, dtype=int)]


def windows(case, prefix, rows, start, expected_final):
    """Replay issued commands to export actual learner history and exclusively expert action labels."""
    sim, _, _, _ = environment(len(case["objects"]))
    reset_case(sim, case)
    actions = np.asarray([*prefix, *(row["command"] for row in rows)], np.float32)
    origins = supervision_ticks(start, len(actions))
    if origins[0] < len(prefix):
        raise ValueError("Learner actions cannot be labels")
    capture = set(origins) | {0}
    images = {}
    measured = []
    for i, action in enumerate(actions):
        q = sim.joint_pos()[0].numpy().copy()
        measured.append(q)
        if i in capture:
            images[i] = sim.render("front", width=WIDTH, height=HEIGHT)[0].numpy().copy()
        sim.set_action(sim.action_of(torch.from_numpy(action[None])))
        sim.step()
    q = np.asarray(measured)
    np.testing.assert_allclose(q[len(prefix) :], [row["q_before"] for row in rows], atol=1e-4, rtol=0)
    np.testing.assert_allclose(sim.frame_pos(case["target"])[0].numpy(), expected_final, atol=1e-4, rtol=0)
    active = np.vstack([q[0], actions[:-1]])
    past = np.maximum(origins[:, None] + HISTORY, 0)
    future = np.minimum(origins[:, None] + HORIZONS, len(actions) - 1)
    return {
        "first": images[0],
        "live": np.stack([images[i] for i in origins]),
        "robot": np.concatenate((q, active), 1)[past],
        "delta": actions[future] - q[origins, None],
        "pose": np.asarray(pose_label(case), np.float32),
        "ticks": origins,
    }


def attempt(case, net, dest):
    clean, clean_rows = expert_from_start(case)
    if not verified(clean):
        return {"status": "ordinary_failed"}
    case["target"] = clean["target"]
    prefix, take = learner_takeover(case, net)
    if not take:
        return {"status": "no_eligible_handoff"}
    recovery, recovery_rows = correct(case, take)
    info = {key: take[key] for key in ("tick", "xy_mm", "tool_z_mm")}
    if not verified(recovery):
        return {"status": "recovery_failed", **info}
    # Match counts and sample both ordinary and corrective supervision from the late approach onward.
    clean_start = min(take["tick"], 151)
    for arm, pre, rows, start, result in (
        ("ordinary", [], clean_rows, clean_start, clean),
        ("correction", prefix, recovery_rows, len(prefix), recovery),
    ):
        data = windows(case, pre, rows, start, result["final_brick_m"])
        with (dest / f"{case['seed']}-{arm}.npz").open("wb") as f:
            np.savez_compressed(f, **data)
    return {
        "status": "accepted",
        "target": case["target"],
        **info,
        "windows": WINDOWS,
        "ordinary_check": clean["placement_check"],
        "recovery_check": recovery["placement_check"],
    }


def collect(parents, net, shard, dest, quota):
    dest.mkdir(parents=True, exist_ok=True)
    path = dest / "attempts.jsonl"
    records = [json.loads(l) for l in path.read_text().splitlines()] if path.exists() else []
    accepted = sum(r["status"] == "accepted" for r in records)
    for i in range(len(records), 150):
        if accepted >= quota:
            break
        seed = 1_200_000_000 + shard * 1000 + i
        parent = parents[(i + shard) % len(parents)]
        case = candidate(parent, seed)
        try:
            result = attempt(case, net, dest) if case else {"status": "geometry"}
        except UnreachablePose:
            result = {"status": "ik"}
        except RuntimeError as e:
            if "Tracking stop" not in str(e):
                raise
            result = {"status": "tracking_stop"}
        record = {"seed": seed, "parent_seed": parent["seed"], "count": len(parent["objects"]), **result}
        if result["status"] == "accepted":
            record["scene"] = case
            accepted += 1
        with path.open("a") as f:
            f.write(json.dumps(record, allow_nan=False) + "\n")
        print(shard, i + 1, result["status"], accepted, flush=True)
    if accepted < quota:
        raise RuntimeError(f"Only {accepted} verified pairs in shard {shard}")


if __name__ == "__main__":
    parents, weights, shard, dest, quota = sys.argv[1:]
    collect(json.loads(Path(parents).read_text()), load_policy(weights), int(shard), Path(dest), int(quota))
