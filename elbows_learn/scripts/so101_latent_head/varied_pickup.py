"""Generate independent, strictly verified full SO-101 placements, with scene-level splits."""

import argparse
import atexit
import json
import tempfile
import tomllib
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

import numpy as np
import placement_replay
import torch
from rollout import BASKET, RADIUS, pickup_scene, reset_pickup
from scripted_expert import SETUP, STARTS, ArmIK, UnreachablePose, run

from elbows_sim import make_sim

NAMES = ("blue", "pink", "green", "yellow", "purple")
PALETTE = np.array(
    [
        [0.05, 0.24, 0.86],
        [0.90, 0.13, 0.08],
        [0.21, 0.76, 0.12],
        [0.98, 0.75, 0.04],
        [0.59, 0.17, 0.82],
        [0.06, 0.72, 0.77],
        [0.95, 0.39, 0.10],
        [0.95, 0.52, 0.68],
    ]
)
WIDTH, HEIGHT = placement_replay.WIDTH, placement_replay.HEIGHT
SPLITS = {"train": (101, 42), "validation": (202, 4), "test": (303, 4)}
_resources = ExitStack()
atexit.register(_resources.close)


def sample_case(seed, count):
    rng = np.random.default_rng(seed)
    objects = {}
    while len(objects) < count:
        xy = rng.uniform([0.145, -0.115], [0.29, 0.085])
        if np.linalg.norm(xy - BASKET) < RADIUS + 0.027 or any(
            np.linalg.norm(xy - np.array(v[:2])) < 0.043 for v in objects.values()
        ):
            continue
        objects[NAMES[len(objects)]] = [*xy, float(rng.uniform(-np.pi / 2, np.pi / 2))]
    blend = rng.random()
    start = np.array(STARTS["a"]) * (1 - blend) + np.array(STARTS["b"]) * blend
    start += np.deg2rad(rng.uniform(-1, 1, 6) * [18, 5, 8, 14, 22, 4])
    rig = tomllib.loads(SETUP.read_text())["robotd"]
    start = np.clip(start, rig["plan"]["q_min"], rig["plan"]["q_max"])
    colors = (PALETTE[rng.choice(len(PALETTE), count, replace=False)] * rng.uniform(0.78, 1.08, (count, 1))).clip(
        0.02, 1
    )
    return {"seed": seed, "objects": objects, "initial_q": start.tolist(), "colors": colors.tolist()}


@lru_cache(maxsize=5)
def environment(count):
    torch.set_num_threads(1)
    rig = tomllib.loads(SETUP.read_text())["robotd"]
    work = tempfile.TemporaryDirectory()
    _resources.callback(work.cleanup)
    scene = pickup_scene(Path(work.name), rig["joints"], NAMES[:count])
    planner = make_sim("mujoco", replace(scene, frames=(*scene.frames, "base_link")), num_envs=1)
    _resources.callback(planner.close)
    sim = make_sim("mujoco", scene, num_envs=1)
    _resources.callback(sim.close)
    return sim, ArmIK(planner, rig), rig, work


def reset_case(sim, case):
    for name, color in zip(case["objects"], case["colors"], strict=True):
        sim.model.geom_rgba[sim.model.geom(f"{name}_brick").id, :3] = color
    if "brick_jitter_xy" in case:
        reset_pickup(
            sim, [case["initial_q"]], [0] if case["layout"] == "b" else [], brick_jitter_xy=case["brick_jitter_xy"]
        )
    else:
        reset_pickup(sim, [case["initial_q"]], [], objects=case["objects"])


def visible_mask(sim, target):
    ids = sim.render_geom_ids("front", WIDTH, HEIGHT)
    return ids == sim.model.geom(f"{target}_brick").id


def execute(case, output=None):
    sim, ik, rig, _ = environment(len(case["objects"]))
    try:
        result, rows = run(
            sim, ik, rig, "a", initial_q=case["initial_q"], objects=case["objects"], check_placement=True
        )
    except UnreachablePose:
        return {"status": "ik"}
    except RuntimeError as err:
        if "Tracking stop" not in str(err):
            raise
        return {"status": "tracking_stop"}
    status = "placed" if result["placement_check"]["placed"] and result["success"] else "failed_placement"
    report = {
        "status": status,
        "target": result["target"],
        "check": result["placement_check"],
        "ticks": len(rows),
        "min_table_clearance_m": result["min_table_clearance_m"],
        "planning": result["planning"],
    }
    if status != "placed" or output is None:
        return report
    reset_case(sim, case)
    commands = np.asarray([r["command"] for r in rows], np.float32)
    phases = np.array([r["phase"] for r in rows])
    scored, data = placement_replay.replay(sim, rig, result["target"], commands, phases, capture=True)
    if scored["status"] != "placed":
        raise RuntimeError("RGB replay diverged from the verified placement")
    np.testing.assert_allclose(scored["final_brick_m"], result["final_brick_m"], atol=1e-4, rtol=0)
    np.testing.assert_allclose(data["q"], [r["q_before"] for r in rows], atol=1e-4, rtol=0)
    data["active"] = np.vstack([np.asarray(case["initial_q"], np.float32), commands[:-1]])
    placement_replay.save_archive(output, data)
    return report


def collect(job, shard=0, shards=1, seed_offset=0):
    split, count, directory, quota = job
    root = Path(directory) / split
    root.mkdir(exist_ok=True, parents=True)
    suffix = f"-{shard}" if shards > 1 else ""
    log = root / f"cases-{count}{suffix}.jsonl"
    history = [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
    accepted = sum(r["status"] == "placed" for r in history)
    if any(not (root / r["file"]).exists() for r in history if r["status"] == "placed"):
        raise FileNotFoundError("Accepted trajectory missing from shard")
    with log.open("a") as out:
        for i in range(len(history), min(3000, 10000 // shards)):
            if accepted >= quota:
                break
            seed = seed_offset + SPLITS[split][0] * 1000000 + count * 10000 + i * shards + shard
            case = sample_case(seed, count)
            filename = f"{seed}.npz"
            result = execute(case, root / filename)
            if result["status"] == "placed":
                result["file"] = filename
                accepted += 1
            out.write(json.dumps({**case, **result, "split": split}, allow_nan=False) + "\n")
            out.flush()
            if i % 30 == 0 or accepted == quota:
                print(split, count, i + 1, accepted, flush=True)
    if accepted < quota:
        raise RuntimeError(f"Insufficient successful scenes in {split} with {count} blocks")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    jobs = [(split, count, str(args.output), n) for split, (_, n) in SPLITS.items() for count in range(1, 6)]
    with ProcessPoolExecutor(args.workers) as pool:
        list(pool.map(collect, jobs))
    records = [
        json.loads(line) for f in sorted(args.output.glob("*/cases-*.jsonl")) for line in f.read_text().splitlines()
    ]
    (args.output / "manifest.json").write_text(json.dumps(records, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
