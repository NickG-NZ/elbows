"""Collect verified placements for both possible targets from the same two-block reset."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from placement_replay import replay, save_archive
from rollout import BASKET
from scripted_expert import TrackingStop, UnreachablePose, run
from varied_pickup import NAMES, environment, reset_case, sample_case, visible_mask

QUOTAS = {"train": 64, "validation": 8, "test": 12}


def collect_pair(job):
    root, split, slot, poses = job
    folder = root / split
    folder.mkdir(exist_ok=True, parents=True)
    record = folder / f"pair-{slot}.json"
    if record.exists():
        rows = json.loads(record.read_text())
        if all((folder / r["file"]).is_file() for r in rows):
            return rows
    sim, ik, rig, _ = environment(2)
    for attempt in range(100):
        seed = 2_050_000_000 + list(QUOTAS).index(split) * 100_000 + slot * 100 + attempt
        rng = np.random.default_rng(seed)
        points = poses[rng.choice(len(poses), 2, replace=False)]
        if np.linalg.norm(points[0, :2] - points[1, :2]) < 0.055:
            continue
        scene = sample_case(seed, 2)
        scene["objects"] = {name: xy.tolist() for name, xy in zip(NAMES[:2], points, strict=True)}
        reset_case(sim, scene)
        masks = {name: visible_mask(sim, name) for name in scene["objects"]}
        if any(mask.sum() < 3 for mask in masks.values()):
            continue
        planned = []
        for name in scene["objects"]:
            try:
                result, ticks = run(
                    sim,
                    ik,
                    rig,
                    "a",
                    initial_q=scene["initial_q"],
                    objects=scene["objects"],
                    requested_target=name,
                    check_placement=True,
                )
            except (UnreachablePose, TrackingStop):
                break
            if not (result["success"] and result["placement_check"]["placed"]):
                break
            planned.append(
                (name, np.array([t["command"] for t in ticks], np.float32), np.array([t["phase"] for t in ticks]))
            )
        if len(planned) != 2:
            continue
        rows = []
        first = None
        for name, commands, phases in planned:
            reset_case(sim, scene)
            scored, data = replay(sim, rig, name, commands, phases, capture=True)
            if scored["status"] != "placed":
                raise RuntimeError(f"Scored replay diverged for {seed}/{name}")
            initial = [data[k][0] for k in ("rgb", "rgb_wrist", "q")]
            if first is not None:
                for a, b in zip(first, initial, strict=True):
                    np.testing.assert_array_equal(a, b)
            first = [a.copy() for a in initial]
            data["target_mask"] = masks[name]
            data["active"] = np.vstack([np.asarray(scene["initial_q"], np.float32), commands[:-1]])
            file = f"{seed}-{name}.npz"
            save_archive(folder / file, data)
            rows.append(
                {
                    **scene,
                    **scored,
                    "split": split,
                    "file": file,
                    "pair_slot": slot,
                    "attempt": attempt,
                    "target_pixels": int(masks[name].sum()),
                    "nearest_tray": min(
                        scene["objects"],
                        key=lambda n: np.linalg.norm(np.asarray(scene["objects"][n][:2]) - BASKET),
                    ),
                }
            )
        tmp = record.with_suffix(".tmp")
        tmp.write_text(json.dumps(rows, allow_nan=False))
        tmp.replace(record)
        return rows
    raise RuntimeError(f"No feasible visible pair for {split} slot {slot}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--split", choices=QUOTAS)
    parser.add_argument("--slot", type=int)
    args = parser.parse_args()
    source = json.loads((args.source / "manifest.json").read_text())
    jobs = []
    for split, count in QUOTAS.items():
        if args.split is not None and split != args.split:
            continue
        poses = np.array(
            [
                r["objects"][r["target"]]
                for r in source
                if r["split"] == split and r["status"] == "placed" and r["source"] == "so101-varied-placements-cloud-v1"
            ]
        )
        jobs.extend((args.dest, split, slot, poses) for slot in range(count) if args.slot is None or slot == args.slot)
    if args.slot is not None or args.split is not None:
        if len(jobs) != 1:
            raise ValueError("For one pair supply both its split and a valid slot")
        collect_pair(jobs[0])
        return
    # Interleave splits so every split is exercised early.
    np.random.default_rng(42).shuffle(jobs)
    rows = []
    with ProcessPoolExecutor(args.workers) as pool:
        for done in as_completed([pool.submit(collect_pair, j) for j in jobs]):
            rows.extend(done.result())
            print(f"{len(rows) // 2}/{len(jobs)} verified layout pairs", flush=True)
    rows.sort(key=lambda r: (r["split"], r["pair_slot"], r["target"]))
    (args.dest / "manifest.json").write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
