"""Map archived scripted LEGO demonstrations to the soft-fin arm with synchronized front and wrist RGB."""

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from placement_replay import replay, save_archive
from rollout import BRICKS
from scripted_expert import TrackingStop, UnreachablePose, run
from varied_pickup import environment, reset_case

PRODUCTION = "so101-varied-placements-cloud-v1"
PILOT = "so101-varied-placements-v1"
DAGGER = "so101-dagger-v1"
LIFT = "so101-lego-lift/expert-v2"
EARLY_LIFT = "so101-lego-lift/expert-v1"


def source_cases(runs):
    for source in (PRODUCTION, PILOT):
        logs = sorted((runs / source).glob("*/*.jsonl"))
        if not logs:
            raise FileNotFoundError(runs / source)
        for log in logs:
            for line in log.read_text().splitlines():
                record = json.loads(line)
                if record["status"] == "placed":
                    yield {k: record[k] for k in ("seed", "split", "initial_q", "objects", "target", "colors")} | {
                        "source": source,
                        "source_file": record["file"],
                    }
    for record in json.loads((runs / DAGGER / "collection.json").read_text()):
        if record["status"] == "accepted":
            yield {**record["scene"], "source": DAGGER, "split": "train", "parent_seed": record["parent_seed"]}
    for i, r in enumerate(json.loads((runs / LIFT / "manifest.json").read_text())):
        shift = np.array(r["brick_jitter_xy"]) + ([0.012, -0.01] if r["layout"] == "b" else [0, 0])
        xy = np.array([[0.175, -0.067], [0.175, -0.025], [0.222, -0.033]]) + shift
        yield {
            **{k: r[k] for k in ("episode", "layout", "brick_jitter_xy", "split", "initial_q", "target")},
            "seed": -(i + 1),
            "source": LIFT,
            "source_file": r["episode"] + ".npz",
            "objects": {n: [*pos.tolist(), 0.0] for n, pos in zip(BRICKS, xy, strict=True)},
            "colors": [[0.03, 0.19, 0.83], [0.98, 0.52, 0.41], [0.30, 0.84, 0.18]],
        }


def early_lift_cases(runs):
    """Older command recordings on the same 26 starts and original splits."""
    originals = {r["episode"]: r for r in json.loads((runs / EARLY_LIFT / "manifest.json").read_text())}
    for case in source_cases(runs):
        if case["source"] == LIFT:
            old = originals[case["episode"]]
            if any(case[k] != old[k] for k in ("split", "layout", "initial_q", "brick_jitter_xy", "target")):
                raise ValueError("Lift pilot versions have different scene starts")
            yield {**case, "source": EARLY_LIFT, "kind": "alternate"}


def map_episode(runs, dest, case, original=None):
    sim, ik, rig, _ = environment(len(case["objects"]))
    release_stream = "source_file" in case and case["source"] not in (LIFT, EARLY_LIFT)
    audit = {"method": "replanned"}
    if case["source"] == EARLY_LIFT and original is None:
        return {"method": "original_commands", "status": "unreproduced_stock_trajectory"}
    if release_stream or original is not None:
        path = original if original is not None else runs / case["source"] / case["split"] / case["source_file"]
        with np.load(path) as clip:
            commands, phases = clip["command"], clip["phase"]
        reset_case(sim, case)
        check, _ = replay(sim, rig, case["target"], commands, phases)
        audit["original_replay"] = check
        if case["source"] == EARLY_LIFT and check["status"] != "placed":
            return {**check, "method": "original_commands", "original_replay": check}
        if check["status"] == "placed":
            audit["method"] = "original_commands"
    if audit["method"] == "replanned":
        try:
            result, rows = run(
                sim,
                ik,
                rig,
                case.get("layout", "a"),
                initial_q=case["initial_q"],
                objects=None if case["source"] == LIFT else case["objects"],
                brick_jitter_xy=case.get("brick_jitter_xy"),
                check_placement=True,
            )
        except UnreachablePose:
            return {**audit, "status": "ik"}
        except TrackingStop:
            return {**audit, "status": "tracking_stop"}
        if result["target"] != case["target"]:
            raise ValueError(f"Target changed for scene {case['seed']}")
        audit["planning"] = result["planning"]
        if not (result["success"] and result["placement_check"]["placed"]):
            return {**audit, "status": "failed_placement", "check": result["placement_check"]}
        commands = np.asarray([row["command"] for row in rows], np.float32)
        phases = np.array([row["phase"] for row in rows])
        expected = result["final_brick_m"]
    else:
        expected = check["final_brick_m"]

    reset_case(sim, case)
    verified, arrays = replay(sim, rig, case["target"], commands, phases, capture=True)
    if verified["status"] != "placed":
        raise RuntimeError(f"RGB replay failed for scene {case['seed']}")
    np.testing.assert_allclose(verified["final_brick_m"], expected, atol=1e-4, rtol=0)
    if audit["method"] == "replanned":
        np.testing.assert_allclose(arrays["q"], [row["q_before"] for row in rows], atol=1e-4, rtol=0)
    arrays["active"] = np.vstack([np.asarray(case["initial_q"], np.float32), commands[:-1]])
    suffix = "-early" if case["source"] == EARLY_LIFT else ""
    filename = f"{case['seed']}{suffix}.npz"
    save_archive(dest / case["split"] / filename, arrays)
    return {**audit, **verified, "file": filename}


def map_job(job):
    runs, dest, case = job
    log = dest / "records" / f"{case['seed']}.json"
    if log.exists():
        r = json.loads(log.read_text())
        if any(r.get(k) != v for k, v in case.items()):
            raise ValueError(f"Resume scene differs from source {log}")
        if r["status"] != "placed" or (dest / r["split"] / r["file"]).is_file():
            return r
    r = {**case, **map_episode(runs, dest, case)}
    tmp = log.with_suffix(".tmp")
    tmp.write_text(json.dumps(r, allow_nan=False) + "\n")
    tmp.replace(log)
    return r


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--cases", type=Path, help="Replay this shard and leave manifest assembly to the caller.")
    args = parser.parse_args()
    if args.cases:
        (args.dest / "records").mkdir(parents=True, exist_ok=True)
        for case in json.loads(args.cases.read_text()):
            map_job((args.runs, args.dest, case))
        return
    cases = list(source_cases(args.runs))
    if len({r["seed"] for r in cases}) != len(cases):
        raise ValueError("Source scene IDs overlap")
    (args.dest / "records").mkdir(parents=True, exist_ok=True)
    # Give each worker a mixture of splits and scene sizes throughout collection.
    np.random.default_rng(20261218).shuffle(cases)
    jobs = [(args.runs, args.dest, c) for c in cases]
    results = []
    with ProcessPoolExecutor(args.workers) as pool:
        for r in pool.map(map_job, jobs):
            results.append(r)
            if len(results) % 20 == 0:
                print(len(results), "/", len(cases), Counter(r["status"] for r in results), flush=True)
    results.sort(key=lambda r: (r["source"], r["split"], r["seed"]))
    tmp = args.dest / "manifest.tmp"
    tmp.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    tmp.replace(args.dest / "manifest.json")
    print(Counter((r["source"], r["status"]) for r in results), flush=True)


if __name__ == "__main__":
    main()
