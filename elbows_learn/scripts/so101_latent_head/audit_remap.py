"""Validate every transferred archive and assemble the ordinary and learner-handoff manifests."""

import hashlib
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import numpy as np
from elbows_sim.robots.so101.robot import WRIST_CAMERA
from placement_replay import HEIGHT, WIDTH
from remap_pickup import DAGGER, EARLY_LIFT, LIFT, PRODUCTION, early_lift_cases, source_cases
from rollout import FPS


def audit_record(root, runs, record):
    if record["status"] != "placed":
        if "file" in record:
            raise ValueError("Rejected placement carries training data")
        return
    if not record["check"]["placed"]:
        raise ValueError("Missing verified placement")
    path = root / record["split"] / record["file"]
    with np.load(path) as data:
        n = record["ticks"]
        for camera in ("rgb", "rgb_wrist"):
            frames = data[camera]
            if frames.shape != (n, HEIGHT, WIDTH, 3) or frames.dtype != np.uint8:
                raise ValueError(f"Invalid camera stream in {path}")
            if frames[0].max() == frames[0].min() or np.array_equal(frames[0], frames[-1]):
                raise ValueError(f"Blank or static {camera} in {path}")
            if camera == "rgb":
                first_front = frames[0].copy()
        if np.array_equal(first_front, frames[0]):
            raise ValueError(f"Camera views coincide in {path}")
        q, cmd, active, phases = (data[k] for k in ("q", "command", "active", "phase"))
        if any(x.shape != (n, 6) or not np.isfinite(x).all() for x in (q, cmd, active)):
            raise ValueError(f"Invalid robot samples in {path}")
        np.testing.assert_array_equal(active[1:], cmd[:-1])
        np.testing.assert_array_equal(active[0], np.asarray(record["initial_q"], np.float32))
        if record["method"] == "original_commands" and "source_file" in record:
            source = runs / record["source"]
            if record["source"] not in (LIFT, EARLY_LIFT):
                source = source / record["split"]
            with np.load(source / record["source_file"]) as old:
                archived = old["command"]
                np.testing.assert_allclose(
                    cmd[: len(archived)], archived, atol=1e-4 if record["source"] in (LIFT, EARLY_LIFT) else 0, rtol=0
                )
                np.testing.assert_array_equal(phases[: len(archived)], old["phase"])
        start = record.get("expert_start_tick", 0)
        if (
            phases.shape != (n,)
            or not 0 <= start < n
            or "open" not in phases[start:]
            or "withdraw" not in phases[start:]
        ):
            raise ValueError(f"Incomplete placement in {path}")
        if not np.array_equal(phases == "learner", np.arange(n) < start):
            raise ValueError(f"Incorrect expert supervision boundary in {path}")
    record["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()


def finalize(root, runs=Path("runs")):
    cases = list(source_cases(runs))
    training_parents = {r["seed"] for r in cases if r["source"] == PRODUCTION and r["split"] == "train"}
    if any(r["parent_seed"] not in training_parents or r["split"] != "train" for r in cases if r["source"] == DAGGER):
        raise ValueError("DAgger parent crosses a held-out split")
    manifests = {}
    summary = {
        "fps": FPS,
        "width": WIDTH,
        "height": HEIGHT,
        "gripper": "SO-101 XLeRobot soft-fin",
        "cameras": {"rgb": "front", "rgb_wrist": asdict(WRIST_CAMERA)},
        "observation_time": "front, wrist, measured joints and active command sampled before the issued command",
    }
    for group, directory, filename in [
        ("ordinary", "records", "manifest.json"),
        ("recovery", "recovery-records", "recovery-manifest.json"),
        ("alternate", "alternate-records", "alternate-manifest.json"),
    ]:
        expected = {r["seed"]: r for r in cases if group == "ordinary" or r["source"] == DAGGER}
        if group == "alternate":
            expected = {r["seed"]: r for r in early_lift_cases(runs)}
        rows = [json.loads(p.read_text()) for p in (root / directory).glob("*.json")]
        if len(rows) != len(expected) or {r["seed"] for r in rows} != expected.keys():
            raise ValueError(f"Incomplete {group} source coverage")
        for r in rows:
            if any(r.get(k) != v for k, v in expected[r["seed"]].items()):
                raise ValueError(f"Source scene or split changed for {r['seed']}")
            audit_record(root, runs, r)
        rows.sort(key=lambda r: (r["source"], r["split"], r["seed"]))
        placed = [r for r in rows if r["status"] == "placed"]
        train_placed = [r for r in placed if r["split"] == "train"]
        summary[group] = {
            "attempts": len(rows),
            "status": dict(Counter(r["status"] for r in rows)),
            "max_sampled_table_penetration_mm": max(
                (max(0, -r["min_table_clearance_m"] * 1000) for r in placed), default=None
            ),
            "accepted_method": dict(Counter(r["method"] for r in placed)),
            "train_placements_within_penetration_limit_mm": {
                str(mm): sum(r["min_table_clearance_m"] * 1000 >= -mm for r in train_placed) for mm in (1, 3, 5)
            },
            "placed_by_split": dict(Counter(r["split"] for r in placed)),
            "frames_by_split": {
                s: sum(r["ticks"] for r in placed if r["split"] == s) for s in ("train", "validation", "test")
            },
            "expert_ticks": sum(r["ticks"] - r.get("expert_start_tick", 0) for r in placed),
            "sources": {
                src: dict(Counter(r["status"] for r in rows if r["source"] == src))
                for src in sorted({r["source"] for r in rows})
            },
        }
        manifests[filename] = rows
    manifests["summary.json"] = summary
    for name, data in manifests.items():
        tmp = root / (name + ".tmp")
        tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
        tmp.replace(root / name)
    return summary
