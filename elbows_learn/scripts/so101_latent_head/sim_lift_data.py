"""Generate camera/command pairs from the scripted SO-101 in the pickup evaluation scene."""

import argparse
import json
import tempfile
import tomllib
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from placement import LIFT_HEIGHT_M
from rollout import FPS, pickup_scene
from scripted_expert import SETUP, STARTS, ArmIK, run

from elbows_sim import make_sim

# Split by entire episodes. Both start families occur in each partition.
SPLITS = {"train": (16, 5101), "validation": (4, 5102), "test": (6, 5103)}


def cases():
    for split, (count, seed) in SPLITS.items():
        rng = np.random.default_rng(seed)
        for i in range(count):
            layout = "ab"[i % 2]
            q = np.array(STARTS[layout])
            q[[0, 3, 4]] += np.deg2rad(rng.uniform(-3, 3, size=3))
            yield {
                "episode": f"{split}-{i:02d}",
                "split": split,
                "layout": layout,
                "initial_q": q.tolist(),
                "brick_jitter_xy": rng.uniform(-0.005, 0.005, size=2).tolist(),
            }


def lift_score(positions, tips, initial_z):
    """Count consecutive ticks high enough off the table and close enough to be carried."""
    rise = positions[:, 2] - initial_z
    near = np.linalg.norm(positions - tips, axis=1) < 0.020
    run_length = longest = 0
    for held in near & (rise > LIFT_HEIGHT_M):
        run_length = run_length + 1 if held else 0
        longest = max(longest, run_length)
    return {"lifted": longest >= 3, "peak_mm": float(rise.max() * 1000), "longest_held_ticks": longest}


class Frames(list):
    append_data = list.append


def generate(output: Path, with_images: bool):
    rig = tomllib.loads(SETUP.read_text())["robotd"]
    output.mkdir(parents=True, exist_ok=False)
    manifest = []
    with tempfile.TemporaryDirectory() as tmp:
        scene = pickup_scene(Path(tmp), rig["joints"])
        planner = make_sim("mujoco", replace(scene, frames=(*scene.frames, "base_link")), num_envs=1)
        sim = make_sim("mujoco", scene, num_envs=1)
        try:
            ik = ArmIK(planner, rig)
            for case in cases():
                frames = Frames() if with_images else None
                result, rows = run(
                    sim,
                    ik,
                    rig,
                    case["layout"],
                    frames,
                    initial_q=case["initial_q"],
                    brick_jitter_xy=case["brick_jitter_xy"],
                    check_placement=True,
                )
                target = result["target"]
                end = next(i for i, r in enumerate(rows) if r["phase"] == "open")
                positions = np.array([r["bricks"][target] for r in rows[:end]])
                tips = np.array([r["tip"] for r in rows[:end]])
                score = lift_score(positions, tips, positions[0, 2])
                states = np.array([r["q_before"] for r in rows[:end]], dtype=np.float32)
                commands = np.array([r["command"] for r in rows[:end]], dtype=np.float32)
                record = {**case, "target": target, "fps": FPS, "ticks": end, "placement": result["success"], **score}
                record["placement_check"] = result["placement_check"]
                if frames is not None and len(frames) != len(rows):
                    raise ValueError("Frame/command count mismatch")
                if with_images:
                    # rgb[t], q[t] and active[t] all precede command[t]. Object coordinates are scoring labels.
                    np.savez_compressed(
                        output / f"{case['episode']}.npz",
                        rgb=np.stack(frames[:end]),
                        q=states,
                        active=np.vstack([case["initial_q"], commands[:-1]]).astype(np.float32),
                        command=commands,
                        actuator_target=sim.target_of(sim.action_of(torch.from_numpy(commands))).numpy(),
                        phase=np.array([r["phase"] for r in rows[:end]]),
                        brick=positions,
                        tip=tips,
                    )
                manifest.append(record)
                print(record["episode"], score, flush=True)
        finally:
            sim.close()
            planner.close()
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--geometry-only", action="store_true", help="Verify the expert and splits without rendering")
    args = parser.parse_args()
    generate(args.output, not args.geometry_only)
