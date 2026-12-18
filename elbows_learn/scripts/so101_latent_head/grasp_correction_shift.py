"""Move the selected brick after the initial mask and test sensitivity to online visual feedback."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from grasp_correction import IDS, difference, request, start_pose, starts, target_pose, wrap_axis
from grasp_correction_eval import Driver, learned_delta, rollout
from grasp_correction_train import VisualFeatures, load_heads
from varied_pickup import environment


@torch.inference_mode()
def evaluate(data, root):
    encoder = VisualFeatures(root / "backbone").cuda().eval()
    heads = load_heads(root, "cuda")
    sim, ik, rig, _ = environment(2)
    rows = [r for r in json.loads((data / "manifest.json").read_text()) if r["split"] == "test"]
    results = []
    for i, row in enumerate(rows):
        target = row["target"]
        cue = request(sim, row)
        arm = next(starts(sim, ik, row, 1))
        rng = np.random.default_rng(8000 + i)
        direction = rng.uniform(-np.pi, np.pi)
        translation = 0.015 * np.array([np.cos(direction), np.sin(direction)])
        rotation = np.deg2rad(20 if i % 2 == 0 else -20)
        for mode in ("hold", "oracle", *heads):
            start_pose(sim, row, arm)
            goal = target_pose(sim, target)
            pred_before = learned_delta(sim, cue, encoder, heads[mode]) if mode in heads else None
            state = sim.body_state(target).clone()
            state[0, :2] += torch.tensor(translation, dtype=state.dtype)
            # Left-multiply the body's quaternion by the imposed world-Z rotation.
            w, x, y, z = state[0, 3:7].tolist()
            c, s = np.cos(rotation / 2), np.sin(rotation / 2)
            state[0, 3:7] = torch.tensor(
                [c * w - s * z, c * x - s * y, c * y + s * x, c * z + s * w], dtype=state.dtype
            )
            state[0, 7:] = 0
            sim.set_body_state(target, IDS, state)
            expected = difference(target_pose(sim, target), goal)
            response = None
            if mode in heads:
                predicted = difference(learned_delta(sim, cue, encoder, heads[mode]), pred_before)
                response = {
                    "xy_gain": float(np.dot(predicted[:2], expected[:2]) / np.dot(expected[:2], expected[:2])),
                    "yaw_gain": float(predicted[3] / expected[3]),
                    "change_error_xy_mm": float(1000 * np.linalg.norm(predicted[:2] - expected[:2])),
                    "change_error_yaw_deg": float(abs(np.rad2deg(wrap_axis(predicted[3] - expected[3])))),
                }
            record = rollout(sim, ik, rig, row, None, cue, mode, encoder, heads.get(mode), driver=Driver(sim, rig))
            results.append(
                dict(
                    seed=row["seed"],
                    target=target,
                    mode=mode,
                    expected_change=expected.tolist(),
                    response=response,
                    **record,
                )
            )
        print(f"Scored moved target {i + 1}/{len(rows)}", flush=True)
    (root / "shifted.json").write_text(json.dumps(results, allow_nan=False) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("root", type=Path)
    a = p.parse_args()
    evaluate(a.data, a.root)
