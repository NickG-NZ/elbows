"""Post-hoc per-joint motion diagnostics using the selected causal checkpoints."""

import argparse
import json
from pathlib import Path

import torch
from dense_data import Windows
from dense_experiment import predict
from elbows_learn.reactive.latent_head import LatentActionHead


def summarize(pred, target, masks, episodes):
    error = (pred - target).abs()
    result = {}
    for name, mask in masks.items():
        episode_errors = {}
        for ep in episodes.unique():
            selected = mask & (episodes == ep)[:, None]
            if selected.any():
                episode_errors[int(ep)] = error[selected].mean().item()
        result[name] = {
            "joint_ticks": int(mask.sum()),
            "distinct_ticks": int(mask.any(1).sum()),
            "mae": error[mask].mean().item() if mask.any() else None,
            "episode_mae": episode_errors,
        }
    return result


def run(directory, cache):
    report = json.loads((directory / "metrics.json").read_text())
    meta = report["metadata"]
    data = Windows(cache, meta["test_episodes"], device="cpu")
    # Each side spans 100 ms. Per-arm-joint RMS scales come from the 90 training demonstrations.
    scale = torch.tensor(meta["first_delta_scale"][:5])
    commands = data.history[:, :, 6:11]
    before = (commands[:, -1] - commands[:, -4]) / (3 * scale)
    after = data.target[:, 2, :5] / (3 * scale)
    quiet, active = 0.05, 0.15
    masks = {
        "onset": (before.abs() <= quiet) & (after.abs() >= active),
        "braking": (before.abs() >= active) & (after.abs() <= quiet),
        "reversal": (before.abs() >= active) & (after.abs() >= active) & (before * after < 0),
    }
    predictions = {
        "hold": torch.zeros_like(commands[:, -1]),
        "seven_tick_velocity": (commands[:, -1] - commands[:, 0]) / 7,
        "last_tick_velocity": commands[:, -1] - commands[:, -2],
    }
    for name, model in report["models"].items():
        checkpoint = torch.load(directory / f"{name}.pt", map_location="cpu", weights_only=True)
        state = checkpoint["state_dict"]
        head = LatentActionHead(*(state[k] for k in ("robot_mean", "robot_scale", "delta_scale"))).eval()
        head.load_state_dict(state)
        pred = predict(head, data, model["history"])
        arm_error = (pred[:, 0, :5] - data.target[:, 0, :5]).abs().mean().item()
        if abs(arm_error - model["test"]["arm_mae"][0]) > 1e-4:
            raise ValueError(f"Test predictions disagree with the training report for {name}")
        predictions[name] = pred[:, 0, :5]
    out = {
        "description": "Post-hoc joint-level categories. Compare three-tick mean velocities before and after t, "
        "in units of training RMS one-tick command change. Score absolute command error at t+1 for the tagged joint.",
        "quiet_max": quiet,
        "active_min": active,
        "test_episodes": meta["test_episodes"],
        "metrics": {k: summarize(v, data.target[:, 0, :5], masks, data.episodes) for k, v in predictions.items()},
    }
    (directory / "joint-events.json").write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("cache", type=Path)
    args = parser.parse_args()
    run(args.directory, args.cache)
