"""Frozen FLUX features, a recorded-future upper-bound probe, and a causal policy baseline."""

import json
from collections.abc import Callable
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from elbows_learn.deploy.flux.client import MODEL, REVISION
from elbows_learn.reactive.latent_head import LatentActionHead
from lego_data import CAMERA, DATASET, GOAL, JOINTS, TEST, TRAIN
from lego_data import REVISION as DATA_REVISION
from torch import Tensor
from torch.nn import functional as F

# Stable, dataset-native calibration published in the pinned FLUX community corpus.
# Used only by the released FLUX planner. The two new heads fit scales on TRAIN.
LEGO_CALIBRATION = {
    "state": {
        "q01": [-29.560261, -98.388466, -32.302254, 14.575721, -38.77216, 1.10175],
        "q99": [70.195442, 38.846481, 99.381355, 87.576126, 84.224663, 47.893715],
    },
    "action": {
        "q01": [-3.050288, -3.353394, -3.556772, -2.665558, -2.100122, 0.0],
        "q99": [2.96785, 3.00946, 3.830372, 3.331944, 2.148962, 48.162109],
    },
}
STRIDE = 8
EPOCHS = 35
SEED = 42


def canvas(rgb: Tensor) -> Tensor:
    """Scene camera in the left tile. The absent wrist camera gets FLUX's gray fill."""
    scene = rgb.to(device="cuda", dtype=torch.bfloat16).movedim(-1, -3)
    return torch.cat([scene, torch.full_like(scene, 128)], dim=-1).div_(127.5).sub_(1)


@torch.inference_mode()
def extract_episode(vae, file: Path):
    with np.load(file) as data:
        image, state, command = [torch.from_numpy(data[key]) for key in ("rgb", "state", "action")]
    anchors = torch.arange(7, len(state) - 9, STRIDE)
    robot = torch.cat((state[anchors - 7], command[anchors - 7], state[anchors], command[anchors]), dim=1)
    observed_maps, future_maps = [], []
    for ticks in anchors.split(2):
        times = ticks[:, None] + torch.tensor([-7, 0])
        observed = canvas(image[times.flatten()])
        future = canvas(image[ticks[:, None] + torch.arange(1, 10)]).transpose(1, 2).contiguous()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            past = vae.encode_frame(observed)[:, :, 0, :, :8]
            plan = vae.encode_task(future).transpose(1, 2)[:, :, :, :, :8]
        assert plan.shape[1:] == (3, 96, 8, 8) and past.shape[1:] == (96, 8, 8)
        observed_maps.append(past.reshape(len(ticks), 2, 96, 8, 8).cpu())
        future_maps.append(plan.cpu())
    return {
        "past": torch.cat(observed_maps),
        "future": torch.cat(future_maps),
        "robot": robot,
        "delta": command[anchors + 1] - command[anchors],
        "tick": anchors,
        "episode": torch.full_like(anchors, int(file.stem)),
    }


def collect(vae, source: Path, episodes):
    parts = []
    for episode in episodes:
        part = extract_episode(vae, source / f"{episode}.npz")
        parts.append(part)
        print(f"Encoded episode {episode}: {len(part['tick'])} windows", flush=True)
    return {key: torch.cat([p[key] for p in parts]).cuda() for key in parts[0]}


def fit(
    train: dict,
    with_future: bool,
    *,
    epochs: int = EPOCHS,
    seed: int = SEED,
    after_epoch: Callable[[int, LatentActionHead], None] | None = None,
):
    torch.manual_seed(seed)
    robot, delta = train["robot"], train["delta"]
    head = LatentActionHead(robot.mean(0), robot.std(0), delta.square().mean(0).sqrt()).cuda()
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.001, weight_decay=0.01)
    for epoch in range(1, epochs + 1):
        head.train()
        for ix in torch.randperm(len(robot), device=robot.device).split(64):
            plan = train["future"][ix].float() if with_future else None
            prediction = head(train["past"][ix].float(), robot[ix], plan)
            loss = F.smooth_l1_loss(prediction / head.delta_scale, delta[ix] / head.delta_scale)
            if not torch.isfinite(loss):
                raise FloatingPointError("nonfinite action loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        if after_epoch is not None:
            after_epoch(epoch, head.eval())
    return head.eval()


def score(prediction, target, moving):
    error = (prediction - target).abs()
    if not torch.isfinite(error).all():
        raise FloatingPointError("nonfinite evaluation")
    per_joint = error.mean(0)
    return {
        "samples": len(target),
        "arm_mae": per_joint[:5].mean().item(),
        "gripper_mae": per_joint[5].item(),
        "per_joint_mae": per_joint.tolist(),
        "moving_samples": int(moving.sum()),
        "moving_arm_mae": error[moving, :5].mean().item() if moving.any() else None,
        "moving_gripper_mae": error[moving, 5].mean().item() if moving.any() else None,
    }


@torch.no_grad()
def causal_probe(policy, source, test):
    """Generate fresh forecasts from observed ticks only; keep native commands as a comparator."""
    from flux_action.inference import sampling

    indices, maps, commands = [], [], []
    solver_name = "cosmos_unipc_order2" if policy.config.sampler == "cosmos_unipc" else "euler"
    solver = getattr(sampling, solver_name)
    captured = []

    def capture(*args, **kwargs):
        streams = solver(*args, **kwargs)
        captured.append(streams["x_video"])
        return streams

    for ep in TEST:
        rows = torch.where(test["episode"] == ep)[0]
        ix = rows[torch.linspace(0, len(rows) - 1, steps=4).round().long()]
        with np.load(source / f"{ep}.npz") as data:
            images, state, action = [torch.from_numpy(data[k]) for k in ("rgb", "state", "action")]
        for row in ix.tolist():
            t = int(test["tick"][row])
            history = slice(t - 7, t + 1)
            scene = images[history].permute(0, 3, 1, 2)[None].cuda()
            batch = {
                "task": [GOAL],
                "images.scene": scene,
                "images.wrist": torch.full_like(scene, 128),
                "state": state[history][None].cuda(),
                "command_history": action[history][None].cuda(),
            }
            captured.clear()
            policy.reset()
            with patch.object(sampling, solver_name, capture):
                absolute = policy.predict_action_chunk(batch)
            (tokens,) = captured
            h, w = policy.config.latent_hw
            latent = tokens.reshape(-1, h, w, 96).permute(0, 3, 1, 2)
            maps.append(latent[:3, :, :, :8].float())
            commands.append(absolute[0, 0].float() - batch["command_history"][0, -1])
            indices.append(row)
    return torch.tensor(indices, device="cuda"), torch.stack(maps), torch.stack(commands)


def run(source: Path, output: Path):
    from flux_action.inference.so101 import load_policy

    output.mkdir(parents=True, exist_ok=True)
    policy = load_policy(MODEL, revision=REVISION).to("cuda")
    policy.config.state_normalization = LEGO_CALIBRATION["state"]
    policy.config.action_normalization = LEGO_CALIBRATION["action"]
    train = collect(policy.video_vae, source, TRAIN)
    test = collect(policy.video_vae, source, TEST)
    baseline = fit(train, with_future=False)
    readout = fit(train, with_future=True)
    metadata = {
        "dataset": DATASET,
        "dataset_revision": DATA_REVISION,
        "camera": CAMERA,
        "goal": GOAL,
        "model": MODEL,
        "model_revision": REVISION,
        "joint_order": JOINTS,
        "train_episodes": TRAIN,
        "test_episodes": TEST,
        "observation_ticks": [-7, 0],
        "recorded_future_ticks": list(range(1, 10)),
        "command_tick": 1,
        "stride": STRIDE,
        "seed": SEED,
        "epochs": EPOCHS,
        "train_windows": len(train["delta"]),
        "test_windows": len(test["delta"]),
    }
    for name, head in [("observed_only", baseline), ("future_readout", readout)]:
        torch.save({"metadata": metadata, "variant": name, "state_dict": head.state_dict()}, output / f"{name}.pt")
    with torch.no_grad():
        target = test["delta"]

        def arm_motion(delta):
            return (delta[:, :5] / baseline.delta_scale[:5]).abs().mean(1)

        threshold = arm_motion(train["delta"]).quantile(0.75)
        moving = arm_motion(target) > threshold
        predictions = {
            "hold": torch.zeros_like(target),
            "constant_velocity": (test["robot"][:, 18:24] - test["robot"][:, 6:12]) / 7,
            "observed_only": baseline(test["past"].float(), test["robot"]),
            "recorded_future": readout(test["past"].float(), test["robot"], test["future"].float()),
        }
        results = {
            "metadata": metadata,
            "movement_threshold": threshold.item(),
            "held_out": {key: score(v, target, moving) for key, v in predictions.items()},
        }
        (output / "metrics.json").write_text(json.dumps(results, indent=2))
        indices, generated, native = causal_probe(policy, source, test)
        fair = {name: pred[indices] for name, pred in predictions.items()}
        fair["generated_future"] = readout(test["past"][indices].float(), test["robot"][indices], generated)
        fair["native_flux"] = native
        results["matched_forecast_windows"] = {k: score(v, target[indices], moving[indices]) for k, v in fair.items()}
        results["forecast_episode_ticks"] = torch.stack([test["episode"][indices], test["tick"][indices]], 1).tolist()
        (output / "metrics.json").write_text(json.dumps(results, indent=2))
    return results


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.source, args.output)
