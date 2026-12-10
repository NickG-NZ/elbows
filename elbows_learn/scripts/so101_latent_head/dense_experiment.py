"""Single-camera, stride-one LEGO imitation with causal inputs and validation-based stopping."""

import json
from pathlib import Path

import torch
from adequacy import BASE_REVISION
from dense_data import CACHE_NAME, FULL_TRAIN, Windows
from elbows_learn.reactive.latent_head import LatentActionHead
from experiment import SEED
from lego_data import CAMERA, DATASET, REVISION, TEST, TRAIN, VALIDATION
from torch.nn import functional as F

BATCH = 64
MAX_EPOCHS = 60
PATIENCE = 8
# Label, demonstrations, robot history length, number of predicted command offsets.
RUNS = [
    ("two_ticks_90", FULL_TRAIN, 2, 1),
    ("eight_ticks_90", FULL_TRAIN, 8, 1),
    ("eight_ticks_chunk_90", FULL_TRAIN, 8, 8),
    ("two_ticks_12", TRAIN, 2, 1),
]


def motion_masks(data, arm_scale, thresholds):
    # Label diagnostic subsets using the realized next command, never as a policy input.
    previous = (data.history[:, -1, 6:11] - data.history[:, -4, 6:11]) / (3 * arm_scale)
    following = data.target[:, 0, :5] / arm_scale
    before = previous.abs().mean(-1)
    after = following.abs().mean(-1)
    low, mid, high = thresholds
    return {
        "moving": after > high,
        "onset": (before <= low) & (after > high),
        "braking": (before > high) & (after <= low),
        "reversal": (before > mid) & (after > mid) & (F.cosine_similarity(previous, following) < -0.25),
    }


def evaluate(pred, data, scale, masks):
    target = data.target[:, : pred.shape[1]]
    err = (pred - target).abs()
    first_loss = F.smooth_l1_loss(pred[:, 0] / scale, target[:, 0] / scale, reduction="none").mean(1)
    episodes = {int(e): first_loss[data.episodes == e].mean().item() for e in data.episodes.unique()}
    horizon = err.mean(0)
    if not torch.isfinite(horizon).all():
        raise FloatingPointError("nonfinite validation or test error")
    return {
        "first_loss": sum(episodes.values()) / len(episodes),
        "episode_first_loss": episodes,
        "arm_mae": horizon[:, :5].mean(1).tolist(),
        "gripper_mae": horizon[:, 5].tolist(),
        "events": {
            name: {"samples": int(mask.sum()), "arm_mae": err[mask, 0, :5].mean().item() if mask.any() else None}
            for name, mask in masks.items()
        },
    }


@torch.no_grad()
def predict(head, data, history):
    parts = []
    for ix in torch.arange(len(data.ticks), device=data.ticks.device).split(256):
        parts.append(head(*data.inputs(ix, history)).reshape(len(ix), -1, 6))
    return torch.cat(parts)


def baselines(data, scale, masks):
    latest = data.history[:, -1, 6:]
    steps = torch.arange(1, 9, device=latest.device)[:, None]
    velocities = {
        "hold": torch.zeros_like(latest),
        "seven_tick_velocity": (latest - data.history[:, 0, 6:]) / 7,
        "last_tick_velocity": latest - data.history[:, -2, 6:],
    }
    return {name: evaluate(v[:, None] * steps, data, scale, masks) for name, v in velocities.items()}


def fit_one(label, train, val, history, horizon, scale, masks, output):
    torch.manual_seed(SEED)
    robot = (train.history[:, ::7] if history == 2 else train.history).flatten(1)
    target = train.target[:, :horizon]
    scales = target.square().mean(0).sqrt().clamp_min(1e-4)
    head = LatentActionHead(robot.mean(0), robot.std(0), scales[0] if horizon == 1 else scales).cuda()
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.001, weight_decay=0.01)
    curve = []
    best_epoch, best_loss = 0, float("inf")
    for epoch in range(1, MAX_EPOCHS + 1):
        head.train()
        loss_sum = torch.zeros((), device=robot.device)
        for ix in torch.randperm(len(robot), device=robot.device).split(BATCH):
            pred = head(*train.inputs(ix, history)).reshape(len(ix), horizon, 6)
            loss = F.smooth_l1_loss(pred / scales, target[ix] / scales)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            loss_sum += loss.detach() * len(ix)
        train_loss = (loss_sum / len(robot)).item()
        val_metrics = evaluate(predict(head.eval(), val, history), val, scale, masks)
        val_loss = val_metrics["first_loss"]
        curve.append({"epoch": epoch, "train_objective": train_loss, "validation": val_metrics})
        if val_loss < best_loss:
            best_epoch, best_loss = epoch, val_loss
            torch.save(
                {
                    "label": label,
                    "history": history,
                    "horizon": horizon,
                    "epoch": epoch,
                    "seed": SEED,
                    "state_dict": {k: v.cpu() for k, v in head.state_dict().items()},
                },
                output / f"{label}.pt",
            )
        print(
            f"{label} epoch={epoch} train={train_loss:.5f} val={val_loss:.5f} "
            f"val_arm={val_metrics['arm_mae'][0]:.4f} val_gripper={val_metrics['gripper_mae'][0]:.4f} "
            f"best_epoch={best_epoch}",
            flush=True,
        )
        if epoch - best_epoch >= PATIENCE:
            break
    return curve, best_epoch


def run(source, output):
    cache = source / CACHE_NAME
    output.mkdir(parents=True, exist_ok=True)
    train, val = Windows(cache, FULL_TRAIN), Windows(cache, VALIDATION)
    scale = train.target[:, 0].square().mean(0).sqrt().clamp_min(1e-4)
    motion = (train.target[:, 0, :5] / scale[:5]).abs().mean(-1)
    thresholds = motion.quantile(torch.tensor([0.35, 0.5, 0.75], device=scale.device)).tolist()
    val_masks = motion_masks(val, scale[:5], thresholds)
    metadata = {
        "dataset": DATASET,
        "revision": REVISION,
        "encoder_revision": BASE_REVISION,
        "camera": CAMERA,
        "train_episodes": FULL_TRAIN,
        "small_train_episodes": TRAIN,
        "validation_episodes": VALIDATION,
        "test_episodes": TEST,
        "train_windows": len(train.ticks),
        "validation_windows": len(val.ticks),
        "stride": 1,
        "visual_ticks": [-7, 0],
        "targets": "issued command at t+k minus issued command at t",
        "seed": SEED,
        "batch": BATCH,
        "max_epochs": MAX_EPOCHS,
        "patience": PATIENCE,
        "optimizer": "AdamW(lr=0.001, weight_decay=0.01)",
        "selection": "episode-mean validation Huber at t+1",
        "motion_thresholds": thresholds,
        "first_delta_scale": scale.tolist(),
    }
    report = {"metadata": metadata, "models": {}, "validation_baselines": baselines(val, scale, val_masks)}
    print(
        f"Training on {len(train.ticks)} windows from {len(FULL_TRAIN)} episodes. "
        f"Validation on {len(val.ticks)} windows. Velocity validation arm MAE "
        f"{report['validation_baselines']['seven_tick_velocity']['arm_mae'][0]:.4f}",
        flush=True,
    )
    curves = {}
    for label, episodes, history, horizon in RUNS:
        training = train if episodes == FULL_TRAIN else Windows(cache, episodes)
        curve, best = fit_one(label, training, val, history, horizon, scale, val_masks, output)
        curves[label] = curve
        report["models"][label] = {
            "selected_epoch": best,
            "last_epoch": len(curve),
            "train_windows": len(training.ticks),
            "history": history,
            "horizon": horizon,
            "validation": curve[best - 1]["validation"],
        }
    # Test commands first enter evaluation after the four checkpoints have been selected.
    test = Windows(cache, TEST)
    metadata["test_windows"] = len(test.ticks)
    test_masks = motion_masks(test, scale[:5], thresholds)
    report["test_baselines"] = baselines(test, scale, test_masks)
    for label, _, history, _ in RUNS:
        state = torch.load(output / f"{label}.pt", map_location="cuda", weights_only=True)["state_dict"]
        head = LatentActionHead(*(state[k] for k in ("robot_mean", "robot_scale", "delta_scale"))).cuda().eval()
        head.load_state_dict(state)
        report["models"][label]["test"] = evaluate(predict(head, test, history), test, scale, test_masks)
    for name, obj in (("metrics", report), ("curves", curves)):
        (output / f"{name}.json").write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    import sys

    run(Path(sys.argv[1]), Path(sys.argv[2]))
