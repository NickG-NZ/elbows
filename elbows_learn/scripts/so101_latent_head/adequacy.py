"""Measure epoch 35 against validation-selected checkpoints with the pilot optimizer and episode split."""

import json
import sys
from functools import partial
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

import torch
from elbows_learn.reactive.latent_head import LatentActionHead
from experiment import EPOCHS, MODEL, REVISION, STRIDE, collect, fit, score
from lego_data import CAMERA, DATASET, GOAL, JOINTS, TEST, TRAIN, VALIDATION
from lego_data import REVISION as DATA_REVISION
from torch.nn import functional as F

MAX_EPOCHS = 200
SEEDS = (42, 43, 44)
VARIANTS = ("observed_only", "future_readout")
BASE_REVISION = "62878e2925e59b7a89ec14463ce89932624c490d"


def episode_weights(data):
    ep = data["episode"]
    mask = ep.unique(sorted=True)[:, None] == ep
    return mask.float() / mask.sum(1, keepdim=True)


def predict(head, data, variant):
    future = data["future"].float() if variant == "future_readout" else None
    return head(data["past"].float(), data["robot"], future)


def metrics(predicted, data, weights, scale):
    target = data["delta"]
    losses = F.smooth_l1_loss(predicted / scale, target / scale, reduction="none").mean(1)
    per_episode = weights @ losses
    error = (predicted - target).abs()
    values = torch.cat((per_episode.mean()[None], error[:, :5].mean()[None], error[:, 5].mean()[None], per_episode))
    if not values.isfinite().all():
        raise FloatingPointError("nonfinite learning curve")
    loss, arm, gripper, *by_episode = values.tolist()
    return {"loss": loss, "arm_mae": arm, "gripper_mae": gripper, "episode_loss": by_episode}


@torch.no_grad()
def record_epoch(epoch, head, *, train, validation, train_weights, val_weights, variant, directory, curve):
    row = {
        "epoch": epoch,
        "train": metrics(predict(head, train, variant), train, train_weights, head.delta_scale),
        "validation": metrics(predict(head, validation, variant), validation, val_weights, head.delta_scale),
    }
    curve.append(row)
    torch.save(head.state_dict(), directory / f"{epoch}.pt")


def choose_epoch(curves):
    # Equal weight for each training seed and each validation demonstration; break ties toward the earlier epoch.
    return min(range(len(curves[0])), key=lambda i: mean(c[i]["validation"]["loss"] for c in curves)) + 1


def run(source, output):
    from flux_action.models.video_vae import load_video_vae
    from huggingface_hub import hf_hub_download

    if len({*TRAIN, *VALIDATION, *TEST}) != len(TRAIN) + len(VALIDATION) + len(TEST):
        raise ValueError("training, validation, and test episodes must be disjoint")
    encoder = hf_hub_download(
        "black-forest-labs/flux-3-action-base", "video_vae.safetensors", revision=BASE_REVISION, local_files_only=True
    )
    vae = load_video_vae(encoder, device="cuda")
    train = collect(vae, source, TRAIN)
    validation = collect(vae, source, VALIDATION)
    train_weights, val_weights = episode_weights(train), episode_weights(validation)
    scale = train["delta"].square().mean(0).sqrt().clamp_min(1e-4)
    movement_threshold = (train["delta"][:, :5] / scale[:5]).abs().mean(1).quantile(0.75)
    metadata = {
        "dataset": DATASET,
        "dataset_revision": DATA_REVISION,
        "camera": CAMERA,
        "goal": GOAL,
        "model": MODEL,
        "model_revision": REVISION,
        "encoder_revision": BASE_REVISION,
        "joint_order": JOINTS,
        "train_episodes": TRAIN,
        "validation_episodes": VALIDATION,
        "test_episodes": TEST,
        "observation_ticks": [-7, 0],
        "recorded_future_ticks": list(range(1, 10)),
        "command_tick": 1,
        "stride": STRIDE,
        "train_windows": len(train["delta"]),
        "validation_windows": len(validation["delta"]),
        "seeds": SEEDS,
        "max_epochs": MAX_EPOCHS,
        "reference_epoch": EPOCHS,
        "selection": "Minimum validation Huber averaged equally across episodes and seeds, one epoch per variant",
    }
    output.mkdir(parents=True, exist_ok=True)
    curves, selected = {}, {}
    with TemporaryDirectory() as tmp:
        for variant in VARIANTS:
            curves[variant] = {}
            for seed in SEEDS:
                directory = Path(tmp) / variant / str(seed)
                directory.mkdir(parents=True)
                curve = []
                fit(
                    train,
                    variant == "future_readout",
                    epochs=MAX_EPOCHS,
                    seed=seed,
                    after_epoch=partial(
                        record_epoch,
                        train=train,
                        validation=validation,
                        train_weights=train_weights,
                        val_weights=val_weights,
                        variant=variant,
                        directory=directory,
                        curve=curve,
                    ),
                )
                curves[variant][seed] = curve
                print(f"Completed {variant}, seed {seed}, {len(curve)} epochs", flush=True)
            selected[variant] = choose_epoch(list(curves[variant].values()))
        print(f"Validation-selected epochs: {selected}", flush=True)
        # Only now encode or score the original test episodes. No test metric selects an epoch.
        test = collect(vae, source, TEST)
        metadata["test_windows"] = len(test["delta"])
        test_weights = episode_weights(test)
        moving = (test["delta"][:, :5] / scale[:5]).abs().mean(1) > movement_threshold
        report = {"metadata": metadata, "selected_epochs": selected, "test": {}, "baselines": {}}

        def test_scores(prediction):
            return {**score(prediction, test["delta"], moving), **metrics(prediction, test, test_weights, scale)}

        report["baselines"]["hold"] = test_scores(torch.zeros_like(test["delta"]))
        robot = test["robot"]
        report["baselines"]["constant_velocity"] = test_scores((robot[:, 18:24] - robot[:, 6:12]) / 7)
        with torch.no_grad():
            for variant in VARIANTS:
                report["test"][variant] = {}
                for seed in SEEDS:
                    head = LatentActionHead(train["robot"].mean(0), train["robot"].std(0), scale).cuda().eval()
                    by_epoch = {}
                    for epoch in sorted({EPOCHS, selected[variant], MAX_EPOCHS}):
                        state = torch.load(Path(tmp) / variant / str(seed) / f"{epoch}.pt", weights_only=True)
                        head.load_state_dict(state)
                        by_epoch[epoch] = test_scores(predict(head, test, variant))
                        if epoch == selected[variant]:
                            ckpt = {
                                "metadata": {**metadata, "epochs": epoch, "seed": seed},
                                "variant": variant,
                                "state_dict": {k: v.cpu() for k, v in state.items()},
                            }
                            torch.save(ckpt, output / f"{variant}-seed{seed}.pt")
                    report["test"][variant][seed] = by_epoch
    (output / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    (output / "curves.json").write_text(json.dumps(curves, allow_nan=False) + "\n")


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]))
