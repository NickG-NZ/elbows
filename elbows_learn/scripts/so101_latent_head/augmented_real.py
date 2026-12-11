"""Match the public-data head experiment with temporally consistent camera augmentation."""

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from adequacy import BASE_REVISION
from dense_data import CACHE_NAME, FULL_TRAIN, Windows
from dense_experiment import evaluate, fit_one, motion_masks, predict
from elbows_learn.reactive.latent_head import LatentActionHead
from experiment import SEED, canvas
from lego_data import TEST, VALIDATION
from torch.nn import functional as F


def transform(rgb, rng):
    """One crop and one photometric transform for the full 30 Hz episode."""
    size = rgb.shape[1]
    side = round(size / rng.uniform(1.0, 1.16))
    top, left = rng.integers(0, size - side + 1, 2)
    x = rgb[:, top : top + side, left : left + side].permute(0, 3, 1, 2).float() / 255
    x = F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False, antialias=True)
    gain = torch.tensor(rng.uniform(0.9, 1.1, 3), dtype=x.dtype, device=x.device).view(1, 3, 1, 1)
    x = gain * rng.uniform(0.78, 1.2) * x.pow(rng.uniform(0.85, 1.18))
    return x.mul(255).round().clamp(0, 255).byte().permute(0, 2, 3, 1)


@torch.inference_mode()
def encode_variants(source, episodes=FULL_TRAIN, views=(1, 2)):
    from flux_action.models.video_vae import load_video_vae
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(
        "black-forest-labs/flux-3-action-base", "video_vae.safetensors", revision=BASE_REVISION, local_files_only=True
    )
    vae = load_video_vae(path, device="cuda")
    for view in views:
        directory = source / (f"{CACHE_NAME}-photo-crop-v1-{view}" if view else CACHE_NAME)
        directory.mkdir(exist_ok=True)
        for i, ep in enumerate(episodes):
            dest = directory / f"{ep}.pt"
            if dest.exists():
                continue
            with np.load(source / f"{ep}.npz") as record:
                frames = torch.from_numpy(record["rgb"]).cuda()
                if not view:
                    robot = torch.from_numpy(np.concatenate((record["state"], record["action"]), axis=1)).float()
            seed = [SEED, view, ep]
            features = []
            for part in frames.split(16):
                # Reinitializing from the episode seed gives identical settings across encoder batches.
                batch = transform(part, np.random.default_rng(seed)) if view else part
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    features.append(vae.encode_frame(canvas(batch))[:, :, 0, :, :8].contiguous().cpu())
            maps = torch.cat(features)
            torch.save(maps if view else {"maps": maps, "robot": robot}, dest.with_suffix(".partial"))
            dest.with_suffix(".partial").replace(dest)
            if i % 15 == 0:
                print(f"encoded training camera variant {view}, episode {ep}", flush=True)


class MixedViews(Windows):
    def __init__(self, source, episodes):
        super().__init__(source / CACHE_NAME, episodes)
        variants = [self.maps]
        for view in (1, 2):
            cache = source / f"{CACHE_NAME}-photo-crop-v1-{view}"
            maps = torch.cat([torch.load(cache / f"{ep}.pt", weights_only=True) for ep in episodes]).to(
                self.maps.device
            )
            if maps.shape != self.maps.shape:
                raise ValueError("Augmented camera timeline differs from the source")
            variants.append(maps)
        self.views = torch.stack(variants)

    def inputs(self, indices, history):
        t = self.ticks[indices]
        view = torch.randint(len(self.views), (len(t),), device=t.device)
        images = torch.stack((self.views[view, t - 7], self.views[view, t]), 1).float()
        return images, self.history[indices].flatten(1)


def run(source, output, episodes=FULL_TRAIN):
    output.mkdir(parents=True, exist_ok=True)
    train = MixedViews(source, episodes)
    val = Windows(source / CACHE_NAME, VALIDATION)
    scale = train.target[:, 0].square().mean(0).sqrt().clamp_min(1e-4)
    motion = (train.target[:, 0, :5] / scale[:5]).abs().mean(-1)
    thresholds = motion.quantile(torch.tensor([0.35, 0.5, 0.75], device=scale.device)).tolist()
    label = "eight_ticks_90"  # The original runtime loads this history and output schema.
    curve, best = fit_one(label, train, val, 8, 1, scale, motion_masks(val, scale[:5], thresholds), output)
    model = torch.load(output / f"{label}.pt", weights_only=True, map_location="cuda")
    state = model["state_dict"]
    net = LatentActionHead(*(state[k] for k in ("robot_mean", "robot_scale", "delta_scale"))).cuda().eval()
    net.load_state_dict(state)
    test = Windows(source / CACHE_NAME, TEST)
    report = {
        "training_episodes": len(episodes),
        "local_training_episodes": len(episodes) - len(FULL_TRAIN),
        "training_windows": len(train.ticks),
        "views_per_episode": 3,
        "selected_epoch": best,
        "validation": curve[best - 1]["validation"],
        "curve": curve,
        "test": evaluate(predict(net, test, 8), test, scale, motion_masks(test, scale[:5], thresholds)),
    }
    (output / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    source = Path(sys.argv[1])
    encode_variants(source)
    if len(sys.argv) == 3:
        run(source, Path(sys.argv[2]))
    else:
        # Keep rig demonstrations and their features separate from the pinned public corpus.
        files = sorted(Path(sys.argv[3]).glob("*.npz"))
        if not files:
            raise ValueError("Expected at least one reviewed local training demonstration")
        with tempfile.TemporaryDirectory() as tmp:
            combined = Path(tmp)
            for cache in (CACHE_NAME, *(f"{CACHE_NAME}-photo-crop-v1-{i}" for i in (1, 2))):
                (combined / cache).mkdir()
                for original in (source / cache).glob("*.pt"):
                    (combined / cache / original.name).symlink_to(original)
            local_ids = tuple(range(102, 102 + len(files)))
            for ep, f in zip(local_ids, files, strict=True):
                (combined / f"{ep}.npz").symlink_to(f.resolve())
            encode_variants(combined, local_ids, (0, 1, 2))
            run(combined, Path(sys.argv[2]), (*FULL_TRAIN, *local_ids))
