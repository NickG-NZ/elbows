"""Fit signed pose-error heads on frozen, dense DINOv2 features and the initial target mask."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from grasp_correction import SCALE, wrap_axis
from torch import nn
from torch.nn import functional as F

MODEL = "facebook/dinov2-base"
REVISION = "f9e44c814b77203eaa57a6bdbbd535f21ede1415"
# 8 x 11 spatial patches for each camera. Keep the spatial grid in the action readout.
GRID = (8, 11)
WIDTHS = {"cue_and_joints": 96, "dino_96": 96, "dino_192": 192}


class VisualFeatures(nn.Module):
    def __init__(self, root):
        super().__init__()
        from transformers import AutoModel

        self.encoder = AutoModel.from_pretrained(root, local_files_only=True).eval()
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406])[None, :, None, None])
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225])[None, :, None, None])

    def forward(self, image):
        n = len(image)
        x = image.flatten(0, 1).permute(0, 3, 1, 2).float() / 255
        x = F.interpolate(x, size=(14 * GRID[0], 14 * GRID[1]), mode="bilinear", align_corners=False)
        patch = self.encoder(pixel_values=(x - self.mean) / self.std).last_hidden_state[:, 1:]
        return patch.reshape(n, 2, *GRID, patch.shape[-1])


class ErrorHead(nn.Module):
    def __init__(self, name, mean, std):
        super().__init__()
        width = WIDTHS[name]
        self.register_buffer("mean", mean)
        self.register_buffer("std", std)
        self.visual = name != "cue_and_joints"
        inputs = len(mean)
        if self.visual:
            self.project = nn.Sequential(nn.Linear(768, 32), nn.LayerNorm(32), nn.GELU())
            inputs += 2 * np.prod(GRID) * 32
        self.readout = nn.Sequential(
            nn.Linear(int(inputs), width),
            nn.LayerNorm(width),
            nn.GELU(),
            nn.Dropout(0.10),
            nn.Linear(width, width),
            nn.GELU(),
            nn.Linear(width, 4),
        )

    def forward(self, features, state):
        x = ((state - self.mean) / self.std).clamp(-8, 8)
        if self.visual:
            x = torch.cat([x, self.project(features.float()).flatten(1)], dim=1)
        return self.readout(x)


def load_heads(root, device):
    heads = {}
    for name in WIDTHS:
        state = torch.load(root / f"{name}.pt", weights_only=True, map_location=device)
        head = ErrorHead(name, state["mean"], state["std"]).to(device).eval()
        head.load_state_dict(state)
        heads[name] = head
    return heads


def regression_metrics(truth, prediction):
    diff = (prediction - truth) * SCALE
    yaw = np.rad2deg(np.abs(wrap_axis(diff[:, 3])))
    xy = np.linalg.norm(diff[:, :2], axis=1) * 1000
    return {
        "n": len(diff),
        "xy_median_mm": float(np.median(xy)),
        "xy_p90_mm": float(np.percentile(xy, 90)),
        "xyz_mae_mm": (np.abs(diff[:, :3]).mean(0) * 1000).tolist(),
        "yaw_median_deg": float(np.median(yaw)),
        "yaw_p90_deg": float(np.percentile(yaw, 90)),
    }


@torch.no_grad()
def encoded(root, split, device, encoder):
    parts = {k: [] for k in ("features", "state", "error")}
    groups = sorted(root.glob(f"{split}-*.npz"))
    if len(groups) != 16:
        raise ValueError(f"Incomplete {split} shards: {len(groups)}")
    for path in groups:
        with np.load(path) as z:
            for image in torch.from_numpy(z["image"]).split(48):
                parts["features"].append(encoder(image.to(device)).half())
            parts["state"].append(torch.from_numpy(np.c_[z["cue"], z["q"]]).float().to(device))
            parts["error"].append(torch.from_numpy(z["error"] / SCALE).float().to(device))
    return tuple(torch.cat(values) for values in parts.values())


def checkpoint_dir(root):
    from huggingface_hub import snapshot_download

    path = root / "backbone"
    marker = path / "revision.txt"
    if not marker.exists() or marker.read_text() != REVISION:
        snapshot_download(
            MODEL, revision=REVISION, local_dir=path, token=False, allow_patterns=["config.json", "model.safetensors"]
        )
        marker.write_text(REVISION)
    return path


def train(root):
    torch.manual_seed(42)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda")
    path = checkpoint_dir(root)
    encoder = VisualFeatures(path).to(device).eval().requires_grad_(False)
    datasets = {s: encoded(root, s, device, encoder) for s in ("train", "validation", "test")}
    features, state, error = datasets["train"]
    report = {
        "model": MODEL,
        "revision": (path / "revision.txt").read_text(),
        "frozen_params": sum(p.numel() for p in encoder.parameters()),
        "examples": {s: len(d[1]) for s, d in datasets.items()},
        "models": {},
    }
    for name in WIDTHS:
        torch.manual_seed(42)
        head = ErrorHead(name, state.mean(0), state.std(0).clamp_min(0.005)).to(device)
        opt = torch.optim.AdamW(head.parameters(), lr=0.0005, weight_decay=0.001)
        curve = []
        best = float("inf")
        for epoch in range(1, 81):
            head.train()
            for i in torch.randperm(len(state), device=device).split(96):
                loss = F.smooth_l1_loss(head(features[i], state[i]), error[i], beta=0.3)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(head.parameters(), 2.0)
                opt.step()
            head.eval()
            with torch.no_grad():
                f, s, y = datasets["validation"]
                val = F.smooth_l1_loss(head(f, s), y, beta=0.3).item()
            curve.append(val)
            if val < best:
                best = val
                torch.save(head.state_dict(), root / f"{name}.pt")
            if epoch - np.argmin(curve) - 1 >= 16:
                break
        head.load_state_dict(torch.load(root / f"{name}.pt", weights_only=True))
        f, s, y = datasets["test"]
        with torch.no_grad():
            test = regression_metrics(y.cpu().numpy(), head(f, s).cpu().numpy())
        report["models"][name] = {
            "head_params": sum(p.numel() for p in head.parameters()),
            "selected_epoch": int(np.argmin(curve)) + 1,
            "validation_loss_curve": curve,
            "test": test,
        }
        print(name, test, flush=True)
    (root / "training.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    train(p.parse_args().root)
