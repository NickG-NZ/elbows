"""Front or dual-camera behavior cloning for the verified full-placement dataset."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

# Execute short chunks; longer labels give the model supervision about where a motion is heading.
HORIZONS = (0, 1, 2, 3, 4, 5, 6, 7, 15, 31)
HISTORY = (-7, -3, 0)


class CameraEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(3, 24, 5, 2, 2),
            nn.GroupNorm(4, 24),
            nn.SiLU(),
            nn.Conv2d(24, 32, 3, 2, 1),
            nn.GroupNorm(4, 32),
            nn.SiLU(),
            nn.Conv2d(32, 48, 3, 2, 1),
            nn.GroupNorm(6, 48),
            nn.SiLU(),
            nn.Conv2d(48, 32, 3, 2, 1),
            nn.GroupNorm(4, 32),
            nn.SiLU(),
            nn.Flatten(),
            nn.Linear(32 * 6 * 8, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
        )

    def forward(self, image):
        return self.layers(image.permute(0, 3, 1, 2).float().div(255))


class CameraPolicy(nn.Module):
    def __init__(self, mean, std, scale, *, wrist=False):
        super().__init__()
        self.register_buffer("mean", mean)
        self.register_buffer("std", std.clamp_min(0.02))
        self.register_buffer("scale", scale.clamp_min(0.015))
        self.encoder = CameraEncoder()
        self.wrist = wrist
        width = 256 if wrist else 128
        self.pose = nn.Linear(width, 4)
        self.controller = nn.Sequential(
            nn.Linear(2 * width + 4 + 36, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Linear(256, 192),
            nn.SiLU(),
            nn.Linear(192, len(HORIZONS) * 6),
        )

    def forward(self, initial, live, robot):
        images = torch.cat((initial, live))
        if self.wrist:
            front, wrist = images.split(3, dim=-1)
            views = self.encoder(torch.cat((front, wrist))).chunk(2)
            encoded = torch.cat(views, dim=-1)
        else:
            encoded = self.encoder(images)
        ini, now = encoded.chunk(2)
        pose = self.pose(ini)
        history = ((robot - self.mean) / self.std).flatten(1)
        output = self.controller(torch.cat((ini, now, pose, history), 1))
        return output.reshape(-1, len(HORIZONS), 6) * self.scale, pose


def pose_label(case):
    x, y, yaw = case["objects"][case["target"]]
    return [(x - 0.22) / 0.06, (y + 0.02) / 0.07, math.cos(2 * yaw), math.sin(2 * yaw)]


class Episodes:
    def __init__(self, root, records, device, *, wrist=False):
        images = []
        robot = []
        commands = []
        initial = []
        times = []
        targets = []
        picks = []
        poses = []
        offset = 0
        for r in records:
            with np.load(root / r["split"] / r["file"]) as clip:
                image = clip["rgb"]
                if wrist:
                    other = clip["rgb_wrist"]
                    if other.shape != image.shape:
                        raise ValueError("Unaligned wrist camera")
                    image = np.concatenate((image, other), axis=-1)
                q, active, cmd = (torch.from_numpy(clip[k]).float() for k in ("q", "active", "command"))
                if len(image) != r["ticks"] or not np.allclose(active[1:], cmd[:-1]):
                    raise ValueError("Unaligned demonstration")
                images.append(torch.from_numpy(image))
            start = r.get("expert_start_tick", 0)
            if not 0 <= start < len(q):
                raise ValueError("Missing expert continuation")
            t = torch.arange(start, len(q))
            robot.append(torch.cat((q, active), 1))
            commands.append(cmd)
            times.append(offset + t)
            initial.append(torch.full_like(t, offset))
            picks.append((t[:, None] + torch.tensor(HISTORY)).clamp_min(0) + offset)
            targets.append((t[:, None] + torch.tensor(HORIZONS)).clamp_max(len(q) - 1) + offset)
            poses.append(torch.tensor(pose_label(r)).repeat(len(t), 1))
            offset += len(q)
        self.rgb, self.robot, self.command, self.tick, self.first, self.past, self.future, self.pose = (
            torch.cat(items).to(device) for items in (images, robot, commands, times, initial, picks, targets, poses)
        )
        self.delta = self.command[self.future] - self.robot[self.tick, None, :6]

    def batch(self, indices):
        return self.rgb[self.first[indices]], self.rgb[self.tick[indices]], self.robot[self.past[indices]]


@torch.no_grad()
def metrics(net, data):
    net.eval()
    abs_err = []
    pose_err = []
    obj = []
    for idx in torch.arange(len(data.tick), device=data.tick.device).split(256):
        pred, pose = net(*data.batch(idx))
        abs_err.append((pred - data.delta[idx]).abs())
        pose_err.append(pose - data.pose[idx])
        obj.append(F.smooth_l1_loss(pred / net.scale, data.delta[idx] / net.scale, reduction="none").mean((1, 2)))
    mean = torch.cat(abs_err).mean(0)
    pe = torch.cat(pose_err)
    return {
        "loss": torch.cat(obj).mean().item(),
        "first_arm_mae_deg": mean[0, :5].mean().rad2deg().item(),
        "first_jaw_mae_deg": mean[0, 5].rad2deg().item(),
        "initial_target_xy_rmse_mm": 1000
        * (pe[:, :2] * pe.new_tensor([0.06, 0.07])).square().sum(1).mean().sqrt().item(),
    }


def load_policy(path, device="cpu"):
    model = torch.load(path, weights_only=True, map_location=device)
    state = model["state"]
    net = CameraPolicy(state["mean"], state["std"], state["scale"], wrist=model.get("wrist", False)).to(device)
    net.load_state_dict(state)
    return net.eval()


def train(root, output, *, wrist=False, include_recoveries=False, max_train_penetration_mm=None):
    torch.manual_seed(42)
    torch.set_float32_matmul_precision("high")
    records = [r for r in json.loads((root / "manifest.json").read_text()) if r["status"] == "placed"]

    if include_recoveries:
        records.extend(r for r in json.loads((root / "recovery-manifest.json").read_text()) if r["status"] == "placed")

    excluded = 0
    if max_train_penetration_mm is not None:
        if not math.isfinite(max_train_penetration_mm) or max_train_penetration_mm < 0:
            raise ValueError("Training penetration limit must be a finite nonnegative number of millimeters")
        kept = [
            r
            for r in records
            if r["split"] != "train" or r["min_table_clearance_m"] * 1000 >= -max_train_penetration_mm
        ]
        excluded = len(records) - len(kept)
        if not any(r["split"] == "train" for r in kept):
            raise ValueError("No training placements satisfy the penetration limit")
        records = kept

    def split(name):
        return Episodes(root, [r for r in records if r["split"] == name], "cuda", wrist=wrist)

    train = split("train")
    val = split("validation")
    hist = train.robot[train.past]
    net = CameraPolicy(hist.mean(0), hist.std(0), train.delta.square().mean(0).sqrt(), wrist=wrist).cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=0.0004, weight_decay=0.0001)
    output.mkdir(parents=True, exist_ok=True)
    curves = []
    best = float("inf")
    best_epoch = 0
    for epoch in range(1, 51):
        net.train()
        # Neighboring 30 Hz frames overlap. Rotate the phase to see every tick in four epochs.
        indices = torch.arange((epoch - 1) % 4, len(train.tick), 4, device="cuda")
        for i in indices[torch.randperm(len(indices), device="cuda")].split(160):
            pred, pose = net(*train.batch(i))
            action_loss = F.smooth_l1_loss(pred / net.scale, train.delta[i] / net.scale)
            loss = action_loss + 0.25 * F.smooth_l1_loss(pose, train.pose[i])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5)
            opt.step()
        scores = metrics(net, val)
        curves.append(scores)
        if scores["loss"] < best:
            best = scores["loss"]
            best_epoch = epoch
            torch.save({"state": net.state_dict(), "epoch": epoch, "wrist": wrist}, output / "policy.pt")
        print(f"epoch {epoch} validation {scores} best {best_epoch}", flush=True)
        if epoch - best_epoch >= 9:
            break
    best_net = load_policy(output / "policy.pt", "cuda")
    report = {
        "selected_epoch": best_epoch,
        "history_ticks": HISTORY,
        "horizons": HORIZONS,
        "val": curves[best_epoch - 1],
        "test": metrics(best_net, split("test")),
        "curve": curves,
        "cameras": ["front", "wrist"] if wrist else ["front"],
        "include_recoveries": include_recoveries,
        "max_train_penetration_mm": max_train_penetration_mm,
        "excluded_train_episodes": excluded,
        "training_frames": len(train.tick),
        "seed": 42,
    }
    (output / "training.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--wrist", action="store_true")
    parser.add_argument("--include-recoveries", action="store_true")
    parser.add_argument("--max-train-penetration-mm", type=float)
    args = parser.parse_args()
    train(
        args.root,
        args.output,
        wrist=args.wrist,
        include_recoveries=args.include_recoveries,
        max_train_penetration_mm=args.max_train_penetration_mm,
    )
