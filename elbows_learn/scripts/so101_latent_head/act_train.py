"""Fit ACT on full paired SO-101 placements. Select on held-out episode windows using the inference prior."""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from act_policy import IMAGE_SHAPE, Processing, config_for, target_cue
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.utils.constants import ACTION


class Demonstrations:
    """Keep original 8-bit frames on CPU. Future action indices stop at their own episode boundary."""

    def __init__(self, root, records):
        self.episodes = []
        lengths = []
        for r in records:
            with np.load(root / r["split"] / r["file"]) as archive:
                front, wrist, q, command = (archive[k] for k in ("rgb", "rgb_wrist", "q", "command"))
                n = len(q)
                if (
                    not n
                    or n != r["ticks"]
                    or q.shape != (n, 6)
                    or command.shape != q.shape
                    or front.shape != (n, *IMAGE_SHAPE[1:], 3)
                    or wrist.shape != front.shape
                    or front.dtype != np.uint8
                    or wrist.dtype != np.uint8
                    or not np.isfinite(q).all()
                    or not np.isfinite(command).all()
                ):
                    raise ValueError(f"Invalid demonstration {r['file']}")
                cue = target_cue(front[0], archive["target_mask"])
            self.episodes.append((front, wrist, torch.from_numpy(q).float(), torch.from_numpy(command).float(), cue))
            lengths.append(n)
        if not lengths:
            raise ValueError("Empty demonstration split")
        self.ends = np.cumsum(lengths)

    def __len__(self):
        return int(self.ends[-1])

    def stats(self):
        q = torch.cat([e[2] for e in self.episodes])
        commands = torch.cat([e[3] for e in self.episodes])
        return {
            f"{name}_{field}": value
            for name, x in (("q", q), ("command", commands))
            for field, value in (("mean", x.mean(0)), ("std", x.std(0, unbiased=False).clamp_min(0.01)))
        }

    def batch(self, indices, chunk, processor):
        ep_ids = self.ends.searchsorted(indices, side="right")
        begins = np.r_[0, self.ends[:-1]]
        offsets = torch.arange(chunk)
        fronts, wrists, joints, cues, labels, pads = [], [], [], [], [], []
        for ep, t in zip(ep_ids, indices - begins[ep_ids], strict=True):
            front, wrist, q, commands, cue = self.episodes[ep]
            future = offsets + int(t)
            fronts.append(front[t])
            wrists.append(wrist[t])
            joints.append(q[t])
            cues.append(cue)
            labels.append(commands[future.clamp_max(len(q) - 1)])
            pads.append(future >= len(q))
        obs = processor.observation(
            torch.from_numpy(np.stack(fronts)),
            torch.from_numpy(np.stack(wrists)),
            torch.stack(joints),
            torch.from_numpy(np.stack(cues)),
        )
        obs[ACTION] = processor.encode_action(torch.stack(labels))
        obs["action_is_pad"] = torch.stack(pads).to(processor.device)
        return obs


@torch.inference_mode()
def validate(net, data, processor, batch_size):
    net.eval()
    loss_sum = 0.0
    valid_values = 0
    first_error = torch.zeros(6, device=processor.device)
    # Fixed grid within each episode; held-out windows use the same zero latent as closed-loop control.
    begins = np.r_[0, data.ends[:-1]]
    indices = np.concatenate([np.arange(start, end, 10) for start, end in zip(begins, data.ends, strict=True)])
    for batch in np.array_split(indices, math.ceil(len(indices) / batch_size)):
        obs = data.batch(batch, net.config.chunk_size, processor)
        prediction = net.predict_action_chunk(obs)
        error = (prediction - obs[ACTION]).abs()
        valid = ~obs["action_is_pad"]
        loss_sum += (error * valid[:, :, None]).sum().item()
        valid_values += valid.sum().item() * 6
        first_error += (error[:, 0] * processor.stats["command_std"]).sum(0)
    deg = (first_error / len(indices)).rad2deg()
    return {
        "windows": len(indices),
        "normalized_l1": loss_sum / valid_values,
        "first_arm_mae_deg": deg[:5].mean().item(),
        "first_gripper_mae_deg": deg[5].item(),
    }


def train(root, output, *, steps, batch_size, chunk_size, seed, device):
    if min(steps, batch_size, chunk_size) < 1:
        raise ValueError("steps, batch size and chunk size must be positive")
    output.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(seed)
    torch.set_float32_matmul_precision("high")
    rng = np.random.default_rng(seed)
    records = json.loads((root / "manifest.json").read_text())

    def split(name):
        return Demonstrations(root, [r for r in records if r["split"] == name and r["status"] == "placed"])

    train_data, validation = split("train"), split("validation")
    stats = train_data.stats()
    processor = Processing(stats, device)
    cfg = config_for(chunk_size, None, device=device, pretrained=True)
    net = ACTPolicy(cfg).to(device)
    opt = torch.optim.AdamW(net.get_optim_params(), lr=1e-4, weight_decay=cfg.optimizer_weight_decay)
    report = {
        "dataset": root.name,
        "seed": seed,
        "chunk_size": chunk_size,
        "batch_size": batch_size,
        "steps": steps,
        "training_episodes": len(train_data.episodes),
        "training_frames": len(train_data),
        "validation_episodes": len(validation.episodes),
        "trainable_params": sum(p.numel() for p in net.parameters() if p.requires_grad),
        "lr": 1e-4,
        "backbone_lr": cfg.optimizer_lr_backbone,
        "kl_weight": cfg.kl_weight,
        "curve": [],
    }
    best = float("inf")
    since_log = []
    start_time = time.monotonic()
    for step in range(1, steps + 1):
        net.train()
        obs = train_data.batch(rng.integers(len(train_data), size=batch_size), chunk_size, processor)
        loss, losses = net(obs)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Nonfinite training loss at step {step}")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        since_log.append(losses["l1_loss"])
        if step % 250 == 0 or step == steps:
            score = validate(net, validation, processor, batch_size)
            row = {
                "step": step,
                **score,
                "train_l1": float(np.mean(since_log)),
                "elapsed_s": round(time.monotonic() - start_time, 2),
            }
            report["curve"].append(row)
            since_log.clear()
            print(json.dumps(row), flush=True)
            if score["normalized_l1"] < best:
                best = score["normalized_l1"]
                report["selected_step"] = step
                meta = {"state": net.state_dict(), "stats": stats, "chunk_size": chunk_size, "step": step}
                tmp = output / "policy.pt.tmp"
                torch.save(meta, tmp)
                tmp.replace(output / "policy.pt")
            (output / "training.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    net.load_state_dict(torch.load(output / "policy.pt", map_location=device, weights_only=True)["state"])
    report["test"] = validate(net, split("test"), processor, batch_size)
    (output / "training.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--chunk-size", type=int, default=100)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda")
    train(**vars(p.parse_args()))
