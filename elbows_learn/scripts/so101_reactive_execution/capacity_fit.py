"""Matched demonstration warm starts. Input rows are frozen tracker features and residual actions."""

import argparse
import json
import time
from pathlib import Path

import torch
from capacity_policy import ENVIRONMENT, RAIL, ROBOT, WIDTHS, SharedActor
from composition_clone import family_draws
from torch import nn


def training_rows(groups, device):
    rows, starts, lengths = [], [], []
    offset = 0
    for (name, group), count in zip(groups.items(), family_draws(list(groups)), strict=True):
        padding = 0 if name.startswith("shutter/") else RAIL
        if group.ndim != 2 or not len(group) or group.size(1) != ROBOT + ENVIRONMENT - padding + 6:
            raise ValueError(f"Unexpected demonstration shape for {name}")
        x, u = group[:, :-6], group[:, -6:]
        x = nn.functional.pad(x, (0, padding))
        rows.append(torch.cat([x, u], dim=-1))
        starts.extend([offset] * count)
        lengths.extend([len(x)] * count)
        offset += len(x)
    return torch.cat(rows).to(device), torch.tensor(starts, device=device), torch.tensor(lengths, device=device)


def fit(dataset: dict, size: str, steps: int, device: str, seed: int):
    torch.manual_seed(seed)
    actor = SharedActor(size).to(device)
    actor.track.load_state_dict(dataset["tracker"])
    actor.norm.load_state_dict(dataset["norm"])
    rows, starts, lengths = training_rows(dataset["groups"], device)
    # One RNG stream for sample indices, independent of the network dimensions.
    rng = torch.Generator(device=device).manual_seed(seed)
    optimizer = torch.optim.Adam(actor.feedback.parameters(), lr=0.0004)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=1e-5)
    t0 = time.perf_counter()
    log = []
    for i in range(steps):
        idx = starts + (torch.rand(len(starts), generator=rng, device=device) * lengths).long()
        batch = rows[idx]
        error = actor.feedback(batch[:, :-6]) - batch[:, -6:]
        loss = error.square().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(actor.feedback.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        schedule.step()
        if (i + 1) % 1000 == 0 or i == steps - 1:
            rmse = loss.detach().sqrt().item()
            elapsed = time.perf_counter() - t0
            log.append({"step": i + 1, "sample_rmse": rmse, "seconds": elapsed})
            print(size, log[-1], flush=True)
    stats = {
        "size": size,
        "hidden": WIDTHS[size],
        "seed": seed,
        "steps": steps,
        "parameters": sum(p.numel() for p in actor.parameters()),
        "trainable": sum(p.numel() for p in actor.parameters() if p.requires_grad),
        "batch": len(starts),
        "log": log,
        "data": dataset["info"],
    }
    return actor, stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("size", choices=WIDTHS)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=8000)
    parser.add_argument("--seed", type=int, default=141)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("Use at least one update")
    torch.set_num_threads(1)
    out = args.folder / args.size
    out.mkdir(exist_ok=False, parents=True)
    dataset = torch.load(args.data, map_location="cpu", weights_only=True)
    actor, stats = fit(dataset, args.size, args.steps, "cuda", args.seed)
    stats["device"] = torch.cuda.get_device_name()
    torch.save(actor.cpu().state_dict(), out / "warm.pt")
    (out / "fit.json").write_text(json.dumps(stats, indent=2) + "\n")
