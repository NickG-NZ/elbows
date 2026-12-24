"""Train directly on pre-action observations and six normalized commands from safe transfers."""

import argparse
import json
from pathlib import Path

import torch
from carry_actor import INPUT_DIM
from carry_brake import brake_trials
from carry_clone import perturb
from carry_crossing import EVENTS
from carry_mixed_data import TRAIN_SEED, collect
from carry_mixed_data import demonstrations as collect_demonstrations
from carry_mixed_train import FIT_SEED, load_demos
from carry_policy_search import SEARCH_SEED, refine
from carry_unified import UnifiedActor
from torch import Tensor


def demonstrations(data: Path, brake: Path) -> list[Tensor]:
    groups = []
    ordinary = []
    for event in (*EVENTS, "tip", "early"):
        samples, metrics = load_demos(data, event)
        good = metrics["delivery"]
        if event == "tip":
            groups.append(samples[:, good].flatten(0, 1))
            continue
        if event == "early":
            clean = good & metrics["success"] & metrics["set_down_and_regrasp"]
            groups.append(samples[:, clean].flatten(0, 1))
            good = good & ~metrics["set_down_and_regrasp"]
        ordinary.append(samples[:, good].flatten(0, 1))
    groups.append(torch.cat(ordinary))
    samples, metrics = load_demos(brake.parent, brake.stem)
    n = samples.shape[1] // 4
    clean = metrics["success"][2 * n : 3 * n]
    # The braked trajectory overlaps ordinary carry except during the interruption.
    groups.append(samples[136:300, 2 * n : 3 * n][:, clean].flatten(0, 1))
    return groups


def fit(groups: list[Tensor], output: Path, steps: int, seed: int, jitter: bool = True) -> UnifiedActor:
    if not groups or any(
        g.ndim != 2 or not len(g) or g.shape[1] != INPUT_DIM + 6 or not g.isfinite().all() for g in groups
    ):
        raise ValueError("Each response needs finite pre-action observations and six commands")
    torch.manual_seed(seed)
    actor = UnifiedActor()
    optimizer = torch.optim.Adam(actor.parameters(), lr=0.002)
    lr = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=1e-5)
    print("Samples", [len(g) for g in groups], flush=True)
    for step in range(1, steps + 1):
        batch = torch.cat([g[torch.randint(len(g), (384 // len(groups),))] for g in groups])
        obs, action = batch[:, :INPUT_DIM], batch[:, INPUT_DIM:]
        if jitter:
            perturb(obs[::2])
        pred = actor(obs)
        loss = (pred - action).square().mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        lr.step()
        if step % 2000 == 0 or step == steps:
            print(step, float(loss.detach().sqrt()), flush=True)
    torch.save(actor.state_dict(), output / "warm.pt")
    return actor


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--data", type=Path, help="Reuse the five demonstration files from carry_experiment.py")
    parser.add_argument("--seed", type=int, default=FIT_SEED)
    parser.add_argument("--steps", type=int, default=18000)
    parser.add_argument("--warm-only", action="store_true", help="Skip the closed-loop parameter search")
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("Use at least one warm-start step")
    torch.set_num_threads(1)
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    data = args.data
    if data is None:
        data = output / "data"
        data.mkdir(exist_ok=True)
        for event in (*EVENTS, "tip", "early"):
            collect(data, event, 12 if event == "early" else 6)
    brake = output / "brake-demo.pt"
    batch = brake_trials(TRAIN_SEED, 12, demonstration=True)
    metrics, samples = collect_demonstrations(batch, interrupt=True)
    torch.save({"samples": samples, "metrics": metrics, "seed": TRAIN_SEED}, brake)
    groups = demonstrations(data, brake)
    actor = fit(groups, output, args.steps, args.seed)
    config = {
        "fit_seed": args.seed,
        "steps": args.steps,
        "demonstrations": TRAIN_SEED,
        "data": str(data),
        "samples": [len(g) for g in groups],
    }
    if not args.warm_only:
        config.update(search_seed=SEARCH_SEED, selected=refine(actor.eval(), data, groups, output))
    (output / "train.json").write_text(json.dumps(config, indent=2) + "\n")
    print(config, flush=True)


if __name__ == "__main__":
    main()
