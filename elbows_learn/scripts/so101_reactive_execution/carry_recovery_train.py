"""Practice the last part of the carry first, then move PPO control back to reset."""

import argparse
import json
import math
from dataclasses import asdict, replace
from pathlib import Path

import torch
from carry_ppo import configuration, learner, update
from carry_recovery import practice
from carry_unified import UnifiedActor

STARTS = (590, 510, 405, 270, 120, 0)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--batches", type=int, default=4, help="PPO batches per stage")
    parser.add_argument("--count", type=int, default=8, help="Worlds per batch, in matched pairs")
    parser.add_argument("--seed", type=int, default=147)
    parser.add_argument("--launch-seed", type=int, default=228100)
    parser.add_argument(
        "--no-rotation", action="store_true", help="Control without block orientation and angular velocity"
    )
    parser.add_argument("--lr", type=float, default=1e-7)
    parser.add_argument("--rotation-lr", type=float, default=5e-5)
    parser.add_argument("--std", type=float, default=0.0025)
    parser.add_argument("--from-reset", action="store_true", help="Control for the reverse curriculum")
    args = parser.parse_args()
    if args.count < 2 or args.count % 2 or args.batches < 1:
        parser.error("Use an even number of worlds and at least one batch per stage")
    if not all(math.isfinite(x) and x > 0 for x in (args.lr, args.rotation_lr, args.std)):
        parser.error("Expected positive finite rates and exploration")
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    reference = UnifiedActor()
    reference.load_state_dict(torch.load(args.checkpoint, weights_only=True, map_location="cpu"))
    reference.eval().requires_grad_(False)
    actor = UnifiedActor(rotation=not args.no_rotation)
    weights = reference.state_dict()
    if actor.rotation is not None:
        weights["rotation.weight"] = actor.rotation.weight.detach()
    actor.load_state_dict(weights)
    cfg = configuration(args.lr, args.std, 0)
    model, optimizer = learner(actor, cfg, rotation_lr=args.rotation_lr)
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    starts = [0 if args.from_reset else tick for tick in STARTS for _ in range(args.batches)]
    cfg.total_steps = len(starts) * args.count * cfg.rollout_steps
    metadata = {"args": vars(args), "ppo": asdict(cfg), "start_ticks": starts}
    with (out / "train.jsonl").open("x") as stream:
        (out / "config.json").write_text(json.dumps(metadata, indent=2, default=str) + "\n")
        for i, start in enumerate(starts):
            seed = args.launch_seed + 10 * i
            torch.manual_seed(args.seed + i + 1000)
            data, metrics = practice(model, reference, start, seed, args.count)
            stats = update(
                model, optimizer, data, replace(cfg, rollout_steps=len(data.rewards)), 0, [], torch.Generator()
            )
            counts = {
                k: int(metrics[k].sum())
                for k in ("delivery", "upright_delivery", "upright_success", "unsafe_release", "goal")
            }
            row = dict(iteration=i + 1, seed=seed, start=start, eligible=len(metrics["delivery"]), **stats, **counts)
            print(json.dumps(row, allow_nan=False), file=stream, flush=True)
            print(i + 1, start, row["eligible"], counts, round(stats["kl"], 5), flush=True)
            if (i + 1) % args.batches == 0:
                torch.save(actor.state_dict(), out / f"actor-{i + 1}.pt")
        torch.save(actor.state_dict(), out / "final.pt")
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict()}, out / "training.pt")


if __name__ == "__main__":
    main()
