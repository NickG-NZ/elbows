"""Fine-tune one carry checkpoint with on-policy CPU MuJoCo episodes from reset."""

import argparse
import json
import math
from dataclasses import asdict
from pathlib import Path

import torch
from carry_ppo import EVENTS, collect, configuration, learner, update, worlds
from carry_unified import UnifiedActor
from carry_unified_train import demonstrations

TRAIN_SEED = 138110


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--checkpoint", type=Path, required=True, help="Unified actor state dict")
    parser.add_argument("--upright", action="store_true", help="Require settled upright delivery for full reward")
    parser.add_argument("--data", type=Path, help="Directory of carry demonstrations")
    parser.add_argument("--brake", type=Path, help="Braking demonstration file")
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--fade", type=int, default=12, help="Guided batches, zero for PPO alone")
    parser.add_argument("--count", type=int, default=4, help="Independent starts per case and batch")
    parser.add_argument("--lr", type=float, default=1e-6)
    parser.add_argument("--std", type=float, default=0.0025)
    parser.add_argument("--seed", type=int, default=120)
    args = parser.parse_args()
    if args.count < 1 or not 0 <= args.fade < args.iterations:
        parser.error("Use positive starts and leave at least one PPO-only batch after the fade")
    if not all(math.isfinite(v) and v > 0 for v in (args.lr, args.std)):
        parser.error("Both learning rate and exploration scale must be positive and finite")
    if args.fade and (args.data is None or args.brake is None):
        parser.error("Supply --data and --brake for fading demonstrations, or use --fade 0")
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    weights = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    rotation = "rotation.weight" in weights
    if rotation and args.fade:
        parser.error("The saved demonstrations lack block rotation. Use --fade 0 with a rotation checkpoint")
    actor = UnifiedActor(rotation=rotation)
    actor.load_state_dict(weights)
    groups = demonstrations(args.data, args.brake) if args.fade else []
    cfg = configuration(args.lr, args.std, args.fade)
    schedule = [EVENTS[i % len(EVENTS)] for i in range(args.iterations)]
    cfg.total_steps = cfg.rollout_steps * sum(worlds(event, args.count) for event in schedule)
    model, optimizer = learner(actor, cfg)
    demo_rng = torch.Generator().manual_seed(args.seed + 1)
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    metadata = {"args": vars(args), "ppo": asdict(cfg), "events": EVENTS, "training_seed": TRAIN_SEED}
    with (out / "train.jsonl").open("x") as stream:
        (out / "config.json").write_text(json.dumps(metadata, indent=2, default=str) + "\n")
        for i, event in enumerate(schedule):
            # Match starts and Gaussian innovations across variants even with different epoch counts.
            seed = TRAIN_SEED + 10 * i
            torch.manual_seed(args.seed + 1000 + i)
            data, metrics = collect(model, event, seed, args.count, upright=args.upright)
            weight = cfg.imitation_weight(i + 1)
            stats = update(model, optimizer, data, cfg, weight, groups, demo_rng)
            counts = {
                k: int(metrics[k].sum())
                for k in ("success", "delivery", "upright_success", "upright_delivery", "unsafe_release", "pickup")
            }
            row = dict(
                iteration=i + 1,
                event=event,
                seed=seed,
                worlds=len(metrics["success"]),
                mean_return=data.rewards.sum(0).mean().item(),
                **counts,
                **stats,
            )
            print(json.dumps(row, allow_nan=False), file=stream, flush=True)
            print(i + 1, event, counts, "weight", round(weight, 4), "KL", round(stats["kl"], 6), flush=True)
            if i + 1 == args.fade or (i + 1) % 5 == 0:
                torch.save(actor.state_dict(), out / f"actor-{i + 1}.pt")
        torch.save(actor.state_dict(), out / "final.pt")
        torch.save(
            {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "iterations": args.iterations,
                "demo_rng": demo_rng.get_state(),
            },
            out / "training.pt",
        )


if __name__ == "__main__":
    main()
