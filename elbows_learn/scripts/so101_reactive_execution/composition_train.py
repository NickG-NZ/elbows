"""Train one privileged residual policy across the non-held-out composition cells."""

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path

import torch
from carry_ppo import configuration, update
from composition import FIXTURES, HOLDOUTS, nominal_plan
from composition_clone import demonstrations
from composition_policy import CompositionActor
from composition_ppo import cases, collect, counts, learner, schedule


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--tracker", type=Path)
    source.add_argument("--reach", type=Path, help="Start with the general interception actor")
    source.add_argument("--warm", type=Path, help="Directory containing a shared clone and its config")
    parser.add_argument("--fade", type=int, default=0, help="Warm-start PPO updates with fading demonstration loss")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--fold", type=int, choices=range(len(HOLDOUTS)), default=0)
    parser.add_argument("--cycles", type=int, default=6)
    parser.add_argument("--count", type=int, default=2, help="Matched starts per variant per update")
    parser.add_argument("--seed", type=int, default=1229)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--std", type=float, default=0.012)
    args = parser.parse_args()
    if min(args.cycles, args.count, args.lr, args.std) <= 0:
        parser.error("Expected positive cycles, count, lr and std")
    if args.reach and HOLDOUTS[args.fold][1] == "general":
        parser.error("Reach pretraining would expose the held-out general interception cell")
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    groups = []
    demo_seeds = []
    wide = False
    overhead = None
    if args.fade < 0 or (args.fade and not args.warm):
        parser.error("A positive fade requires --warm")
    if args.warm:
        metadata = json.loads((args.warm / "config.json").read_text())
        if args.fold != 0 or metadata["fold"] != args.fold:
            parser.error("This warm start requires fold 0")
        demo_seeds = sorted({v["seed"] for v in metadata["files"].values()})
        wide = metadata.get("wide", False)
        overhead = metadata.get("overhead")
        actor = CompositionActor(wide=wide)
        actor.load_state_dict(torch.load(args.warm / "warm.pt", map_location="cpu", weights_only=True))
        if args.fade:
            groups, data_info = demonstrations(Path(metadata["data"]), args.fold)
            if data_info["files"] != metadata["files"] or data_info["overhead"] != overhead:
                parser.error("The set of teacher trajectories has changed since cloning")
    else:
        actor = CompositionActor.from_reach(args.reach) if args.reach else CompositionActor.from_tracker(args.tracker)
    batches = schedule(args.fold, args.cycles)
    if any(seed in range(args.seed, args.seed + len(batches)) for seed in demo_seeds):
        parser.error("Choose PPO seeds outside the teacher demonstrations")
    if args.fade >= len(batches):
        parser.error("Leave at least one update of pure PPO")
    steps = {task: len(nominal_plan(task, 1, 0)) for task in {p.task for p in batches}}
    total = sum(steps[p.task] * len(cases(p)) * args.count for p in batches)
    cfg = replace(configuration(args.lr, args.std, args.fade), total_steps=total)
    model, optimizer = learner(actor, cfg)
    args.out.mkdir(parents=True)
    config = {
        **vars(args),
        "ppo": asdict(cfg),
        "steps_by_task": steps,
        "demo_seeds": demo_seeds,
        "wide": wide,
        "overhead": overhead,
    }
    config["ppo"]["rollout_steps"] = steps
    (args.out / "config.json").write_text(json.dumps(config, default=str, indent=2))
    torch.save(actor.state_dict(), args.out / "initial.pt")
    rng = torch.Generator().manual_seed(args.seed)
    with (args.out / "train.jsonl").open("w") as log:
        for i, pair in enumerate(batches):
            cycle = i // (len(batches) // args.cycles)
            resistance = (1, 4, 16)[min(cycle // 2, 2)] if pair.task in FIXTURES else 1
            seed = args.seed + i
            data, metrics = collect(
                model, pair, seed, args.count, fold=args.fold, resistance=resistance, overhead=overhead
            )
            batch_cfg = replace(cfg, rollout_steps=steps[pair.task])
            stats = update(model, optimizer, data, batch_cfg, cfg.imitation_weight(i + 1), groups, rng)
            row = dict(
                **asdict(pair),
                iteration=i + 1,
                seed=seed,
                resistance=resistance,
                transitions=data.rewards.numel(),
                cases=counts(pair, metrics),
                **stats,
            )
            print(json.dumps(row), file=log, flush=True)
            successes = int(metrics["joint"][: args.count].sum())
            print(
                f"{i + 1}/{len(batches)} {pair} active_joint={successes}/{args.count} kl={stats['kl']:.5g}",
                flush=True,
            )
    torch.save(actor.state_dict(), args.out / "final.pt")
    torch.save(
        {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "rng": torch.get_rng_state()},
        args.out / "training.pt",
    )


if __name__ == "__main__":
    main()
