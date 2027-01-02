"""Train one privileged residual policy across the non-held-out composition cells."""

import argparse
import json
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import asdict, replace
from pathlib import Path

import torch
from carry_ppo import configuration, update
from composition import FIXTURES, HOLDOUTS, nominal_plan, simulate
from composition_clone import demonstrations
from composition_policy import CompositionActor
from composition_ppo import cases, collect, counts, learner, schedule
from composition_warp import WarpRollouts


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
    parser.add_argument("--mjwarp", action="store_true", help="Batched CUDA simulation and PPO")
    parser.add_argument("--gate-nominal", action="store_true", help="Withhold nominal credit on failed protection")
    parser.add_argument(
        "--reverse",
        action="store_true",
        help="Hand off 12 ticks after launch, at launch, 90 ticks before, then from reset",
    )
    args = parser.parse_args()
    if args.reverse and (not args.warm or args.cycles < 4):
        parser.error("Reverse curriculum requires --warm and at least four cycles")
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
    if args.mjwarp:
        actor.cuda()
        groups = [group.cuda() for group in groups]
        cfg = replace(cfg, minibatches=8)
        # Avoid two CPU synchronizations per GPU action. Loss and gradient checks remain enabled.
        torch.distributions.Distribution.set_default_validate_args(False)
    reference = deepcopy(actor).eval().requires_grad_(False) if args.reverse else None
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
    with ExitStack() as stack:
        simulate_fn = simulate
        if args.mjwarp:
            pool = WarpRollouts()
            stack.callback(pool.close)
            simulate_fn = pool.simulate
        log = stack.enter_context((args.out / "train.jsonl").open("w"))
        for i, pair in enumerate(batches):
            cycle = i // (len(batches) // args.cycles)
            resistance = (1, 4, 16)[min(cycle // 2, 2)] if pair.task in FIXTURES else 1
            seed = args.seed + i
            handoff = (12, 0, -90)[cycle] if args.reverse and cycle < 3 else None
            data, metrics = collect(
                model,
                pair,
                seed,
                args.count,
                fold=args.fold,
                resistance=resistance,
                overhead=overhead,
                handoff=handoff,
                reference=reference,
                simulate_fn=simulate_fn,
                gate_nominal=args.gate_nominal,
            )
            batch_cfg = replace(cfg, rollout_steps=steps[pair.task])
            starts = metrics.pop("policy_start", None)
            stats = update(model, optimizer, data, batch_cfg, cfg.imitation_weight(i + 1), groups, rng, starts=starts)
            eligible = data.rewards.size(1)
            if starts is not None:
                eligible = int((starts <= (1 - data.dones).sum(0).cpu()).sum())
            failures = int(metrics["sim_failed"].sum()) if "sim_failed" in metrics else 0
            row = dict(
                sim_failed=failures,
                **asdict(pair),
                iteration=i + 1,
                seed=seed,
                resistance=resistance,
                handoff=handoff,
                eligible=eligible,
                transitions=data.rewards.numel(),
                cases=counts(pair, metrics),
                **stats,
            )
            print(json.dumps(row), file=log, flush=True)
            successes = row["cases"][cases(pair)[0]]["joint"]
            print(
                f"{i + 1}/{len(batches)} {pair} eligible={eligible} sim_failed={failures} "
                f"active_joint={successes}/{args.count} kl={stats['kl']:.5g}",
                flush=True,
            )
            if (i + 1) % (len(batches) // args.cycles) == 0:
                torch.save(actor.state_dict(), args.out / f"cycle-{cycle + 1}.pt")
    torch.save(actor.state_dict(), args.out / "final.pt")
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state() if args.mjwarp else None,
        },
        args.out / "training.pt",
    )


if __name__ == "__main__":
    main()
