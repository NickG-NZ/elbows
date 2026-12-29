"""Compare the initial actor and final policy on matched starts, including negative controls."""

import argparse
import json
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

import torch
from composition import Pair, matrix, scenarios
from composition_policy import CompositionActor
from composition_ppo import cases, quiet_replay, run_policy
from torch import Tensor


def evaluate_pair(actor: CompositionActor, pair: Pair, seed: int, count: int) -> dict[str, dict[str, Tensor]]:
    """Distinguish a successful diversion from contact the nominal motion would have made anyway."""
    batch = scenarios(pair, count, seed)
    quiet = torch.empty(len(batch[0]), count, 6)

    def record(tick: int, obs: Tensor) -> Tensor:
        action = actor(obs)
        quiet[tick] = action[-count:].clamp(-1, 1)
        return action

    metrics = run_policy(pair, batch, seed, record)
    results = {
        name: {k: v.view(-1, count)[i] for k, v in metrics.items() if v.dtype == torch.bool}
        for i, name in enumerate(cases(pair))
    }
    active = results[cases(pair)[0]]
    saved = active["joint"] & results["still"]["joint"]
    if saved.any():
        saved &= ~quiet_replay(pair, seed, quiet)
    active["diversion_joint"] = saved
    return results


def evaluate(path: Path, fold: int, seed: int, count: int, *, reach: bool) -> dict[Pair, dict[str, dict[str, Tensor]]]:
    actor = CompositionActor(reach=reach).eval()
    actor.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return {pair: evaluate_pair(actor, pair, seed, count) for pair in matrix(fold, "diagnostic")}


def score(
    pair: Pair, before: dict[str, dict[str, Tensor]], after: dict[str, dict[str, Tensor]]
) -> dict[str, tuple[int, int]]:
    """Record both the unconditional result and the fixed subset needing a behaviour change."""
    event, *controls = cases(pair)
    active = after[event]
    required = before["still"]["joint"] & ~before[event]["protected"]
    scores = {
        "still_nominal": after["still"]["nominal"],
        "active_nominal": active["nominal"],
        "active_goal": active["goal"],
        "active_joint": active["joint"],
        "requires_change_joint": active["joint"][required],
        "control_joint": torch.cat([after[name]["joint"] for name in controls]),
        "control_touch": torch.cat([after[name]["touched"] for name in controls]),
    }
    if "diversion_joint" in active:
        scores["diversion_joint"] = active["diversion_joint"]
    if "pass" in controls:
        scores["stop_and_pass_joint"] = active["joint"] & after["pass"]["joint"]
    if pair.payload:
        scores["still_pickup"] = after["still"]["pickup"]
        scores["unsafe_release"] = torch.cat([case["unsafe_release"] for case in after.values()])
    return {name: (int(v.sum()), v.numel()) for name, v in scores.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--seed", type=int, default=70411)
    parser.add_argument("--count", type=int, default=2)
    parser.add_argument("--clone", action="store_true", help="Check a warm-start directory on training cells only")
    args = parser.parse_args()
    torch.set_num_threads(1)
    config = json.loads((args.run / "config.json").read_text())
    fold = config["fold"]
    if args.clone:
        if args.seed in {f["seed"] for f in config["files"].values()}:
            parser.error("Choose a seed outside the teacher demonstrations")
        actor = CompositionActor().eval()
        actor.load_state_dict(torch.load(args.run / "warm.pt", map_location="cpu", weights_only=True))
        output = args.run / f"validation-s{args.seed}-n{args.count}.jsonl"
        with output.open("w") as log:
            for pair in matrix(fold, "train"):
                results = evaluate_pair(actor, pair, args.seed, args.count)
                row = {**asdict(pair), "seed": args.seed, "results": results}
                print(json.dumps(row, default=Tensor.tolist), file=log, flush=True)
                print(pair, score(pair, results, results), flush=True)
        return
    if args.seed in config.get("demo_seeds", []):
        parser.error("Choose a seed outside the teacher demonstrations")
    if args.seed in range(config["seed"], config["seed"] + len((args.run / "train.jsonl").read_text().splitlines())):
        parser.error("Choose a fresh evaluation seed")
    reach = bool(config.get("reach"))
    before = evaluate(args.run / "initial.pt", fold, args.seed, args.count, reach=reach)
    after = evaluate(args.run / "final.pt", fold, args.seed, args.count, reach=reach)
    totals = defaultdict(lambda: defaultdict(lambda: [0, 0, 0]))
    output = args.run / f"evaluation-s{args.seed}-n{args.count}.jsonl"
    with output.open("w") as log:
        for pair, original in before.items():
            split = "held_out" if pair.held_out(fold) else "train"
            trained = after[pair]
            row = dict(**asdict(pair), fold=fold, split=split, seed=args.seed, before=original, after=trained)
            print(json.dumps(row, default=Tensor.tolist), file=log)
            baseline = score(pair, original, original)
            for name, (hits, n) in score(pair, original, trained).items():
                for key in (f"{pair.task}/{pair.objective}", split):
                    values = totals[key][name]
                    values[0] += baseline[name][0]
                    values[1] += hits
                    values[2] += n
    print("metric values are [before, after, total]")
    for key, metrics in totals.items():
        print(key, json.dumps(metrics))


if __name__ == "__main__":
    main()
