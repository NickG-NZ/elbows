"""Run a deterministic, matched shutter test with or without action-mean guidance."""

import argparse
import json
import statistics
from itertools import product
from pathlib import Path

import torch
from capacity_evaluate import rail_comparison
from capacity_handoff import Handoff
from capacity_pairs import summarize
from capacity_policy import RAIL, load, shutter, without_rail
from cord_evaluate import comparison
from cord_shutter import run
from cord_trials import measure, pair
from torch import nn

TEST = range(47000, 47024)
DEV = range(46000, 46006)
GUIDANCE = 1.10


class GuidedShutter(nn.Module):
    """Two evaluations of one actor on the same state. Combine means before command clipping."""

    def __init__(self, actor, scale: float):
        super().__init__()
        self.actor = actor
        self.scale = scale

    def forward(self, obs):
        if self.scale == 0:
            return self.actor(without_rail(obs))
        live = self.actor(obs)
        if self.scale == 1:
            return live
        masked = self.actor(without_rail(obs))
        return live + (self.scale - 1) * (live - masked)


def restore(source, job):
    actor = load(source, "large", "warm")
    if job.name != "warm":
        settings = json.loads((job / "config.json").read_text())
        if settings["source"] != source.name:
            raise ValueError("Rail columns need their original warm actor")
        rail = torch.load(job / "rail.pt", map_location="cpu", weights_only=True)
        weight = actor.feedback.scene[0].weight
        if rail.shape != (len(weight), RAIL) or not rail.isfinite().all():
            raise ValueError("Invalid rail weights")
        with torch.no_grad():
            weight[:, -RAIL:].copy_(rail)
    return actor


def trial(actor, seed):
    fast, soft = pair(seed)
    _, _, fast_commands, result = shutter(fast, actor=actor)
    _, _, soft_commands, quiet = shutter(soft, actor=actor)
    commands = iter(soft_commands)
    replay = measure(run(fast, control=lambda *_: next(commands))[0])
    diff = (fast_commands - soft_commands).abs().amax(-1)
    first = (diff > 0.1).nonzero()
    return {
        "seed": seed,
        **comparison(result, quiet, replay),
        "peak_separation_rad": diff.max().item(),
        "first_separation_tick": int(first[0, 0]) if len(first) else None,
    }


def evaluate(source, job, scale):
    job.mkdir(parents=True, exist_ok=True)
    actor = GuidedShutter(restore(source, job), scale)
    label = f"test-{scale:g}"
    rows = []
    with (job / f"{label}.jsonl").open("w") as log:
        for seed in TEST:
            row = trial(actor, seed)
            print(json.dumps(row, allow_nan=False), file=log, flush=True)
            rows.append(row)
    stats = summarize(rows)
    stats["median_peak_separation_rad"] = statistics.median(row["peak_separation_rad"] for row in rows)
    stats["separated"] = sum(row["first_separation_tick"] is not None for row in rows)
    (job / f"{label}.json").write_text(json.dumps(stats, indent=2, allow_nan=False) + "\n")
    print(job.name, label, stats, flush=True)
    return stats


def timing(source, job):
    """Localize the effect of guidance before and after the damper position on development pulls."""
    actor = restore(source, job)
    policies = {s: GuidedShutter(actor, s) for s in (1.0, GUIDANCE)}
    stats = {}
    with (job / "dev-timing.jsonl").open("w") as log:
        for before, after in product(policies, repeat=2):
            rows = []
            for seed in DEV:
                fast = Handoff(policies[before], policies[after])
                soft = Handoff(policies[before], policies[after])
                pair_result = rail_comparison(fast, seed, quiet_actor=soft)
                row = dict(
                    seed=seed, before=before, after=after, switched=[fast.switched, soft.switched], **pair_result
                )
                print(json.dumps(row, allow_nan=False), file=log, flush=True)
                rows.append(row)
            key = f"{before:g}-{after:g}"
            stats[key] = {**summarize(rows), "both_switched": sum(all(r["switched"]) for r in rows)}
            print(job.name, key, stats[key], flush=True)
    (job / "dev-timing.json").write_text(json.dumps(stats, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("job", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--scale", type=float, choices=(0.0, 1.0, GUIDANCE), default=1.0)
    mode.add_argument("--timing", action="store_true", help="Compare all four guidance schedules on development pairs")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.timing:
        timing(args.source, args.job)
    else:
        evaluate(args.source, args.job, args.scale)
