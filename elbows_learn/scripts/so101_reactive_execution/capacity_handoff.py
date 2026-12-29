"""Diagnostic only. Exchange checkpoints when the shutter reaches the damper position."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch
from capacity_evaluate import PAIRS, rail_comparison, rail_scores
from capacity_policy import RAIL_SCALE, STATE_DIM, WIDTHS, load
from cord_evaluate import TEST_START
from torch import nn


class Handoff(nn.Module):
    """One pull per instance. Preserve simulation, command history and sensor history."""

    def __init__(self, first, second):
        super().__init__()
        self.first, self.second = first, second
        self.switched = False

    def forward(self, obs):
        if obs[0, STATE_DIM] >= RAIL_SCALE * 0.112:
            self.switched = True
        return (self.second if self.switched else self.first)(obs)


def evaluate(job):
    folder, size, seeds = job
    torch.set_num_threads(1)
    models = {stage: load(folder, size, stage) for stage in ("warm", "final")}
    rows = []
    for seed in seeds:
        for first, second in (("warm", "final"), ("final", "warm")):
            ordinary = Handoff(models[first], models[second])
            soft = Handoff(models[first], models[second])
            result = rail_comparison(ordinary, seed, quiet_actor=soft)
            rows.append(
                {
                    "seed": seed,
                    "first": first,
                    "second": second,
                    "switched": [ordinary.switched, soft.switched],
                    **result,
                }
            )
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("size", choices=WIDTHS)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    seeds = range(TEST_START, TEST_START + PAIRS)
    jobs = [(args.folder, args.size, seeds[i :: args.workers]) for i in range(args.workers)]
    with ProcessPoolExecutor(args.workers) as pool:
        rows = [row for batch in pool.map(evaluate, jobs) for row in batch]
    with (args.folder / args.size / "handoff.jsonl").open("w") as output:
        for row in sorted(rows, key=lambda x: x["seed"]):
            print(json.dumps(row, allow_nan=False), file=output)
    for stage in ("warm", "final"):
        trials = [row for row in rows if row["first"] == stage]
        print(stage, "first", rail_scores(trials), "pairs with both switches", sum(all(r["switched"]) for r in trials))
