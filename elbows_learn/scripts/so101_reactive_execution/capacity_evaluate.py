"""Paired CPU MuJoCo evaluation of each shared actor, including replay of quiet actions."""

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import torch
from capacity_policy import WIDTHS, load, shutter
from composition import matrix
from composition_evaluate import evaluate_pair, score
from cord_evaluate import TEST_START, comparison
from cord_shutter import run
from cord_trials import MAX_LOAD, measure, pair

SEED = 70411
STARTS = 2
PAIRS = 48


def rail_comparison(actor, seed, *, quiet_actor=None):
    ordinary, soft = pair(seed)
    result = shutter(ordinary, actor=actor)[-1]
    _, _, commands, quiet = shutter(soft, actor=actor if quiet_actor is None else quiet_actor)
    actions = iter(commands)
    replay = measure(run(ordinary, control=lambda *_: next(actions))[0])
    return comparison(result, quiet, replay)


def rail_scores(rows):
    return {
        "pairs": len(rows),
        "caught": sum(x["ordinary"]["caught"] for x in rows),
        "overload": sum(x["ordinary"]["load"] > MAX_LOAD for x in rows),
        "ordinary": sum(x["ordinary"]["success"] for x in rows),
        "soft": sum(x["soft"]["success"] for x in rows),
        "detours": sum(x["diverted"] for x in rows),
        "verified": sum(x["verified"] for x in rows),
    }


def evaluate(job):
    folder, size, stage = job
    torch.set_num_threads(1)
    actor = load(folder, size, stage)
    out = folder / size
    rail = []
    with (out / f"{stage}-shutter.jsonl").open("w") as f:
        for seed in range(TEST_START, TEST_START + PAIRS):
            result = rail_comparison(actor, seed)
            print(json.dumps({"seed": seed, **result}, allow_nan=False), file=f, flush=True)
            rail.append(result)
    print(size, stage, rail_scores(rail), flush=True)
    hits, totals = Counter(), Counter()
    with (out / f"{stage}-composition.jsonl").open("w") as f:
        for cell in matrix(0, "diagnostic"):
            values = evaluate_pair(actor, cell, SEED, STARTS, overhead="low")
            row = {**asdict(cell), "seed": SEED, "held_out": cell.held_out(0), "results": values}
            print(json.dumps(row, default=torch.Tensor.tolist), file=f, flush=True)
            for key, (n, count) in score(cell, values, values).items():
                if key == "requires_change_joint":
                    continue  # The subset would depend on this checkpoint.
                hits[key] += n
                totals[key] += count
                if cell.held_out(0) and key == "diversion_joint":
                    hits["held_out_diversions"] += n
                    totals["held_out_diversions"] += count
    summary = {"shutter": rail_scores(rail), "composition": {k: [hits[k], n] for k, n in totals.items()}}
    (out / f"{stage}-summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return size, stage, summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("stage", choices=("warm", "final"))
    parser.add_argument("--sizes", nargs="+", choices=WIDTHS, default=list(WIDTHS))
    args = parser.parse_args()
    with ProcessPoolExecutor(len(args.sizes)) as pool:
        for record in pool.map(evaluate, [(args.folder, size, args.stage) for size in args.sizes]):
            print(record, flush=True)
