"""Score an ACT checkpoint on paired target requests from reset in the common placement simulator."""

import argparse
import json
from pathlib import Path

import torch
from act_policy import ACTController
from target_pair_eval import summarize
from varied_eval import rollout


def score(root, checkpoint, split="test", *, ensemble=0.01, seed=None, device="cpu"):
    rows = [
        r
        for r in json.loads((root / "manifest.json").read_text())
        if r["split"] == split and (seed is None or r["seed"] == seed)
    ]
    if not rows:
        raise ValueError("No matching target requests")
    torch.set_num_threads(1)
    net = ACTController(checkpoint, ensemble, device=device)
    scores = []
    for row in rows:
        result = rollout(net, row, stride=1, requested_target=row["target"])
        scores.append({k: row[k] for k in ("seed", "target", "nearest_tray")} | result)
        print(
            f"scene {row['seed']}, target {row['target']}: lifted={result['first_airborne_tick'] is not None}, placed={result['placed']}",
            flush=True,
        )
    return scores


def report(rows, ensemble):
    rows = sorted(rows, key=lambda x: (x["seed"], x["target"]))
    if len({(r["seed"], r["target"]) for r in rows}) != len(rows):
        raise ValueError("Duplicate rollout results")
    return {"temporal_ensemble_coeff": ensemble, "summary": summarize(rows), "trials": rows}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--split", choices=("train", "validation", "test"), default="test")
    p.add_argument("--seed", type=int)
    p.add_argument("--ensemble-coeff", type=float, default=0.01)
    p.add_argument("--latest", action="store_true", help="Execute only the newest plan's first action every tick")
    a = p.parse_args()
    coefficient = None if a.latest else a.ensemble_coeff
    rows = score(a.root, a.checkpoint, a.split, ensemble=coefficient, seed=a.seed)
    a.output.write_text(json.dumps(report(rows, coefficient), indent=2, allow_nan=False) + "\n")
