"""Compare matched composition episodes under the original reward and the protection gate."""

import argparse
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from capacity_evaluate import SPLITS
from composition import Pair, matrix
from composition_ppo import cases

OUTCOMES = ("both", "nominal_only", "goal_only", "neither", "unsafe_release")
Episodes = dict[tuple[Pair, str, int], str]


def outcome(metrics: dict[str, list[bool]], i: int) -> str:
    """The unsupported release overrides even a successful object outcome."""
    if "unsafe_release" in metrics and metrics["unsafe_release"][i]:
        return "unsafe_release"
    if metrics["joint"][i]:
        return "both"
    if metrics["nominal"][i]:
        return "nominal_only"
    return "goal_only" if metrics["goal"][i] else "neither"


def read(path: Path) -> Episodes:
    """Reject different starts, missing cases, duplicate cells and inconsistent joint outcomes."""
    _, _, seed, count = SPLITS["credit"]
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    episodes = {}
    for pair, row in zip(matrix(0, "diagnostic"), rows, strict=True):
        if row["seed"] != seed or any(row[k] != v for k, v in asdict(pair).items()):
            raise ValueError(f"Expected {pair} on seed {seed} in {path}")
        names = cases(pair)
        if set(row["results"]) != set(names):
            raise ValueError(f"Missing or unexpected control for {pair}")
        for name in names:
            metrics = row["results"][name]
            if any(len(values) != count for values in metrics.values()):
                raise ValueError(f"Expected {count} starts for {pair}")
            for i in range(count):
                if metrics["joint"][i] != (metrics["goal"][i] and metrics["nominal"][i]):
                    raise ValueError(f"Inconsistent joint outcome for {pair}")
                episodes[pair, name, i] = outcome(metrics, i)
    return episodes


def transitions(before: Episodes, after: Episodes) -> dict[str, dict[str, dict[str, int]]]:
    """Rows are original outcomes and columns are outcomes with the gate."""
    if before.keys() != after.keys():
        raise ValueError("Mismatched scenarios")
    tables = {"disturbance": Counter(), "control": Counter()}
    for key, original in before.items():
        pair, name, _ = key
        table = tables["disturbance" if name == cases(pair)[0] else "control"]
        table[original, after[key]] += 1
    return {group: {a: {b: table[a, b] for b in OUTCOMES} for a in OUTCOMES} for group, table in tables.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path, help="Composition JSONL file from the credit split")
    parser.add_argument("gated", type=Path)
    args = parser.parse_args()
    print(json.dumps(transitions(read(args.original), read(args.gated)), indent=2))
