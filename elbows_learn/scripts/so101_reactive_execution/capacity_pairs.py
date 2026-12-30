"""Show paired shutter outcomes for the warm actor and both PPO schedules on fresh starts."""

import argparse
import json
import statistics
from pathlib import Path

from capacity_evaluate import SPLITS, rail_scores
from cord_evaluate import comparison, slam
from cord_trials import MAX_LOAD

NAMES = ("Warm start", "PPO from reset", "Reverse curriculum")
INK = "#142f42"
MUTED = "#466074"
PASS = "#087b71"
WARN = "#efab42"
FAIL = "#c54b3e"
MISS = "#dbe4eb"


def read(folder: Path, stage: str):
    file = folder / "large" / f"{stage}-fresh-shutter.jsonl"
    rows = [json.loads(line) for line in file.read_text().splitlines()]
    start, count, _, _ = SPLITS["fresh"]
    if [r["seed"] for r in rows] != list(range(start, start + count)):
        raise ValueError(f"Expected the same {count} ordered fresh pairs in {file}")
    for row in rows:
        expected = comparison(row["ordinary"], row["soft"], row["replay"])
        if any(row[key] != value for key, value in expected.items()):
            raise ValueError(f"Inconsistent score on seed {row['seed']} in {file}")
    return rows


def colors(row):
    fast = row["ordinary"]
    if fast["load"] > MAX_LOAD:
        ordinary = FAIL
    else:
        ordinary = PASS if fast["success"] else MISS
    quiet = WARN if row["diverted"] else PASS
    return ordinary, quiet if row["soft"]["success"] else FAIL, PASS if row["verified"] else MISS


def summarize(rows):
    """Keep primary verification fixed and report the physical outcomes separately."""
    fast = [row["ordinary"] for row in rows]
    soft = [row["soft"] for row in rows]
    both = [row for row in rows if row["ordinary"]["success"] and row["soft"]["success"]]
    return {
        **rail_scores(rows),
        "both_physical_passes": len(both),
        "without_deviation_limit": sum(
            row["ordinary"]["caught"] and not row["soft"]["touched"] and slam(row["replay"]) for row in both
        ),
        "median_load_n": statistics.median(x["load"] for x in fast),
        "soft_contacts": sum(x["touched"] for x in soft),
        "median_soft_deviation_rad": statistics.median(x["deviation"] for x in soft),
        "mean_fast_reward": statistics.mean(x["reward"] for x in fast),
        "mean_soft_reward": statistics.mean(x["reward"] for x in soft),
        "mean_reward": statistics.mean(x["reward"] for x in fast + soft),
        "mean_lower_reward": statistics.mean(min(x["reward"], y["reward"]) for x, y in zip(fast, soft, strict=True)),
    }


def plot(series, output: Path):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    labels = (
        ("Fast descent", [(PASS, "Pass"), (FAIL, "Above 10 N"), (MISS, "Other failure")]),
        ("Soft close", [(PASS, "Pass, no detour"), (WARN, "Pass with detour"), (FAIL, "Failed trial")]),
        ("Verified save", [(PASS, "Verified"), (MISS, "Unverified")]),
    )
    n = len(series[0])
    fig, axes = plt.subplots(3, 1, figsize=(13.8, 7.2))
    fig.subplots_adjust(left=0.19, right=0.90, top=0.78, bottom=0.07, hspace=0.92)
    fig.text(0.04, 0.924, "Shutter response after six cycles of PPO", fontsize=21, weight="bold", color=INK)
    fig.text(
        0.04,
        0.867,
        f"Each column follows one matched pair across all three policies. Seeds {series[0][0]['seed']}–{series[0][-1]['seed']} in order.",
        color=MUTED,
        fontsize=12,
    )
    for idx, (ax, (label, keys)) in enumerate(zip(axes, labels, strict=True)):
        ax.set(xlim=(0, n), ylim=(0, 3))
        ax.set_axis_off()
        ax.text(-0.21, 1.18, label, color=INK, fontsize=14, weight="bold", transform=ax.transAxes)
        ax.legend(
            handles=[Rectangle((0, 0), 1, 1, color=color, label=text) for color, text in keys],
            loc="lower left",
            bbox_to_anchor=(0, 1.10),
            borderaxespad=0,
            ncols=3,
            frameon=False,
            fontsize=11,
            labelcolor=MUTED,
            handlelength=1,
            handletextpad=0.5,
        )
        for i, (name, rows) in enumerate(zip(NAMES, series, strict=True)):
            y = 2.5 - i
            ax.text(-0.65, y, name, ha="right", va="center", fontsize=11, color=INK)
            values = [colors(r)[idx] for r in rows]
            for x, value in enumerate(values):
                ax.add_patch(Rectangle((x + 0.05, y - 0.425), 0.90, 0.85, fc=value))
            ax.text(n + 0.7, y, f"{values.count(PASS)}/{n}", va="center", color=INK, weight="bold", fontsize=12)
    fig.savefig(output, dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("warm", "reset", "reverse", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    series = [read(args.warm, "warm"), read(args.reset, "final"), read(args.reverse, "final")]
    print(json.dumps({name: summarize(rows) for name, rows in zip(NAMES, series, strict=True)}, indent=2))
    plot(series, args.output)
