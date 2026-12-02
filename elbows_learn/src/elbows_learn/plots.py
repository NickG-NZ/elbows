"""Training plots: `plot_training(train.jsonl, reward.png)` draws a run's training episode return and, if it was
evaluated, its evaluation score over environment steps (success rate once any episode succeeds, else return),
marking the best checkpoint and why training stopped.
"""

from __future__ import annotations

import json
from pathlib import Path

from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter

SERIES = "#257de0"
TEXT = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e6e6e6"


def read_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def plot_training(log_path: Path, out_path: Path, stop_reason: str | None = None) -> Path:
    rows = read_rows(log_path)
    training = [row for row in rows if "ep_return" in row]
    evaluations = [row for row in rows if "eval_return" in row]
    # Success rate when it ever rose above zero; otherwise return, which then decided the best checkpoint.
    eval_key = "eval_success" if any(row.get("eval_success", 0) > 0 for row in evaluations) else "eval_return"
    panels = 2 if evaluations else 1
    figure = Figure(figsize=(8, 3 * panels))
    axes = figure.subplots(panels, 1, sharex=True, squeeze=False)
    style(axes[0][0], "Training episode return (stochastic policy)")
    axes[0][0].plot([row["steps"] for row in training], [row["ep_return"] for row in training], color=SERIES, lw=2)
    if evaluations:
        label = "Evaluation success rate (deterministic)" if eval_key == "eval_success" else "Evaluation return"
        evaluation_axis = axes[1][0]
        style(evaluation_axis, label)
        steps = [row["steps"] for row in evaluations]
        scores = [row[eval_key] for row in evaluations]
        evaluation_axis.plot(steps, scores, color=SERIES, lw=2, marker="o", markersize=4)
        if eval_key == "eval_success":
            evaluation_axis.set_ylim(-0.03, 1.03)
        best = [row for row in evaluations if row.get("eval_best")]
        if best:
            last_best = best[-1]
            evaluation_axis.scatter([last_best["steps"]], [last_best[eval_key]], s=80, color=SERIES, zorder=3)
            evaluation_axis.annotate(
                "best (policy.pt)",
                (last_best["steps"], last_best[eval_key]),
                textcoords="offset points",
                xytext=(6, -14),
                color=TEXT,
                fontsize=9,
            )
    if rows:
        final_steps = rows[-1]["steps"]
        reason = stop_reason or rows[-1].get("stop", "finished")
        for row_axes in axes:
            row_axes[0].axvline(final_steps, color=TEXT_SECONDARY, lw=1, ls="--")
        axes[0][0].set_title(
            f"stopped: {reason} at {format_steps(final_steps)} steps", loc="right", color=TEXT_SECONDARY, fontsize=9
        )
    axes[-1][0].set_xlabel("environment steps", color=TEXT_SECONDARY)
    axes[-1][0].xaxis.set_major_formatter(FuncFormatter(lambda steps, _: format_steps(steps)))
    figure.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(out_path, dpi=150)
    return out_path


def format_steps(steps: float) -> str:
    if abs(steps) >= 1e6:
        return f"{steps / 1e6:.1f}M"
    if abs(steps) >= 1e3:
        return f"{steps / 1e3:.0f}k"
    return f"{steps:.0f}"


def style(axis: Axes, title: str) -> None:
    axis.set_title(title, loc="left", color=TEXT, fontsize=11)
    axis.grid(True, color=GRID, lw=0.8)
    axis.set_axisbelow(True)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        axis.spines[side].set_color(GRID)
    axis.tick_params(colors=TEXT_SECONDARY, labelsize=9)
