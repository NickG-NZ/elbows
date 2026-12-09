"""Plot training and validation metrics over epochs for the two LEGO action heads."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def plot(directory: Path):
    curves = json.loads((directory / "curves.json").read_text())
    report = json.loads((directory / "metrics.json").read_text())
    variants = {"observed_only": "Observations alone", "future_readout": "Observations + recorded future"}
    colors = {"train": "#406da2", "validation": "#b24821"}
    metrics = {"loss": "Normalized Huber loss", "arm_mae": "Arm command MAE", "gripper_mae": "Gripper command MAE"}
    fig, axes = plt.subplots(3, 2, figsize=(10.4, 8.3), sharex=True, sharey="row", layout="constrained")
    for col, (variant, label) in enumerate(variants.items()):
        histories = list(curves[variant].values())
        epochs = [v["epoch"] for v in histories[0]]
        chosen = report["selected_epochs"][variant]
        axes[0, col].set_title(f"{label}  ·  selected epoch {chosen}", fontsize=13)
        for row, (metric, name) in enumerate(metrics.items()):
            ax = axes[row, col]
            for split, color in colors.items():
                values = np.array([[e[split][metric] for e in c] for c in histories])
                ax.fill_between(epochs, values.min(0), values.max(0), color=color, alpha=0.12)
                ax.plot(epochs, values.mean(0), color=color, lw=1.7, label=split.capitalize())
            ax.axvline(report["metadata"]["reference_epoch"], color="0.4", lw=1.2, ls="--", label="Original epoch 35")
            ax.axvline(chosen, color="#2d756e", lw=1.4, ls=":", label="Validation selection")
            ax.grid(axis="y", alpha=0.18)
            ax.spines[["top", "right"]].set_visible(False)
            ax.set_xlim(0, epochs[-1])
            if col == 0:
                ax.set_ylabel(name)
            if row == 2:
                ax.set_xlabel("Training epoch")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=4, frameon=False)
    fig.suptitle("Single-camera LEGO training duration\nMean across three seeds, with seed range shaded", fontsize=15)
    fig.savefig(directory / "learning-curves.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    plot(parser.parse_args().directory)
