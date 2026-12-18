"""Run both target requests from each held-out layout and score target choice separately from placement."""

import argparse
import json
from collections import defaultdict
from contextlib import nullcontext
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import torch
from varied_bc import load_policy
from varied_eval import rollout


def score_pair(model, pair, folder):
    torch.set_num_threads(1)
    net = load_policy(model)
    rows = []
    for r in pair:
        recording = nullcontext(None)
        if net.goal_cue == "mask" and r["pair_slot"] == 0:
            recording = imageio.get_writer(
                folder / f"{r['seed']}-{r['target']}.mp4", fps=30, codec="libx264", macro_block_size=1
            )
        with recording as video:
            result = rollout(net, r, video=video, stride=1, requested_target=r["target"])
        rows.append({"seed": r["seed"], "target": r["target"], "nearest_tray": r["nearest_tray"], **result})
    return net.goal_cue, rows


def summarize(rows):
    selected = [(r["closing"] or {}).get("nearest_block") == r["target"] for r in rows]
    errors = [r["closing"]["tool_to_expert_pinch_xy_mm"] for r in rows if r["closing"]]
    paired = defaultdict(list)
    for r, correct in zip(rows, selected, strict=True):
        paired[r["seed"]].append(correct)
    if any(len(v) != 2 for v in paired.values()):
        raise ValueError("Unmatched target requests")
    return {
        "layouts": len(paired),
        "requests": len(rows),
        "initial_estimate_nearest_requested": (
            sum(r["initial_estimate"]["nearest_block"] == r["target"] for r in rows)
            if all(r.get("initial_estimate") is not None for r in rows)
            else None
        ),
        "closed": len(errors),
        "selected_at_first_close": sum(selected),
        "both_selected_in_same_layout": sum(all(v) for v in paired.values()),
        "median_closing_error_mm": float(np.median(errors)) if errors else None,
        "lifted_requested": sum(r["first_airborne_tick"] is not None for r in rows),
        "placed_requested": sum(r["placed"] for r in rows),
        "placed_nearer": sum(r["placed"] and r["target"] == r["nearest_tray"] for r in rows),
        "placed_farther": sum(r["placed"] and r["target"] != r["nearest_tray"] for r in rows),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--one-pair", type=Path, required=True)
    folder = parser.parse_args().one_pair
    pair = json.loads((folder / "pair.json").read_text())
    if len(pair) != 2 or pair[0]["seed"] != pair[1]["seed"] or {r["target"] for r in pair} != set(pair[0]["objects"]):
        raise ValueError("Expected distinct requests on the same two-block layout")
    result = score_pair(folder / "policy.pt", pair, folder)
    (folder / "scores.json").write_text(json.dumps(result, allow_nan=False) + "\n")
