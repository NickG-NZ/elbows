"""Prepare one shared demonstration split for all controller sizes."""

import argparse
from pathlib import Path

import torch
from capacity_policy import shutter
from composition_clone import cache, demonstrations
from composition_policy import CompositionActor
from cord_shutter import nominal
from cord_train import DEMO_SEEDS
from cord_trials import pair


@torch.no_grad()
def prepare(tracker: Path, data: Path, examples: Path):
    base = CompositionActor.from_tracker(tracker)
    groups, info = demonstrations(data, 0)
    if info["overhead"] != "low":
        raise ValueError("Expected fold 0 low-route demonstrations")
    cached = {name: cache(base, batch) for name, batch in zip(info["sampling_groups"], groups, strict=True)}
    demos = torch.load(examples, weights_only=True, map_location="cpu")
    if not demos or not set(demos).issubset(DEMO_SEEDS):
        raise ValueError("Use the verified shutter training split")
    rail = {"save": [], "reaction": [], "control": []}
    for seed, (_, _, plan, targets) in sorted(demos.items()):
        ordinary, soft = pair(seed)
        torch.testing.assert_close(nominal(ordinary), plan, rtol=0, atol=0)
        for trial, labels, group in ((ordinary, targets, "save"), (soft, plan, "control")):
            x, u, _, outcome = shutter(trial, teacher=labels)
            if not outcome["success"] or outcome["caught"] != (group == "save"):
                raise ValueError(f"Failed to reproduce shutter demonstration {seed}")
            command, features = base.encode(x)
            rows = torch.cat([features, u - command], dim=1)
            rail[group].append(rows)
            if group == "save":
                first = int((targets - plan).abs().amax(-1).gt(1e-5).nonzero()[0, 0])
                rail["reaction"].append(rows[first : first + 100])
    for name, rows in rail.items():
        cached[f"shutter/{name}"] = torch.cat(rows)
    info["shutter_seeds"] = sorted(demos)
    info["sampling_groups"] = {name: len(g) for name, g in cached.items()}
    print(info["sampling_groups"], flush=True)
    return {"tracker": base.track.state_dict(), "norm": base.norm.state_dict(), "groups": cached, "info": info}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--tracker", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--examples", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    batch = prepare(args.tracker, args.data, args.examples)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("xb") as file:
        torch.save(batch, file)
