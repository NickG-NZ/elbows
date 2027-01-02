"""Measure how much arm exploration moves the hand and lowers the forearm on matched CPU rolls."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from arm_exploration import ArmNoise, ArmRollout
from capacity_policy import INPUT, TRACK_DIM, load
from carry import Contacts
from carry_ppo import configuration
from composition import Pair, simulate
from composition_ppo import collect, learner

COUNT = 8
PAIR = Pair("pick_place", "roll", "box")


def clearance_sensor(sim):
    """Bound the vertical gap conservatively using world heights of the local collision boxes."""
    model = sim.model
    probe = Contacts(sim)
    arm = np.flatnonzero(probe.geoms == probe.forearm)
    post = probe.post
    compatible = (model.geom_contype[post] & model.geom_conaffinity[arm]) | (
        model.geom_conaffinity[post] & model.geom_contype[arm]
    )
    ids = np.append(arm[compatible != 0], post)
    if len(ids) < 2:
        raise ValueError("No compatible forearm collision geometries")
    boxes = model.geom_aabb[ids]

    def gap(data) -> float:
        vertical = data.geom_xmat[ids, 6:9]
        center = data.geom_xpos[ids, 2] + (vertical * boxes[:, :3]).sum(1)
        extent = (abs(vertical) * boxes[:, 3:]).sum(1)
        return (center - extent)[:-1].min() - (center + extent)[-1]

    return gap


def measure(model, noise: ArmNoise):
    heights = []

    def instrument(pair, plan, trials, crossing, act, **kwargs):
        gap = None

        def record(tick, sim, support):
            nonlocal gap
            if gap is None:
                gap = clearance_sensor(sim)
            heights.append([gap(d) for d in sim.datas[:COUNT]])
            return act(tick, sim, support)

        return simulate(pair, plan, trials, crossing, record, **kwargs)

    torch.manual_seed(71601)
    data, metrics = collect(
        model,
        PAIR,
        86514,
        COUNT,
        fold=0,
        overhead="low",
        gate_nominal=True,
        obs_dim=INPUT,
        simulate_fn=instrument,
        exploration=noise,
    )
    assert isinstance(data, ArmRollout)
    onset = data.onset[:COUNT]
    if not metrics["in_progress"][:COUNT].all() or (onset + noise.ticks >= len(heights)).any():
        raise ValueError("Expected a full burst starting during a carry")
    ticks = onset[None] + torch.arange(noise.ticks + 1)[:, None]
    worlds = torch.arange(COUNT)[None]
    hand = data.observations[ticks, worlds, TRACK_DIM : TRACK_DIM + 3]
    gap = torch.tensor(heights)[ticks, worlds]
    return onset, hand, gap, int(metrics["unsafe_release"][:COUNT].sum())


def compare(source: Path):
    actor = load(source, "large", "warm")
    model, _ = learner(actor, configuration(1e-6, 0.003, 0), obs_dim=INPUT)
    reference = None
    for std, tau in [(0.003, 0), (0.03, 240), (0.08, 0), (0.08, 240)]:
        onset, hand, gap, unsafe = measure(model, ArmNoise(std, tau))
        if reference is None:
            reference = onset, hand
        start, baseline = reference
        if not torch.equal(onset, start) or not torch.equal(hand[0], baseline[0]):
            raise ValueError("Unmatched motion before exploration")
        peak = (hand - baseline).norm(dim=-1).amax(dim=0)
        row = {
            "std": std,
            "tau_ms": tau,
            "count": COUNT,
            "median_peak_mm": 1000 * peak.quantile(0.5).item(),
            "min_vertical_gap_mm": 1000 * gap.min().item(),
            "unsafe": unsafe,
        }
        print(json.dumps(row), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    compare(args.source)
