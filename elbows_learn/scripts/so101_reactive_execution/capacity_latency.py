"""Single-thread CPU forward latency, batch one. Excludes sensing, feature assembly and actuation."""

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch
from capacity_policy import WIDTHS, load, shutter
from cord_shutter import nominal
from cord_trials import pair


@torch.inference_mode()
def latency(actor, states, repeats=1000):
    for x in states[:100]:
        actor(x[None])
    samples = []
    for i in range(repeats):
        obs = states[i % len(states)][None]
        start = time.perf_counter_ns()
        actor(obs)
        samples.append((time.perf_counter_ns() - start) / 1e6)
    return {
        **dict(zip(("p50_ms", "p95_ms", "p99_ms"), np.percentile(samples, [50, 95, 99]), strict=True)),
        "over_20_ms": sum(t > 20 for t in samples),
        "samples": repeats,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--stage", default="final", choices=("warm", "final"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    trial = pair(31599)[0]
    states, *_ = shutter(trial, teacher=nominal(trial))
    result = {"platform": platform.platform(), "torch": torch.__version__, "threads": torch.get_num_threads()}
    for size in WIDTHS:
        result[size] = latency(load(args.folder, size, args.stage), states)
        print(size, result[size], flush=True)
    (args.folder / f"latency-{args.stage}.json").write_text(json.dumps(result, indent=2) + "\n")
