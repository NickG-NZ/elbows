"""Compare action means on fixed development states before the earliest shutter handoff."""

import argparse
import json
from pathlib import Path

import torch
from capacity_evaluate import SPLITS
from capacity_policy import RAIL_SCALE, STATE_DIM, load, shutter
from capacity_train import CYCLES, HANDOFFS
from cord_trials import pair


def prefix(obs, threshold):
    """Exclude the handoff observation and everything after it, including a possible rebound."""
    reached = (obs[:, STATE_DIM] >= RAIL_SCALE * threshold).nonzero()
    if not len(reached) or reached[0, 0] == 0:
        raise ValueError("Need a warm pull with a nonempty prefix and a measured handoff")
    return obs[: int(reached[0, 0])]


@torch.inference_mode()
def measure(warm: Path, runs: list[Path]):
    start, count, _, _ = SPLITS["dev"]
    baseline = load(warm, "large", "warm")
    threshold = min(distance for _, distance in HANDOFFS)
    # The two variants are physically identical before the damper engages.
    states = [prefix(shutter(pair(i)[0], actor=baseline)[0], threshold) for i in range(start, start + count)]
    x = torch.cat(states)
    means = baseline(x)
    results = {"threshold_m": threshold, "first_seed": start, "prefix_lengths": list(map(len, states)), "runs": {}}
    for run in runs:
        actor = load(run, "large", "warm")
        torch.testing.assert_close(actor(x), means, rtol=0, atol=0)
        history = []
        for cycle in range(1, CYCLES + 1):
            state = torch.load(run / "large" / f"cycle-{cycle}.pt", weights_only=True, map_location="cpu")
            actor.load_state_dict(state)
            delta = actor(x) - means
            history.append(
                {"cycle": cycle, "rmse": delta.square().mean().sqrt().item(), "max": delta.abs().max().item()}
            )
        results["runs"][run.name] = history
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("warm", type=Path)
    parser.add_argument("runs", type=Path, nargs="+")
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(measure(args.warm, args.runs), indent=2, allow_nan=False))
