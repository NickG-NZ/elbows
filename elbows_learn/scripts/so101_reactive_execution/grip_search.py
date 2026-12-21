"""Fit the jaw correction on conflicting open requests while keeping the learned brace fixed."""

import argparse
import json
from pathlib import Path

import torch
from carry import RELEASE, Trials, score, simulate, transfer
from carry_search import launches, rank_candidates
from torch import Tensor

CONDITIONS = ("nominal", "during_brace", "during_descent")


def request_plans(trials: Trials, seed: int) -> Tensor:
    """Repeat each launch with no conflict, an opening near the push and one during descent."""
    n = len(trials.tick)
    rng = torch.Generator().manual_seed(seed)
    brace = trials.tick + torch.randint(-10, 11, (n,), generator=rng)
    descent = RELEASE - torch.randint(6, 57, (n,), generator=rng)
    plan = transfer()[:, None, None, :].repeat(1, len(CONDITIONS), n, 1)
    time = torch.arange(len(plan))[:, None]
    for i, start in enumerate((brace, descent), 1):
        end = start + torch.randint(25, 51, (n,), generator=rng)
        plan[:, i, :, 5].masked_fill_((time >= start) & (time < end), 0.5)
    return plan.flatten(1, 2)


def compare(trials: Trials, seed: int, pan: Tensor, gains: Tensor) -> dict[str, Tensor]:
    batch = trials.repeat(len(CONDITIONS) * len(gains))
    plans = request_plans(trials, seed)
    log = simulate(
        batch,
        pan.expand(len(batch.tick), -1),
        plan=plans.repeat(1, len(gains), 1),
        grip_gain=gains.repeat_interleave(plans.size(1)),
    )
    metrics = score(batch, log)
    return {k: v.view(len(gains), len(CONDITIONS), -1) for k, v in metrics.items()}


def select_gain(gains: Tensor, rewards: Tensor, unsafe: Tensor) -> float:
    """Prefer the middle tested gain in a tie, avoiding extremes of a flat optimum."""
    best = rank_candidates(rewards, unsafe)[0]
    counts = unsafe.sum(1)
    returns = rewards.mean(1)
    tied = (counts == counts[best]) & torch.isclose(returns, returns[best], atol=1e-6, rtol=0)
    return float(gains[tied].median())


def train(output: Path, pan: Tensor) -> float:
    # One scalar, so we can evaluate the entire grid on matched outcomes.
    gains = torch.arange(-60, 61, 10, dtype=torch.float32)
    metrics = compare(launches(101, 8), 102, pan, gains)
    unsafe = metrics["unsafe_release"].flatten(1)
    rewards = metrics["reward"].flatten(1)
    record = {
        "grip_gain": select_gain(gains, rewards, unsafe),
        "candidates": gains.tolist(),
        "unsafe": unsafe.sum(1).tolist(),
        "delivery": metrics["delivery"].sum((1, 2)).tolist(),
        "success": metrics["success"].sum((1, 2)).tolist(),
        "returns": rewards.mean(1).tolist(),
    }
    print(json.dumps(record), flush=True)
    (output / "grip.json").write_text(json.dumps(record, indent=2) + "\n")
    return record["grip_gain"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--policy", type=Path, default=Path(__file__).with_name("carry_policy.json"))
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--count", type=int, default=32)
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    policy = json.loads(args.policy.read_text())
    pan = torch.tensor(policy["weights"])
    if args.train:
        policy["grip_gain"] = train(args.output, pan)
        (args.output / "grip_policy.json").write_text(json.dumps(policy, indent=2) + "\n")
    elif "grip_gain" not in policy:
        parser.error("This shoulder policy has no jaw gain. Supply --train to fit it.")
    gain = policy["grip_gain"]
    gains = torch.tensor([0.0, gain])
    result = compare(launches(9109, args.count), 9110, pan, gains)
    torch.save(result, args.output / "grip_eval.pt")
    for i, g in enumerate(gains):
        for j, label in enumerate(CONDITIONS):
            print(float(g), label, {k: int(v[i, j].sum()) for k, v in result.items() if v.dtype == torch.bool})
