"""Fit a small temporal policy by the cross-entropy method, then compare it with the same servo tracker alone."""

import argparse
import json
from pathlib import Path

import torch
from carry import PARAMETERS, Trials, score, simulate


def launches(seed, count):
    rng = torch.Generator().manual_seed(seed)
    return Trials(torch.randint(238, 253, (count,), generator=rng), 0.176 + 0.044 * torch.rand(count, generator=rng))


def rank_candidates(rewards: torch.Tensor, unsafe_release: torch.Tensor) -> torch.Tensor:
    """Prefer fewer unsafe trials. Break ties by mean return on the shared launches."""
    by_return = rewards.mean(1).argsort(descending=True, stable=True)
    return by_return[unsafe_release.sum(1)[by_return].argsort(stable=True)]


def train(output, generations=10, seed=101):
    population = 12
    # All candidates in a generation see the same five pushes and one weak wobble.
    rng = torch.Generator().manual_seed(seed)
    mean = incumbent = torch.zeros(PARAMETERS)
    spread = torch.full_like(mean, 0.42)
    spread[-2:] = torch.tensor([1.0, 3.0])
    for generation in range(generations):
        candidates = mean + spread * torch.randn(population, PARAMETERS, generator=rng)
        candidates[0] = incumbent
        candidates[1] = mean
        launches_for_round = launches(seed + 1000 + generation, 5)
        trials = Trials(
            torch.cat([launches_for_round.tick, torch.tensor([245])]),
            torch.cat([launches_for_round.speed, torch.tensor([0.11])]),
        ).repeat(population)
        weights = candidates.repeat_interleave(6, dim=0)
        log = simulate(trials, weights)
        results = score(trials, log)
        rewards = results["reward"].view(population, 6)
        unsafe = results["unsafe_release"].view(population, 6)
        elites = rank_candidates(rewards, unsafe)[:4]
        incumbent = candidates[elites[0]].clone()
        mean = candidates[elites].mean(0)
        spread = (0.65 * candidates[elites].std(0) + 0.35 * spread).clamp_min(0.05)
        report = {
            "generation": generation,
            "returns": rewards.mean(1).tolist(),
            "unsafe_trials": unsafe.sum(1).tolist(),
            "weights": incumbent.tolist(),
        }
        print(json.dumps(report), flush=True)
        (output / "policy.json").write_text(json.dumps(report, indent=2) + "\n")


def evaluate(output, seed, count, policy):
    saved = json.loads(policy.read_text())
    weights = torch.tensor(saved["weights"])
    test = launches(seed, count)
    scenarios = Trials(test.tick.repeat(3), torch.cat([test.speed, test.speed * 0.52, torch.zeros(count)]))
    for name, w, gain in [
        ("baseline", torch.zeros_like(weights), 0.0),
        ("learned", weights, saved.get("grip_gain", 0.0)),
    ]:
        log = simulate(scenarios, w.expand(3 * count, -1), True, grip_gain=torch.full((3 * count,), gain))
        metrics = score(scenarios, log)
        torch.save(
            {
                "seed": seed,
                "weights": w,
                "grip_gain": gain,
                "tick": scenarios.tick,
                "speed": scenarios.speed,
                "log": log,
                "metrics": metrics,
            },
            output / f"{name}.pt",
        )
        for j, label in enumerate(("tip", "wobble", "still")):
            print(
                name,
                label,
                {k: int(v.view(3, -1)[j].sum()) for k, v in metrics.items() if v.dtype == torch.bool},
                flush=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    method = parser.add_mutually_exclusive_group()
    method.add_argument("--train", action="store_true", help="Fit a new shoulder policy with nominal jaw commands")
    method.add_argument("--policy", type=Path, default=Path(__file__).with_name("carry_policy.json"))
    parser.add_argument("--count", type=int, default=32)
    parser.add_argument("--seed", type=int, default=4099)
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    if args.train:
        train(args.output)
    evaluate(args.output, args.seed, args.count, args.output / "policy.json" if args.train else args.policy)
