"""Matched carry-interception PPO sweep from one shared warm checkpoint."""

import argparse
import json
import time
from dataclasses import asdict, replace
from pathlib import Path

import torch
from arm_exploration import ArmNoise, ArmRollout
from capacity_policy import INPUT, load
from carry import transfer
from carry_ppo import configuration, update
from composition import Pair, scenarios
from composition_ppo import collect, counts, learner, run_policy
from composition_warp import WarpRollouts

COUNT = 32
TRAIN = 172000
TEST = 182000
CELLS = tuple(
    Pair("pick_place", event, "box" if i % 2 == 0 else "cylinder")
    for i, event in enumerate(("roll", "diagonal", "slide") * 2)
)
SWEEP = {
    "base": None,
    **{f"s{int(1000 * std)}-t{ms}": ArmNoise(std, ms) for std in (0.03, 0.08) for ms in (0, 80, 240)},
}


def outcomes(cell, metrics):
    valid = ~metrics["sim_failed"]
    safe = metrics["in_progress"] & ~metrics["unsafe_release"] & valid
    return {
        "cases": counts(cell, metrics),
        "safe_stops": int((metrics["goal"] & safe)[:COUNT].sum()),
        "sim_failed": int((~valid).sum()),
    }


@torch.no_grad()
def evaluate_case(actor, pool, cell, seed):
    """Replay still commands in the disturbed world for candidate saves."""
    batch = scenarios(cell, COUNT, seed, overhead="low")
    quiet = torch.empty(len(batch[0]), COUNT, 6, device="cuda")

    def record(tick, obs):
        action = actor(obs)
        quiet[tick] = action[-COUNT:].clamp(-1, 1)
        return action

    def simulate(policy):
        return run_policy(cell, batch, seed, policy, device="cuda", simulate_fn=pool.simulate)

    result = simulate(record)
    joint = result["joint"] & ~result["sim_failed"]
    verified = joint[:COUNT] & joint[-COUNT:]
    if verified.any():
        replay = simulate(lambda tick, obs: quiet[tick].repeat(4, 1))
        if replay["sim_failed"][:COUNT].any():
            raise RuntimeError("Failed quiet-command replay")
        verified &= ~replay["protected"][:COUNT]
    row = {**asdict(cell), "seed": seed, **outcomes(cell, result), "verified": int(verified.sum())}
    return row


def evaluate(actor, pool, path):
    """Noise-free rollouts on fresh starts."""
    with path.open("x") as log:
        for i, cell in enumerate(CELLS):
            row = evaluate_case(actor, pool, cell, TEST + i)
            print(json.dumps(row), file=log, flush=True)
            print(path.stem, cell, row["safe_stops"], row["verified"], flush=True)


def train(source: Path, out: Path, variant: str, seed: int):
    out.mkdir(parents=True, exist_ok=False)
    noise = SWEEP[variant]
    steps = len(transfer())
    cfg = replace(
        configuration(1e-6, 0.003, 0), rollout_steps=steps, total_steps=steps * COUNT * 4 * len(CELLS), minibatches=16
    )
    actor = load(source, "large", "warm").cuda()
    torch.manual_seed(seed)
    model, optimizer = learner(actor, cfg, obs_dim=INPUT)
    info = {
        "source": source.name,
        "variant": variant,
        "seed": seed,
        "test": TEST,
        "count": COUNT,
        "gate_nominal": True,
        "noise": asdict(noise) if noise else None,
        "ppo": asdict(cfg),
        "device": torch.cuda.get_device_name(),
    }
    (out / "config.json").write_text(json.dumps(info, indent=2) + "\n")
    pool = WarpRollouts()
    try:
        with (out / "train.jsonl").open("x") as log:
            for i, cell in enumerate(CELLS):
                start = time.perf_counter()
                torch.manual_seed(seed + i)
                data, metrics = collect(
                    model,
                    cell,
                    seed + i,
                    COUNT,
                    fold=0,
                    overhead="low",
                    simulate_fn=pool.simulate,
                    obs_dim=INPUT,
                    gate_nominal=True,
                    exploration=noise,
                )
                starts = metrics.pop("policy_start")
                row = {**asdict(cell), "seed": seed + i, **outcomes(cell, metrics)}
                if isinstance(data, ArmRollout):
                    row["triggered"] = (data.onset < steps).view(4, COUNT).sum(1).tolist()
                # Preserve every clean stop, including those where the rest of the job failed.
                for j in (metrics["goal"][:COUNT] & ~metrics["sim_failed"][:COUNT]).nonzero().flatten().tolist():
                    torch.save(data.actions[:, j].cpu().contiguous(), out / f"stop-{seed + i}-{j}.pt")
                stats = update(model, optimizer, data, cfg, 0.0, [], torch.Generator(), starts=starts)
                row.update(seconds=time.perf_counter() - start, **stats)
                print(json.dumps(row, allow_nan=False), file=log, flush=True)
                stop = row["cases"]["stop"]
                print(
                    variant,
                    i + 1,
                    cell,
                    "clean / goal / safe / joint / unsafe",
                    stop["clean_touch"],
                    stop["goal"],
                    row["safe_stops"],
                    stop["joint"],
                    stop["unsafe_release"],
                    "kl",
                    stats["kl"],
                    flush=True,
                )
        torch.save(actor.state_dict(), out / "final.pt")
        evaluate(actor, pool, out / "test.jsonl")
        if variant == "base":
            evaluate(load(source, "large", "warm").cuda(), pool, out / "warm.jsonl")
    finally:
        pool.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("variant", choices=SWEEP)
    parser.add_argument("--seed", type=int, default=TRAIN)
    args = parser.parse_args()
    if set(range(args.seed, args.seed + len(CELLS))) & set(range(TEST, TEST + len(CELLS))):
        parser.error("Training starts overlap held-out starts")
    torch.set_num_threads(1)
    torch.distributions.Distribution.set_default_validate_args(False)
    train(args.source, args.out, args.variant, args.seed)
