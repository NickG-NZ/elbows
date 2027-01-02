"""Outcome-only PPO across all five nominal plans, optionally with progressively earlier handoffs."""

import argparse
import json
import time
from copy import deepcopy
from dataclasses import asdict, replace
from pathlib import Path

import torch
from capacity_policy import INPUT, WIDTHS, load, shutter
from carry_ppo import configuration, update
from composition import FIXTURES
from composition_ppo import collect, counts, learner, schedule
from composition_warp import WarpRollouts
from cord_train import STEPS, TRAIN_START
from cord_trials import pair as shutters
from elbows_learn.rl.ppo_training import Rollout

SEED = 60001
CYCLES = 6
COUNT = 16
SHUTTER_PAIRS = 4
# First three cycles only. All remaining cycles start with the learner at reset.
# (offset in ticks from disturbance, shutter displacement in metres)
HANDOFFS = ((12, 0.112), (0, 0.050), (-90, 0.010))


def shutter_reward(result: dict, *, gate_nominal: bool) -> float:
    """Remove only the closure point on a failed descent. Preserve all physical penalties."""
    missed_goal = result["closed"] and not result["success"]
    return result["reward"] - float(gate_nominal and missed_goal)


@torch.no_grad()
def collect_shutter(
    model,
    start: int,
    pairs: int,
    *,
    reference=None,
    handoff_m: float | None = None,
    masked_pair: int | None = None,
    gate_nominal: bool = False,
):
    """Sample the suffix on policy. A missed handoff contributes no samples."""
    if masked_pair is not None and (masked_pair not in range(pairs) or handoff_m is not None):
        raise ValueError("Mask one complete pair from reset")
    device = model.log_std.device
    data = Rollout.allocate(STEPS, 2 * pairs, INPUT, 6, device)
    std = model.log_std.exp()
    noise = torch.randn(STEPS, 2 * pairs, 6) * std.cpu()
    results = []
    for i in range(2 * pairs):
        trial = shutters(start + i // 2)[i % 2]
        obs, actions, _, result = shutter(
            trial,
            actor=model.actor,
            noise=noise[:, i],
            reference=reference,
            handoff_m=handoff_m,
            mask_rail=i // 2 == masked_pair,
        )
        data.observations[:, i].copy_(obs)
        data.actions[:, i].copy_(actions)
        data.rewards[-1, i] = shutter_reward(result, gate_nominal=gate_nominal)
        results.append(result)
    data.dones[-1] = 1
    obs = data.observations.flatten(0, 1)
    data.values.copy_(model.value(obs).view(STEPS, -1))
    starts = torch.tensor([r.get("policy_start", 0) for r in results])
    live = torch.arange(STEPS, device=device)[:, None] >= starts.to(device)
    old = torch.distributions.Normal((data.actions - noise.to(device))[live], std)
    data.log_probs[live] = old.log_prob(data.actions[live]).sum(-1)
    if not torch.allclose(model.actor(obs).view_as(data.actions)[live], old.mean, atol=2e-5, rtol=1e-5):
        raise RuntimeError("Inconsistent rollout and update action means")
    if not all(torch.isfinite(t).all() for t in vars(data).values() if t is not None):
        raise RuntimeError("Non-finite shutter rollout")
    return data, results, starts


def train(
    folder: Path,
    size: str,
    *,
    reverse: bool = False,
    snapshots: bool = False,
    gate_nominal: bool = False,
    seed_offset: int = 0,
):
    out = folder / size
    fit = json.loads((out / "fit.json").read_text())
    if fit["size"] != size or fit["data"]["overhead"] != "low":
        raise ValueError("Incompatible warm start")
    cfg = replace(configuration(1e-6, 0.003, 0), minibatches=8)
    actor = load(folder, size, "warm").cuda()
    reference = deepcopy(actor).requires_grad_(False) if reverse else None
    torch.manual_seed(SEED + seed_offset)
    model, optimizer = learner(actor, cfg, obs_dim=INPUT)
    pool = WarpRollouts()
    batches = schedule(0, CYCLES)
    per_cycle = len(batches) // CYCLES
    steps = 0
    horizons = set()
    started = time.perf_counter()
    try:
        with (out / "train.jsonl").open("x") as log:
            for cycle in range(CYCLES):
                handoff, distance = HANDOFFS[cycle] if reverse and cycle < len(HANDOFFS) else (None, None)
                for index in range(per_cycle + 1):
                    start = time.perf_counter()
                    starts = None
                    if index == per_cycle:
                        seed = TRAIN_START + seed_offset + cycle * SHUTTER_PAIRS
                        torch.manual_seed(seed)
                        data, results, starts = collect_shutter(
                            model,
                            seed,
                            SHUTTER_PAIRS,
                            reference=reference,
                            handoff_m=distance,
                            gate_nominal=gate_nominal,
                        )
                        row = {"task": "shutter", "outcomes": results, "sim_failed": 0, "handoff_m": distance}
                    else:
                        i = cycle * per_cycle + index
                        pair = batches[i]
                        seed = SEED + seed_offset + i
                        # Networks consume different numbers of draws at construction.
                        torch.manual_seed(seed)
                        resistance = (1, 4, 16)[cycle // 2] if pair.task in FIXTURES else 1
                        data, metrics = collect(
                            model,
                            pair,
                            seed,
                            COUNT,
                            fold=0,
                            overhead="low",
                            resistance=resistance,
                            simulate_fn=pool.simulate,
                            obs_dim=INPUT,
                            reference=reference,
                            handoff=handoff,
                            match_draws=reverse,
                            gate_nominal=gate_nominal,
                        )
                        starts = metrics.pop("policy_start", None)
                        row = {
                            **asdict(pair),
                            "resistance": resistance,
                            "handoff_ticks": handoff,
                            "cases": counts(pair, metrics),
                            "sim_failed": int(metrics["sim_failed"].sum()),
                        }
                    torch.cuda.synchronize()
                    row["reward_sum"] = data.rewards.sum().item()
                    collected = time.perf_counter()
                    stats = update(
                        model,
                        optimizer,
                        data,
                        replace(cfg, rollout_steps=len(data.rewards)),
                        0.0,
                        [],
                        torch.Generator(),
                        starts=starts,
                    )
                    torch.cuda.synchronize()
                    ended = time.perf_counter()
                    steps += data.rewards.numel()
                    horizons.add(len(data.rewards))
                    row.update(
                        cycle=cycle + 1,
                        seed=seed,
                        rollout_steps=len(data.rewards),
                        steps=data.rewards.numel(),
                        start_ticks=starts.tolist() if starts is not None else None,
                        roll_s=collected - start,
                        update_s=ended - collected,
                        **stats,
                    )
                    print(json.dumps(row, allow_nan=False), file=log, flush=True)
                    print(
                        size, cycle + 1, row["task"], row.get("event"), stats["kl"], round(ended - start, 2), flush=True
                    )
                name = f"cycle-{cycle + 1}.pt" if snapshots else "latest.pt"
                torch.save(actor.state_dict(), out / name)
                print("Saved", name, flush=True)
        torch.save(actor.state_dict(), out / "final.pt")
        info = {
            "size": size,
            "device": torch.cuda.get_device_name(),
            "seed": SEED + seed_offset,
            "shutter_seed": TRAIN_START + seed_offset,
            "gate_nominal": gate_nominal,
            "cycles": CYCLES,
            "reverse": reverse,
            "total_steps": steps,
            "seconds": time.perf_counter() - started,
            "count": COUNT,
            "shutter_pairs": SHUTTER_PAIRS,
            "config": {**asdict(cfg), "total_steps": steps, "rollout_steps": sorted(horizons)},
        }
        (out / "ppo.json").write_text(json.dumps(info, indent=2) + "\n")
    finally:
        pool.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("size", choices=WIDTHS)
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--snapshots", action="store_true")
    parser.add_argument("--gate-nominal", action="store_true", help="Withhold nominal credit on failed protection")
    parser.add_argument("--seed-offset", type=int, default=0, help="Shift PPO and both scenario seed ranges together")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.distributions.Distribution.set_default_validate_args(False)
    train(
        args.folder,
        args.size,
        reverse=args.reverse,
        snapshots=args.snapshots,
        gate_nominal=args.gate_nominal,
        seed_offset=args.seed_offset,
    )
