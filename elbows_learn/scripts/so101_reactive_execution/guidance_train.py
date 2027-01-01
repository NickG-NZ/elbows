"""Shutter-only PPO ablation on the shared controller, with optional paired rewards and condition dropout."""

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path

import torch
from capacity_policy import INPUT, RAIL, SharedActor, load
from capacity_train import collect_shutter
from carry_ppo import configuration, update
from composition_ppo import learner
from cord_train import STEPS
from torch import Tensor

ARMS = ("original", "paired", "dropout")
SEEDS = (160000, 161000)
UPDATES = 12
PAIRS = 4
BONUS = 1.0


def rail_only(actor: SharedActor) -> Tensor:
    """For Adam without weight decay, only the last 259 columns can change."""
    actor.requires_grad_(False)
    weight = actor.feedback.scene[0].weight.requires_grad_(True)

    def rail_gradient(grad):
        result = torch.zeros_like(grad)
        result[:, -RAIL:] = grad[:, -RAIL:]
        return result

    weight.register_hook(rail_gradient)
    return weight


def paired_bonus(rewards: Tensor, outcomes: list[dict], bonus: float) -> int:
    """Both independent trajectories receive the common bonus only for two physical passes."""
    if len(outcomes) != rewards.size(1) or len(outcomes) % 2:
        raise ValueError("Expected complete fast and soft pairs")
    passes = torch.tensor([o["success"] for o in outcomes], dtype=torch.bool, device=rewards.device)
    both = passes.reshape(-1, 2).all(1)
    rewards[-1] += bonus * both.repeat_interleave(2)
    return int(both.sum())


def train(source: Path, out: Path, arm: str, seed: int):
    out.mkdir(parents=True, exist_ok=False)
    actor = load(source, "large", "warm").cuda()
    weight = rail_only(actor)
    frozen = weight[:, :-RAIL].detach().clone()
    torch.manual_seed(seed)
    cfg = replace(
        configuration(1e-5, 0.003, 0), minibatches=8, rollout_steps=STEPS, total_steps=STEPS * 2 * PAIRS * UPDATES
    )
    model, optimizer = learner(actor, cfg, obs_dim=INPUT)
    mask_rng = torch.Generator().manual_seed(seed)
    bonus = 0.0 if arm == "original" else BONUS
    config = {
        "source": source.name,
        "arm": arm,
        "seed": seed,
        "bonus": bonus,
        "updates": UPDATES,
        "pairs": PAIRS,
        "trainable": weight.size(0) * RAIL,
        "device": torch.cuda.get_device_name(),
        "ppo": asdict(cfg),
    }
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    with (out / "train.jsonl").open("x") as log:
        for i in range(UPDATES):
            start = seed + PAIRS * i
            torch.manual_seed(start)
            masked = int(torch.randint(PAIRS, (), generator=mask_rng)) if arm == "dropout" else None
            data, outcomes, starts = collect_shutter(model, start, PAIRS, masked_pair=masked)
            successes = paired_bonus(data.rewards, outcomes, bonus)
            stats = update(model, optimizer, data, cfg, 0.0, [], torch.Generator(), starts=starts)
            if stats["samples"] != 2 * PAIRS * STEPS or not torch.equal(weight[:, :-RAIL], frozen):
                raise RuntimeError("Unexpected PPO samples or changes to non-rail weights")
            row = dict(update=i + 1, first_seed=start, masked_pair=masked, both=successes, outcomes=outcomes, **stats)
            print(json.dumps(row, allow_nan=False), file=log, flush=True)
            print(arm, seed, i + 1, successes, stats["kl"], flush=True)
    torch.save(weight.detach()[:, -RAIL:].cpu().contiguous(), out / "rail.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("arm", choices=ARMS)
    parser.add_argument("seed", type=int, choices=SEEDS)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.distributions.Distribution.set_default_validate_args(False)
    train(args.source, args.out, args.arm, args.seed)
