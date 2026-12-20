"""Editable training settings. Save the final token actor after a sustained period of outcome-only PPO."""

import os
from dataclasses import replace
from pathlib import Path

import env
import torch
from elbows_learn.rl import train_ppo
from elbows_learn.rl.recipes import RECIPES
from motions import TRAIN_CLIPS


def train(seed: int, budget_s: float, out: Path) -> None:
    recipe = RECIPES["so101_tracking_token_ppo"]
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    config = replace(
        recipe.ppo,
        total_steps=1_000_000_000,
        max_minutes=budget_s / 60,
        eval_every=0,
        critic_max_grad_norm=0.1,
    )
    worlds = env.make_env(recipe.num_envs, seed, bank_size=4096 if config.imitation_updates else TRAIN_CLIPS)

    def checkpoint(policy, name):
        if name == "imitation":
            policy.save(out / "imitation.pt")
            worlds.task.refresh(seed + 1_000_000, TRAIN_CLIPS)

    try:
        result = train_ppo(
            worlds,
            config,
            checkpoint=checkpoint,
            log=lambda row: print(row, flush=True) if row["iter"] % 20 == 0 else None,
        )
        fade = config.imitation_fade_iterations if config.imitation_coef else 0
        pure = result.iterations - fade
        if config.imitation_weight(result.iterations) != 0:
            raise RuntimeError("Expert supervision must end before the final checkpoint")
        if result.stop_reason == "non-finite loss" or pure < 120:
            raise RuntimeError(f"Insufficient outcome-only training ({pure} iterations, {result.stop_reason})")
        result.policy.save(out / "policy.pt", iterations=result.iterations, outcome_iterations=pure)
    finally:
        worlds.close()


if __name__ == "__main__":
    train(int(os.environ["AR_SEED"]), float(os.environ["AR_TIME_BUDGET"]), Path(os.environ["AR_OUT_DIR"]))
