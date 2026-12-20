"""Evaluate the final policy on distinct full motions. The actor receives no expert commands."""

import hashlib
import json
import os
from pathlib import Path

import env
import torch
from elbows_learn.rl import MLPPolicy
from elbows_sim.tasks.so101_motions import FAMILIES
from elbows_sim.tasks.so101_tracking import MOTION_DIM


@torch.no_grad()
def score(policy: MLPPolicy, seed: int, episodes: int = 64) -> dict[str, float]:
    stats = {}
    for family in FAMILIES:
        worlds = env.make_env(episodes, seed, family)
        try:
            x = worlds.reset(seed=seed)["policy"]
            pending = torch.ones(episodes, dtype=torch.bool, device=env.DEVICE)
            scores = torch.zeros(episodes, device=env.DEVICE)
            successes = torch.zeros_like(scores)
            for _ in range(worlds.spec.max_episode_steps):
                token = policy.encode_plan(x[:, :MOTION_DIM])
                result = worlds.step(policy.act_from_token(token, x[:, MOTION_DIM:]))
                x = result.obs["policy"]
                if "episode" in result.info:
                    ep = result.info["episode"]
                    ended = (result.terminated | result.truncated).nonzero().flatten()
                    first = pending[ended]
                    valid = (
                        (ep["contact"] == 0) & (ep["sim_failed"] == 0) & (ep["length"] == worlds.spec.max_episode_steps)
                    )
                    value = torch.where(valid, ep["return"] / ep["length"], 0.0)
                    scores[ended[first]] = value[first]
                    successes[ended[first]] = ep["success"][first]
                    pending[ended] = False
            stats[f"{family}_score"] = 100 * scores.mean().item()
            stats[f"{family}_passed"] = 100 * successes.mean().item()
        finally:
            worlds.close()
    stats["tracking_score"] = sum(stats[f"{family}_score"] for family in FAMILIES) / len(FAMILIES)
    return stats


if __name__ == "__main__":
    policy, meta = MLPPolicy.load(Path(os.environ["AR_OUT_DIR"]) / "policy.pt", env.DEVICE)
    if meta["outcome_iterations"] < 120:
        raise ValueError("Expected at least 120 PPO iterations after the expert weight reached zero")
    for name, value in score(policy, 20261220).items():
        print(f"METRIC {name}={value:.4f}")
    salt = os.environ.get("AR_HOLDOUT_SALT")
    hidden = os.environ.get("AR_HIDDEN_METRICS_FILE")
    if salt and hidden:
        seed = int.from_bytes(hashlib.sha256(salt.encode()).digest()[:4], "little")
        Path(hidden).write_text(json.dumps(score(policy, seed)))
