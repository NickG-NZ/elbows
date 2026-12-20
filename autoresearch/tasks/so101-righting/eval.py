"""Frozen evaluation of the policy train.py saved: one episode per world on fresh starts across all 5 shapes.

Contract with train.py: load_policy(path, device) returns an object with act(policy_obs) -> actions in [-1, 1]
and reset(env_ids). The policy only ever sees observation["policy"] (54 values), never "critic".

Primary metric `righting_score` (0-100): unweighted mean over the 5 shapes (`cylinder`, `box`, `cup`, `mug`, `bottle`)
of strict standing-free success (target +z axis within 10 deg of vertical, -z base on table, object at rest, arm still
and completely free of contact).
"""

from __future__ import annotations

import hashlib
import json
import os

import env as task_env
import torch
from train import load_policy

EPISODES = int(os.environ.get("AR_EVAL_EPISODES", "2048"))
VISIBLE_SEED = 20261220


@torch.no_grad()
def score(policy, seed: int) -> dict[str, float]:
    env = task_env.make_env(EPISODES, seed, task_env.eval_task_kwargs())
    observation = env.reset(seed=seed)
    policy.reset(torch.arange(EPISODES, device=env.device))
    done = torch.zeros(EPISODES, dtype=torch.bool, device=env.device)
    keys = ("success", "standing_free", "propped_upright", "upside_down", "fell_off", "shape")
    outcome = {key: torch.zeros(EPISODES, device=env.device) for key in keys}
    while not bool(done.all()):
        result = env.step(policy.act(observation["policy"]).clamp(-1, 1))
        observation = result.obs
        ended = (result.terminated | result.truncated).nonzero().squeeze(-1)
        if len(ended):
            episode = result.info["episode"]
            first = ~done[ended]
            for key, values in outcome.items():
                values[ended[first]] = episode[key][first].to(env.device)
            done[ended] = True
            policy.reset(ended)
    env.close()

    shapes = outcome["shape"].long()
    stats: dict[str, float] = {}
    shape_scores = []
    for idx, name in enumerate(task_env.RIGHT_SHAPES):
        mask = shapes == idx
        val = 100.0 * outcome["success"][mask].mean().item() if bool(mask.any()) else 0.0
        stats[f"{name}_score"] = val
        shape_scores.append(val)
    stats["standing_free"] = 100.0 * outcome["standing_free"].mean().item()
    stats["propped"] = 100.0 * outcome["propped_upright"].mean().item()
    stats["upside_down"] = 100.0 * outcome["upside_down"].mean().item()
    stats["fell_off"] = 100.0 * outcome["fell_off"].mean().item()
    stats["righting_score"] = sum(shape_scores) / len(shape_scores)
    return stats


def main() -> None:
    policy = load_policy(os.path.join(os.environ["AR_OUT_DIR"], "policy.pt"), task_env.device())
    for key, value in score(policy, VISIBLE_SEED).items():
        print(f"METRIC {key}={value:.3f}")
    salt = os.environ.get("AR_HOLDOUT_SALT")
    hidden_file = os.environ.get("AR_HIDDEN_METRICS_FILE")
    if salt and hidden_file:
        seed = int.from_bytes(hashlib.sha256(salt.encode()).digest()[:4], "little")
        with open(hidden_file, "w") as f:
            json.dump(score(policy, seed), f)


if __name__ == "__main__":
    main()
