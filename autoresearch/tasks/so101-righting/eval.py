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
import math
import os

import env as task_env
import torch
from train import load_policy

EPISODES = int(os.environ.get("AR_EVAL_EPISODES", "2048"))
VISIBLE_SEED = 20261220
EXAMPLES_PER_SHAPE = int(os.environ.get("AR_EXAMPLES_PER_SHAPE", "5"))


def _pick_diverse_examples(
    snapshot: dict[str, torch.Tensor | None],
    outcome: dict[str, torch.Tensor],
    seed: int,
    per_shape: int,
) -> dict:
    """Select up to `per_shape` diverse successful episodes per shape from the visible eval batch."""
    shapes = outcome["shape"].long().cpu()
    success = outcome["success"].cpu() > 0.5
    half_extents = snapshot["half_extents"]
    obj_state = snapshot["object_state"]
    assert half_extents is not None and obj_state is not None

    episodes: list[dict] = []
    counts: dict[str, int] = {}
    for shape_idx, name in enumerate(task_env.RIGHT_SHAPES):
        candidates = ((shapes == shape_idx) & success).nonzero().squeeze(-1).tolist()
        if shape_idx in (task_env.CYLINDER, task_env.BOX):
            candidates.sort(key=lambda i: (float(half_extents[i, 2]), float(half_extents[i, 0]), i))
        else:
            candidates.sort(key=lambda i: (math.atan2(float(obj_state[i, 1]), float(obj_state[i, 0])), i))
        if len(candidates) <= per_shape:
            chosen = candidates
        elif per_shape <= 1:
            chosen = candidates[:per_shape]
        else:
            step = (len(candidates) - 1) / (per_shape - 1)
            chosen = [candidates[round(k * step)] for k in range(per_shape)]
        counts[name] = len(chosen)
        for env_id in chosen:
            ep_outcome = {
                "success": float(outcome["success"][env_id].item()),
                "standing_free": float(outcome["standing_free"][env_id].item()),
                "final_tilt_deg": float(outcome["final_tilt_deg"][env_id].item()),
                "final_speed": float(outcome["final_speed"][env_id].item()),
                "final_arm_speed": float(outcome["final_arm_speed"][env_id].item()),
                "length": int(outcome["length"][env_id].item()),
            }
            episodes.append(task_env.extract_episode_config(snapshot, env_id, outcome=ep_outcome))
    return {
        "task": "so101-righting",
        "eval_seed": seed,
        "eval_episodes": int(shapes.numel()),
        "per_shape_limit": per_shape,
        "counts": counts,
        "episodes": episodes,
    }


@torch.no_grad()
def score(policy, seed: int, *, save_examples_path: str | None = None) -> dict[str, float]:
    env = task_env.make_env(EPISODES, seed, task_env.eval_task_kwargs())
    snapshot: dict[str, torch.Tensor | None] | None = None
    if save_examples_path and EXAMPLES_PER_SHAPE > 0:
        observation, snapshot = task_env.reset_and_record(env, seed)
    else:
        observation = env.reset(seed=seed)
    policy.reset(torch.arange(EPISODES, device=env.device))
    done = torch.zeros(EPISODES, dtype=torch.bool, device=env.device)
    keys = (
        "success",
        "standing_free",
        "propped_upright",
        "upside_down",
        "fell_off",
        "shape",
        "final_tilt_deg",
        "final_speed",
        "final_arm_speed",
        "length",
    )
    outcome = {key: torch.zeros(EPISODES, device=env.device) for key in keys}
    while not bool(done.all()):
        result = env.step(policy.act(observation["policy"]).clamp(-1, 1))
        observation = result.obs
        ended = (result.terminated | result.truncated).nonzero().squeeze(-1)
        if len(ended):
            episode = result.info["episode"]
            first = ~done[ended]
            for key, values in outcome.items():
                values[ended[first]] = episode[key][first].to(env.device).float()
            done[ended] = True
            policy.reset(ended)
    env.close()

    if save_examples_path and snapshot is not None:
        payload = _pick_diverse_examples(snapshot, outcome, seed, EXAMPLES_PER_SHAPE)
        with open(save_examples_path, "w") as f:
            json.dump(payload, f, indent=2)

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
    out_dir = os.environ["AR_OUT_DIR"]
    policy = load_policy(os.path.join(out_dir, "policy.pt"), task_env.device())
    # Only record successful example configs on the main visible evaluation (not curve checkpoint evals or held-out).
    examples_path = None if "AR_EVAL_EPISODES" in os.environ else os.path.join(out_dir, "examples.json")
    for key, value in score(policy, VISIBLE_SEED, save_examples_path=examples_path).items():
        print(f"METRIC {key}={value:.3f}")
    salt = os.environ.get("AR_HOLDOUT_SALT")
    hidden_file = os.environ.get("AR_HIDDEN_METRICS_FILE")
    if salt and hidden_file:
        seed = int.from_bytes(hashlib.sha256(salt.encode()).digest()[:4], "little")
        with open(hidden_file, "w") as f:
            json.dump(score(policy, seed), f)


if __name__ == "__main__":
    main()
