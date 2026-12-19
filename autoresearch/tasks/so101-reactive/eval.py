"""Frozen evaluation of the policy train.py saved: one episode per world on fresh starts, scenarios in equal shares.

The policy is loaded with train.py's `load_policy(path, device)`, which returns an object with
`act(observation) -> actions` (observation: the "policy" entry only, [n, 54]; actions [n, 6] in [-1, 1]) and
`reset(env_ids)` (called for worlds whose episode ended, before their next observation). The policy never sees the
"critic" entry.

Score per scenario: `roll` and `tip`, success (object at rest on the table, standing objects up, the arm still and
touching nothing else); `wobble` and `still`, success without ever touching the object (it needed nothing).
`reactive_score` is 100 times their mean. The held-out score uses starts drawn from the secret salt.
"""

from __future__ import annotations

import hashlib
import json
import os

import env as task_env
import torch
from elbows_sim.tasks.so101_reactive import SCENARIOS, STILL, WOBBLE
from train import load_policy

EPISODES = int(os.environ.get("AR_EVAL_EPISODES", "4096"))  # worlds, one episode each
VISIBLE_SEED = 20261218


@torch.no_grad()
def score(policy, seed: int) -> dict[str, float]:
    env = task_env.make_env(EPISODES, seed, task_env.eval_task_kwargs())
    observation = env.reset(seed=seed)
    policy.reset(torch.arange(EPISODES, device=env.device))
    done = torch.zeros(EPISODES, dtype=torch.bool, device=env.device)
    outcome = {key: torch.zeros(EPISODES, device=env.device) for key in ("success", "touched", "scenario", "fell")}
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
    scenario = outcome["scenario"].long()
    harmless = (scenario == WOBBLE) | (scenario == STILL)
    good = torch.where(harmless, outcome["success"] * (1 - outcome["touched"]), outcome["success"])
    stats = {}
    for index, name in enumerate(SCENARIOS):
        mask = scenario == index
        stats[f"{name}_score"] = 100 * good[mask].mean().item()
        stats[f"{name}_fell"] = 100 * outcome["fell"][mask].mean().item()
    stats["false_intervention"] = 100 * outcome["touched"][harmless].mean().item()
    stats["reactive_score"] = sum(stats[f"{name}_score"] for name in SCENARIOS) / len(SCENARIOS)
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
