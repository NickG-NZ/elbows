"""Evaluate train.py's policy, and the arm held at its start, on fresh tip starts of the frozen task (one episode per
world), at `$CEILING_LEVEL`'s actuators. Prints a JSON line `RESULT {...}`: success, fell and touched overall and by
fall direction (toward the arm's base, sideways, away; within 45 deg), object height and shape.

    AR_OUT_DIR=artifacts CEILING_LEVEL=ideal python eval_tip.py [--episodes 4096]
"""

from __future__ import annotations

import argparse
import json
import math
import os

import env as task_env
import torch
from elbows_sim.tasks.so101_catch_roll import body_z_axis
from elbows_sim.tasks.so101_reactive import BOX
from train import load_policy

SEED = 20261218  # eval.py's visible seed
HEIGHT_BANDS = ((0.12, 0.24), (0.24, 0.36), (0.36, 0.48), (0.48, 0.61))


class HeldArm:
    """The arm held where the episode started."""

    def __init__(self, env):
        self.env = env
        self.hold = env.sim.action_of(env.sim.joint_pos()).clone()

    def act(self, observation):
        return self.hold

    def reset(self, env_ids):
        self.hold[env_ids] = self.env.sim.action_of(self.env.sim.joint_pos()[env_ids])


@torch.no_grad()
def run(policy_factory, episodes: int) -> dict:
    env = task_env.make_env(episodes, SEED, task_env.eval_task_kwargs())
    observation = env.reset(seed=SEED)
    task, sim = env.task, env.sim
    state = task.object_state(sim).float()
    axis = body_z_axis(state[:, 3:7])
    heading = torch.nn.functional.normalize(axis[:, :2], dim=1)
    to_base = -torch.nn.functional.normalize(state[:, :2], dim=1)
    cosine = (heading * to_base).sum(1)
    limit = math.cos(math.radians(45))
    direction = torch.where(cosine > limit, 0, torch.where(cosine < -limit, 2, 1))
    height = 2 * task.half_extents[:, 2].float()
    box = task.shape == BOX
    policy = policy_factory(env)
    policy.reset(torch.arange(episodes, device=env.device))
    done = torch.zeros(episodes, dtype=torch.bool, device=env.device)
    outcome = {key: torch.zeros(episodes, device=env.device) for key in ("success", "touched", "fell")}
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

    def summary(mask: torch.Tensor) -> dict:
        count = int(mask.sum())
        if not count:
            return {"n": 0}
        return {"n": count, **{key: 100 * values[mask].mean().item() for key, values in outcome.items()}}

    everyone = torch.ones(episodes, dtype=torch.bool, device=env.device)
    groups = {"all": everyone}
    groups |= {f"dir_{name}": direction == k for k, name in enumerate(("toward", "sideways", "away"))}
    groups |= {f"height_{lo * 100:.0f}-{hi * 100:.0f}cm": (height >= lo) & (height < hi) for lo, hi in HEIGHT_BANDS}
    groups |= {"cylinder": ~box, "box": box}
    return {name: summary(mask) for name, mask in groups.items()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=4096)
    args = parser.parse_args()
    device = task_env.device()
    path = os.path.join(os.environ.get("AR_OUT_DIR", "artifacts"), "policy.pt")
    results = {"level": task_env.LEVEL, "episodes": args.episodes}
    results["policy"] = run(lambda env: load_policy(path, device), args.episodes)
    results["held"] = run(HeldArm, args.episodes)
    print("RESULT " + json.dumps(results), flush=True)


if __name__ == "__main__":
    main()
