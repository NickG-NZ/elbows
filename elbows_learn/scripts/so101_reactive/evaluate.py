"""Score so101_reactive policies scenario by scenario, next to an arm held still.

For each scenario (rolling cylinder, falling pole, wobbling pole, object at rest) it runs the same starts for every
policy (same seed, same draws) and reports success, the object at rest (with the arm still moving or not), falls,
and how often the robot touched the object. Touching a wobble or an object at rest is a false intervention: both
need nothing.

usage: uv run python elbows_learn/scripts/so101_reactive/evaluate.py [--recipe so101_reactive_ppo_v1]
           [--episodes 256] [--seed 31] [--scenarios roll,pole,wobble,still] NAME=CHECKPOINT ...
"""

from __future__ import annotations

import argparse
import dataclasses

import torch
from elbows_learn.rl import MLPPolicy
from elbows_learn.rl.recipes import RECIPES
from elbows_sim.tasks.so101_reactive import SCENARIOS, ScenarioConfig, So101Reactive

from elbows_sim import TaskEnv, make_sim

COLUMNS = ("success", "object_rest", "fell", "touched")


def scenario_kwargs(task_kwargs: dict, scenario: str) -> dict:
    kwargs = dict(task_kwargs)
    config = kwargs.get("scenarios") or ScenarioConfig()
    if isinstance(config, dict):
        config = ScenarioConfig(**config)
    kwargs["scenarios"] = dataclasses.replace(config, weights={scenario: 1.0})
    return kwargs


@torch.no_grad()
def run(policy: MLPPolicy | None, task_kwargs: dict, episodes: int, seed: int) -> dict[str, float]:
    """Mean first-episode metrics over `episodes` envs; `policy` None holds the arm still."""
    task = So101Reactive(**task_kwargs)
    env = TaskEnv(task, make_sim("mujoco", task.scene, episodes, "cpu"), seed=seed)
    observation = env.reset(seed=seed)
    hold = env.sim.action_of(env.sim.joint_pos())
    done = torch.zeros(episodes, dtype=torch.bool)
    outcome = {key: torch.zeros(episodes) for key in COLUMNS}
    while not done.all():
        result = env.step(hold if policy is None else policy.act(observation))
        observation = result.obs
        episode = result.info.get("episode")
        for k, i in enumerate((result.terminated | result.truncated).nonzero().squeeze(-1).tolist()):
            if not done[i]:
                for key in COLUMNS:
                    outcome[key][i] = episode[key][k]
                done[i] = True
    env.close()
    return {key: values.mean().item() for key, values in outcome.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("policies", nargs="*", help="NAME=CHECKPOINT")
    parser.add_argument("--recipe", default="so101_reactive_ppo_v1")
    parser.add_argument("--episodes", type=int, default=256)
    parser.add_argument("--seed", type=int, default=31)
    parser.add_argument("--scenarios", default=",".join(SCENARIOS))
    args = parser.parse_args()
    task_kwargs = dict(RECIPES[args.recipe].task_kwargs)
    policies: dict[str, MLPPolicy | None] = {"held arm": None}
    for entry in args.policies:
        name, path = entry.split("=", 1)
        policies[name] = MLPPolicy.load(path)[0]
    print(f"{args.episodes} episodes per scenario, seed {args.seed}, {args.recipe}'s settings")
    print(f"{'scenario':8s} {'policy':24s} " + " ".join(f"{c:>12s}" for c in COLUMNS))
    for scenario in args.scenarios.split(","):
        kwargs = scenario_kwargs(task_kwargs, scenario)
        for name, policy in policies.items():
            stats = run(policy, kwargs, args.episodes, args.seed)
            print(f"{scenario:8s} {name:24s} " + " ".join(f"{stats[c]:12.1%}" for c in COLUMNS), flush=True)


if __name__ == "__main__":
    main()
