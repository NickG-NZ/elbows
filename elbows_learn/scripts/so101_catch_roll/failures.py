"""Where so101_catch_roll policies fail: outcomes by episode condition, to see what limits success.

Runs each policy and a hold-still arm on the same starts (same seed, so the same draws) under a recipe's task
settings, then reports:
- each episode's outcome: success; object at rest but the arm not still (or touching something); object still moving;
  fell without the arm changing its path (missed: within 2 mm of the hold-still path); fell after a touch;
- which falls a held arm would also have suffered, and which rolls a held arm stops anyway;
- failure and fall rates by quartile of each drawn condition: time an untouched roll takes to reach the edge, roll
  speed, distance and bearing from the arm's base, heading (0: straight away from the base), size, mass, sliding
  friction, command delay and object observation delay.

With --object D,L,M,H the object is one real object instead of the recipe's random ones: diameter D and length L
(mm), mass M (g) and hollowness H (0 solid, 1 thin-walled; a ring with inner radius r_i and outer r_o has
H = (r_i / r_o)^2). Everything else (roll, delays, friction, bounce) is drawn as in the recipe.

usage: uv run python elbows_learn/scripts/so101_catch_roll/failures.py [--recipe so101_catch_roll_ppo_v8]
           [--object D,L,M,H] [--episodes 1024] [--seed 21] NAME=CHECKPOINT ...
"""

from __future__ import annotations

import argparse
import dataclasses
import math
from dataclasses import dataclass

import torch
from elbows_learn.rl import MLPPolicy
from elbows_learn.rl.recipes import RECIPES
from elbows_sim.tasks.so101_catch_roll import OBJECT, So101CatchRoll, SpawnConfig, distance_to_table_edge
from torch import Tensor

from elbows_sim import TaskEnv, make_sim

TOUCH_DISTANCE = 0.002  # m: a path further than this from the hold-still path was changed by the arm


@dataclass
class Episodes:
    conditions: dict[str, Tensor]  # name -> [episodes]
    outcome: dict[str, Tensor]  # the first episode's end-of-episode metrics, name -> [episodes]
    path: Tensor  # [steps, episodes, 3], NaN once the first episode ended


def conditions_of(env: TaskEnv) -> dict[str, Tensor]:
    """What was drawn for each env's current episode (MuJoCo CPU backend)."""
    sim, task = env.sim, env.task
    state = sim.body_state(OBJECT)
    position, velocity = state[:, :2], state[:, 7:9]
    speed = velocity.norm(dim=-1)
    direction = velocity / speed[:, None].clamp(min=1e-9)
    bearing = torch.atan2(position[:, 1], position[:, 0])
    heading = torch.atan2(direction[:, 1], direction[:, 0])
    object_slot = sim._contacts.geoms.index(sim._contacts.geoms_named(OBJECT)[0])
    return {
        "time to edge (s)": distance_to_table_edge(position, direction) / speed.clamp(min=1e-9),
        "roll speed (m/s)": speed,
        "distance from base (m)": position.norm(dim=-1),
        "|bearing| (deg)": bearing.abs().rad2deg(),
        "|heading off away| (deg)": torch.remainder(heading - bearing + math.pi, 2 * math.pi)
        .sub(math.pi)
        .abs()
        .rad2deg(),
        "radius (m)": task.object_shape[:, 0].cpu(),
        "half-length (m)": task.object_shape[:, 1].cpu(),
        "mass (kg)": task.object_shape[:, 2].cpu(),
        "hollowness": torch.as_tensor(sim._bodies[OBJECT].hollowness, dtype=torch.float32),
        "contact damping ratio": torch.as_tensor(sim._contacts.solref[:, object_slot, 1], dtype=torch.float32),
        "aimed at the arm": (torch.nn.functional.cosine_similarity(-position, velocity, dim=-1) > 0.9).float(),
        "sliding friction": torch.as_tensor(sim._contacts.friction[:, object_slot, 0], dtype=torch.float32),
        "command delay (ms)": torch.as_tensor(sim._delay_substeps * sim.scene.physics_dt * 1000, dtype=torch.float32),
        "object delay (ms)": task.object_delay.cpu().float() * sim.scene.control_dt * 1000,
    }


def run(policy: MLPPolicy | None, task_kwargs: dict, episodes: int, seed: int) -> Episodes:
    task = So101CatchRoll(**task_kwargs)
    env = TaskEnv(task, make_sim("mujoco", task.scene, episodes, "cpu"), seed=seed)
    obs = env.reset(seed=seed)
    conditions = conditions_of(env)
    hold = env.sim.action_of(env.sim.joint_pos())
    done = torch.zeros(episodes, dtype=torch.bool)
    outcome: dict[str, Tensor] = {}
    path = []
    for _ in range(task.max_episode_steps):
        path.append(torch.where(done[:, None], torch.nan, env.sim.body_state(OBJECT)[:, :3]))
        result = env.step(hold if policy is None else policy.act(obs))
        obs = result.obs
        episode = result.info.get("episode")
        for k, i in enumerate((result.terminated | result.truncated).nonzero().squeeze(-1).tolist()):
            if not done[i]:
                for key, values in episode.items():
                    outcome.setdefault(key, torch.full((episodes,), math.nan))[i] = float(values[k])
                done[i] = True
    env.close()
    return Episodes(conditions, outcome, torch.stack(path))


def categories(policy: Episodes, held: Episodes) -> dict[str, Tensor]:
    """Each episode's outcome category, as boolean masks."""
    out = policy.outcome
    both = ~policy.path.isnan().any(-1) & ~held.path.isnan().any(-1)
    gap = torch.where(both, (policy.path - held.path).norm(dim=-1), torch.zeros(()))
    touched = gap.amax(0) > TOUCH_DISTANCE
    success = out["success"] == 1
    fell = out["fell"] == 1
    rest = out["object_rest"] == 1
    return {
        "success": success,
        "object at rest, arm not still": rest & ~success,
        "object still moving": ~rest & ~fell,
        "fell, missed (untouched)": fell & ~touched,
        "fell after a touch": fell & touched,
    }


def report(name: str, policy: Episodes, held: Episodes) -> None:
    groups = categories(policy, held)
    held_fell = held.outcome["fell"] == 1
    held_rest = held.outcome["object_rest"] == 1
    n = len(held_fell)
    print(f"\n=== {name}: {n} episodes ===")
    for label, mask in groups.items():
        line = f"  {label:32s} {mask.float().mean():6.1%}"
        if label.startswith("fell"):
            line += f"   (a held arm also lets {held_fell[mask].float().mean():.0%} of these fall)"
        print(line)
    print(
        f"  a held arm stops {held_rest.float().mean():.1%}; the policy fails {(~groups['success'] & held_rest).float().mean():.1%} of starts a held arm would have stopped"
    )
    failure = ~groups["success"]
    fell = policy.outcome["fell"] == 1
    missed = groups["fell, missed (untouched)"]
    print(f"  {'by quartile (or value) of':28s} {'failure rate':32s} {'fell':28s} {'missed':28s} groups")
    for label, values in policy.conditions.items():
        values = values.contiguous()
        distinct = values.unique()
        if len(distinct) <= 6:  # few values (the delays): one group per value
            bins = torch.bucketize(values, distinct)
            groups_text = ", ".join(f"{v:.3g}" for v in distinct.tolist())
            count = len(distinct)
        else:
            edges = torch.quantile(values, torch.tensor([0.25, 0.5, 0.75]))
            bins = torch.bucketize(values, edges)
            groups_text = "quartile edges " + ", ".join(f"{e:.3g}" for e in edges.tolist())
            count = 4
        rates = [[mask[bins == q].float().mean().item() for q in range(count)] for mask in (failure, fell, missed)]
        cells = ["  ".join(f"{r:4.0%}" for r in row) for row in rates]
        print(f"  {label:28s} {cells[0]:32s} {cells[1]:28s} {cells[2]:28s} {groups_text}")


def with_object(task_kwargs: dict, spec: str | None) -> dict:
    """The recipe's task settings, with the object fixed to `spec` ("D,L,M,H": mm, mm, g, hollowness) if given."""
    if spec is None:
        return task_kwargs
    diameter, length, mass, hollowness = (float(x) for x in spec.split(","))
    spawn = task_kwargs.get("spawn") or SpawnConfig()
    spawn = dataclasses.replace(
        SpawnConfig(**spawn) if isinstance(spawn, dict) else spawn,
        radius_range=(diameter / 2000, diameter / 2000),
        half_length_range=(length / 2000, length / 2000),
        mass_range=(mass / 1000, mass / 1000),
        log_mass=False,
        hollowness=(hollowness, hollowness),
    )
    return {**task_kwargs, "spawn": spawn}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoints", nargs="+", metavar="NAME=CHECKPOINT")
    parser.add_argument("--recipe", default="so101_catch_roll_ppo_v8", help="whose task settings to run under")
    parser.add_argument("--episodes", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=21)
    parser.add_argument("--object", default=None, metavar="D,L,M,H", help="one real object: mm, mm, g, hollowness")
    args = parser.parse_args()
    task_kwargs = with_object(dict(RECIPES[args.recipe].task_kwargs), args.object)
    held = run(None, task_kwargs, args.episodes, args.seed)
    for item in args.checkpoints:
        name, _, path = item.partition("=")
        policy = MLPPolicy.load(path)[0]
        report(name, run(policy, task_kwargs, args.episodes, args.seed), held)


if __name__ == "__main__":
    main()
