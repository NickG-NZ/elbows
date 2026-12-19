"""Can the SO-101 catch a falling pole at all? Fall times against length, and a scripted catch.

For falling-pole starts of `so101_reactive` (its `pole` scenario, under a recipe's settings), this reports:
- the fall time of an untouched pole (from the start until its top drops below half its length) by length;
- whether a scripted catch saves it. The expert reads the pole's initial state (privileged), solves IK for the
  gripper tip (any orientation) at a point `height` of the way up the pole where the pole will be when tilted `angle` toward its fall, and
  commands that pose from the first step and holds it, with the servos' limits and the task's randomisation. A start
  counts as catchable if any variant leaves the pole up and at rest.

A start no variant saves is not proof that it is impossible, only that blocking its path with a held pose is too
slow. The output bounds the pole lengths worth training on.

usage: uv run python elbows_learn/scripts/so101_reactive/pole_feasibility.py [--recipe so101_reactive_ppo_v1]
           [--episodes 512] [--seed 5]
"""

from __future__ import annotations

import argparse
import itertools
import math
import sys
from pathlib import Path

import numpy as np
import torch
from elbows_learn.rl.recipes import RECIPES
from elbows_sim.tasks.so101_catch_roll import OBJECT, body_z_axis
from elbows_sim.tasks.so101_reactive import So101Reactive

from elbows_sim import TaskEnv, make_sim

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "so101_catch_roll"))
from expert import Block, BlockIK

ANGLES_DEG = (25.0, 40.0, 55.0)  # pole tilt at which the gripper meets it
HEIGHTS = (0.5, 0.7)  # fraction of the pole's length, from its foot
STEPS = 200


class MeetIK(BlockIK):
    """Catch-roll's IK without its pointing-down term: any gripper orientation that puts the tip on the point."""

    def solve(self, tip: np.ndarray, start: np.ndarray, gripper: float) -> Block:
        def residual(q):
            return self.pose(q, gripper)[0] - tip

        q = start[:5].astype(float).copy()
        for _ in range(80):
            error = residual(q)
            jacobian = np.stack([(residual(q + d) - residual(q - d)) / 0.002 for d in 0.001 * np.eye(5)], axis=1)
            step = np.linalg.solve(jacobian.T @ jacobian + 1e-4 * np.eye(5), -jacobian.T @ error)
            new_q = np.clip(q + np.clip(step, -0.3, 0.3), self.lower, self.upper)
            if np.linalg.norm(new_q - q) < 1e-5:
                break
            q = new_q
        return Block(np.r_[q, gripper], float(np.linalg.norm(residual(q))))


def pole_env(task_kwargs: dict, episodes: int, seed: int) -> TaskEnv:
    kwargs = dict(task_kwargs)
    scenarios = kwargs.pop("scenarios", None)
    scenarios = dict(
        scenarios.__dict__ if scenarios is not None and not isinstance(scenarios, dict) else scenarios or {}
    )
    scenarios["weights"] = {"pole": 1.0}
    task = So101Reactive(**kwargs, scenarios=scenarios)
    env = TaskEnv(task, make_sim("mujoco", task.scene, episodes, "cpu"), seed=seed)
    env.reset(seed=seed)
    return env


def foot_and_heading(env: TaskEnv) -> tuple[np.ndarray, np.ndarray]:
    """Each pole's foot (its lowest point) and the horizontal direction it falls."""
    state = env.sim.body_state(OBJECT)
    axis = body_z_axis(state[:, 3:7])
    half_length = env.task.object_shape[:, 1]
    lean = axis[:, :2] / axis[:, :2].norm(dim=-1, keepdim=True).clamp(min=1e-9)
    foot = state[:, :2] - half_length[:, None] * axis[:, :2]
    return foot.numpy(), lean.numpy()


def run(env: TaskEnv, action: torch.Tensor | None) -> dict[str, np.ndarray]:
    """Step every env until its first episode ends; first episodes' metrics and untouched fall times."""
    n = env.num_envs
    task = env.task
    hold = env.sim.action_of(env.sim.joint_pos()) if action is None else action
    length = (2 * task.object_shape[:, 1]).clone()
    done = np.zeros(n, dtype=bool)
    fall_time = np.full(n, np.nan)
    outcome: dict[str, np.ndarray] = {}
    for t in range(STEPS):
        result = env.step(hold)
        top = task._top_height(env.sim.body_state(OBJECT))
        below = (top < 0.5 * length).numpy() & np.isnan(fall_time) & ~done
        fall_time[below] = (t + 1) * env.spec.control_dt
        episode = result.info.get("episode")
        for k, i in enumerate((result.terminated | result.truncated).nonzero().squeeze(-1).tolist()):
            if not done[i]:
                for key, values in episode.items():
                    outcome.setdefault(key, np.full(n, np.nan))[i] = float(values[k])
                done[i] = True
    outcome["fall_time"] = fall_time
    outcome["length"] = length.numpy()
    return outcome


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--recipe", default="so101_reactive_ppo_v1")
    parser.add_argument("--episodes", type=int, default=512)
    parser.add_argument("--seed", type=int, default=5)
    args = parser.parse_args()
    task_kwargs = dict(RECIPES[args.recipe].task_kwargs)

    held = run(pole_env(task_kwargs, args.episodes, args.seed), None)
    length = held["length"]
    edges = np.quantile(length, [0.0, 0.25, 0.5, 0.75, 1.0])
    print(f"{args.episodes} falling-pole starts; held arm: {np.mean(held['fell'] == 1):.0%} fall")

    saved_any = np.zeros(args.episodes, dtype=bool)
    for angle in ANGLES_DEG:
        for height in HEIGHTS:
            env = pole_env(task_kwargs, args.episodes, args.seed)
            ik = MeetIK(env.task)
            foot, lean = foot_and_heading(env)
            joints = env.sim.joint_pos().clone()
            pole_length = env.task.object_shape[:, 1].numpy() * 2
            errors = []
            for i in range(args.episodes):
                along = height * pole_length[i]
                a = math.radians(angle)
                tip = np.r_[foot[i] + lean[i] * along * math.sin(a), along * math.cos(a)]
                block = ik.solve(tip, joints[i].numpy(), float(joints[i, 5]))
                errors.append(block.position_error)
                joints[i] = torch.tensor(block.joints, dtype=torch.float32)
            outcome = run(env, env.sim.action_of(joints))
            saved = (outcome["object_rest"] == 1) & (outcome["fell"] == 0)
            saved_any |= saved
            print(
                f"  meet at {angle:.0f} deg, {height:.0%} up: saved {saved.mean():.0%} (IK off by > 2 cm: {np.mean(np.array(errors) > 0.02):.0%})"
            )
            env.close()
    print(f"any variant saves {saved_any.mean():.0%}\n")
    print("length (m)        untouched fall time (s), median [10-90%]   saved by some variant")
    for low, high in itertools.pairwise(edges):
        group = (length >= low) & (length <= high)
        times = held["fall_time"][group & ~np.isnan(held["fall_time"])]
        spread = f"{np.median(times):.2f} [{np.quantile(times, 0.1):.2f}-{np.quantile(times, 0.9):.2f}]"
        print(f"  {low:.2f}-{high:.2f}        {spread:28s}            {saved_any[group].mean():.0%}")


if __name__ == "__main__":
    main()
