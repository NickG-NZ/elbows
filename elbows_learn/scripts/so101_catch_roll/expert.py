"""Can the rolls a policy fails be stopped at all? A hardcoded blocking expert, tried on them.

For each start, the expert reads the object's initial state (privileged), predicts where the roll will be at a few
intercept times before it reaches the table edge, and solves for a pose with the gripper pointing down, its tip just
above the table a little ahead of the cylinder on that path. It commands that pose from the first step and holds it:
the servos' speed and acceleration limits and all the task's randomisation (delays included) still apply. Each
intercept time and wrist roll is a separate variant; a start counts as stoppable if any variant leaves the object at
rest on the table.

Runs the policy and a held arm on the same starts as `failures.py` (same recipe, seed and episode count), then the
expert variants on the starts the policy failed.

usage: uv run python elbows_learn/scripts/so101_catch_roll/expert.py CHECKPOINT [--recipe ...] [--episodes 1024]
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass

import numpy as np
import torch
from elbows_learn.rl import MLPPolicy
from elbows_learn.rl.recipes import RECIPES
from elbows_sim.core.sim import Sim
from elbows_sim.tasks.so101_catch_roll import GRIPPER_FRAME, OBJECT, So101CatchRoll, distance_to_table_edge
from failures import categories, run

from elbows_sim import TaskEnv, make_sim

INTERCEPT_FRACTIONS = (0.3, 0.45, 0.6, 0.75)  # of the time an untouched roll takes to reach the edge
WRIST_ROLLS = (0.0, math.pi / 2)  # added to the solved wrist roll: jaws along or across the path
TIP_HEIGHT = 0.012  # m above the table
LEAD = 0.01  # m between the cylinder's surface and the gripper tip, along the path


@dataclass
class Block:
    """A blocking pose for one start: its joint targets and how far the IK landed from the goal."""

    joints: np.ndarray  # [6]
    position_error: float  # m


class BlockIK:
    """Damped least-squares IK for the arm's five joints on a one-env copy of the scene."""

    def __init__(self, task: So101CatchRoll):
        self.sim: Sim = make_sim("mujoco", task.scene, 1, "cpu")
        limits = self.sim.joint_limits().numpy()
        self.lower, self.upper = limits[:5, 0], limits[:5, 1]
        self.ids = torch.tensor([0])

    def pose(self, joints: np.ndarray, gripper: float) -> tuple[np.ndarray, np.ndarray]:
        q = torch.tensor(np.r_[joints, gripper][None], dtype=torch.float32)
        self.sim.set_joint_state(self.ids, q, torch.zeros_like(q))
        return self.sim.frame_pos(GRIPPER_FRAME)[0].numpy().astype(float), self.sim.frame_rot(GRIPPER_FRAME)[
            0, :, 2
        ].numpy()

    def solve(self, tip: np.ndarray, start: np.ndarray, gripper: float) -> Block:
        """Joints putting the gripper's tip at `tip`, pointing as straight down as the arm allows."""
        down = np.array([0.0, 0.0, -1.0])

        def residual(q):
            position, pointing = self.pose(q, gripper)
            return np.r_[position - tip, 0.05 * (pointing - down)]  # position first; pointing within 5 cm terms

        q = start[:5].astype(float).copy()
        for _ in range(60):
            error = residual(q)
            jacobian = np.stack([(residual(q + d) - residual(q - d)) / 0.002 for d in 0.001 * np.eye(5)], axis=1)
            step = np.linalg.solve(jacobian.T @ jacobian + 1e-4 * np.eye(5), -jacobian.T @ error)
            new_q = np.clip(q + np.clip(step, -0.3, 0.3), self.lower, self.upper)
            if np.linalg.norm(new_q - q) < 1e-5:
                break
            q = new_q
        position, _ = self.pose(q, gripper)
        return Block(np.r_[q, gripper], float(np.linalg.norm(position - tip)))


def plan(env: TaskEnv, ik: BlockIK, env_ids: list[int], fraction: float, wrist_roll: float) -> torch.Tensor:
    """Each env's blocking joint targets for one variant (others: hold the start pose)."""
    sim, task = env.sim, env.task
    state = sim.body_state(OBJECT)
    joints = sim.joint_pos().clone()
    for i in env_ids:
        position, velocity = state[i, :2].numpy(), state[i, 7:9].numpy()
        speed = float(np.linalg.norm(velocity))
        direction = velocity / max(speed, 1e-9)
        to_edge = float(
            distance_to_table_edge(state[i : i + 1, :2], torch.tensor(direction[None], dtype=torch.float32))[0]
        )
        radius = float(task.object_shape[i, 0])
        travel = fraction * to_edge
        tip = np.r_[position + direction * (travel + radius + LEAD), TIP_HEIGHT]
        block = ik.solve(tip, joints[i].numpy(), float(joints[i, 5]))
        target = block.joints.copy()
        target[4] += wrist_roll
        joints[i] = torch.tensor(target, dtype=torch.float32)
    return joints


def run_expert(task_kwargs: dict, episodes: int, seed: int, env_ids: list[int], fraction: float, wrist_roll: float):
    task = So101CatchRoll(**task_kwargs)
    env = TaskEnv(task, make_sim("mujoco", task.scene, episodes, "cpu"), seed=seed)
    env.reset(seed=seed)
    ik = BlockIK(So101CatchRoll(**task_kwargs))
    action = env.sim.action_of(plan(env, ik, env_ids, fraction, wrist_roll))
    done = torch.zeros(episodes, dtype=torch.bool)
    rest = torch.zeros(episodes, dtype=torch.bool)
    success = torch.zeros(episodes, dtype=torch.bool)
    for _ in range(task.max_episode_steps):
        result = env.step(action)
        episode = result.info.get("episode")
        for k, i in enumerate((result.terminated | result.truncated).nonzero().squeeze(-1).tolist()):
            if not done[i]:
                rest[i], success[i], done[i] = bool(episode["object_rest"][k]), bool(episode["success"][k]), True
    env.close()
    return rest, success


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint")
    parser.add_argument("--recipe", default="so101_catch_roll_ppo_v8")
    parser.add_argument("--episodes", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=21)
    args = parser.parse_args()
    task_kwargs = dict(RECIPES[args.recipe].task_kwargs)
    held = run(None, task_kwargs, args.episodes, args.seed)
    policy = run(MLPPolicy.load(args.checkpoint)[0], task_kwargs, args.episodes, args.seed)
    groups = categories(policy, held)
    failed = (~groups["success"]).nonzero().squeeze(-1).tolist()
    fell = policy.outcome["fell"] == 1
    print(f"policy fails {len(failed)} of {args.episodes} starts ({int(fell.sum())} fell)")
    stopped_any = torch.zeros(args.episodes, dtype=torch.bool)
    still_any = torch.zeros(args.episodes, dtype=torch.bool)
    for fraction in INTERCEPT_FRACTIONS:
        for wrist_roll in WRIST_ROLLS:
            rest, success = run_expert(task_kwargs, args.episodes, args.seed, failed, fraction, wrist_roll)
            stopped_any |= rest
            still_any |= success
            print(
                f"  intercept at {fraction:.0%} of the way to the edge, wrist roll +{math.degrees(wrist_roll):.0f} deg: "
                f"object at rest in {int(rest[failed].sum())} of the {len(failed)} failed starts"
            )
    failed_mask = torch.zeros(args.episodes, dtype=torch.bool)
    failed_mask[failed] = True
    print(
        f"any variant leaves the object at rest in {int(stopped_any[failed_mask].sum())} of {len(failed)} failed starts"
        f" ({int((stopped_any & fell).sum())} of the {int(fell.sum())} that fell); with the arm still at the end in"
        f" {int(still_any[failed_mask].sum())}"
    )
    time_to_edge = policy.conditions["time to edge (s)"]
    for label, mask in (
        ("stopped by some variant", failed_mask & stopped_any),
        ("not stopped", failed_mask & ~stopped_any),
    ):
        if mask.any():
            print(
                f"  {label}: time to edge median {time_to_edge[mask].median():.2f} s, roll speed median"
                f" {policy.conditions['roll speed (m/s)'][mask].median():.2f} m/s, |heading off away| median"
                f" {policy.conditions['|heading off away| (deg)'][mask].median():.0f} deg"
            )


if __name__ == "__main__":
    main()
