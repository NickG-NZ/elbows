"""Check a deployable policy in the sim exactly as it will run on a robot: velocities estimated from positions,
targets limited per step, and targets turned back into the sim's actions, on the task's own random episodes.

    uv run elbows-learn deploy-sim runs/so101_pose_ppo-mujoco-s0 [--episodes 16] [--max-step 0.02]

Success is the task's own `success` metric at the end of each episode.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import torch

from .controller import JointObservation, TaskController, VelocityEstimator, limit_step
from .registry import load_controller


def validate_in_sim(controller: TaskController, episodes: int, seed: int, max_step: float) -> dict[str, float]:
    env = controller.env
    velocity = VelocityEstimator(len(controller.joints))
    successes = []
    for episode in range(episodes):
        env.reset(seed=seed + episode)
        velocity.reset()
        commanded = env.sim.joint_pos()[0].numpy()
        for _ in range(env.spec.max_episode_steps - 1):
            positions = env.sim.joint_pos()[0].numpy()
            joints = JointObservation(positions, velocity.update(positions, controller.control_dt))
            commanded = limit_step(controller.compute_action(joints), commanded, max_step)
            env.step(env.sim.action_of(torch.as_tensor(commanded)[None]))
        successes.append(float(env.task.metrics(env.sim)["success"][0]))
    return {"success": float(np.mean(successes))}


def add_parser(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser("deploy-sim", help="check a policy in the sim as it would run on a robot")
    parser.add_argument("run", help="a training run directory (or its policy.pt)")
    parser.add_argument("--episodes", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-step", type=float, default=0.02, help="rad per control step (0.02 at 50 Hz = 1 rad/s)")
    parser.set_defaults(fn=cmd_deploy_sim)


def cmd_deploy_sim(args: argparse.Namespace) -> None:
    controller = load_controller(args.run)
    results = validate_in_sim(controller, args.episodes, args.seed, args.max_step)
    print("sim", json.dumps({key: round(value, 4) for key, value in results.items()}))
