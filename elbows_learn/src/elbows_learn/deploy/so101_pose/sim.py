"""Check a deployable policy in the sim as it will run on a robot: through the SO-101 pose adapter, with targets
limited per step and turned back into the sim's actions.

    uv run elbows-learn deploy-sim runs/so101_pose_ppo-mujoco-s0 [--episodes 16] [--max-step 0.02]
    uv run elbows-learn deploy-sim runs/so101_pose_ppo-mujoco-s0 --start 0 -100 90 60 0 0 \\
        --goal 0 -45 20 40 0 10 --seconds 10 --video preview.mp4

Without `--goal`: the task's own random episodes, scored by its `success` metric. With `--goal`: one run from
`--start` (degrees, the task's joint order; e.g. the arm's current pose) to that goal, as `elbows-so101-pose` would do
it on the robot, saved as a video.
"""

from __future__ import annotations

import argparse
import json
import math
from contextlib import closing
from pathlib import Path

import numpy as np
import torch
from elbows_sim.evaluate import save_video
from elbows_sim.tasks import So101Pose

from elbows_sim import TaskEnv, make_sim

from ..joints import JointObservation, limit_step
from .policy import So101PoseController, load_so101_pose


def validate_in_sim(controller: So101PoseController, episodes: int, seed: int, max_step: float) -> dict[str, float]:
    task = So101Pose(**controller.sim_kwargs)
    with closing(TaskEnv(task, make_sim("mujoco", task.scene, num_envs=1))) as env:
        successes = []
        for episode in range(episodes):
            env.reset(seed=seed + episode)
            controller.task.target.copy_(env.task.target)
            commanded = env.sim.joint_pos()[0].numpy()
            controller.begin(commanded)
            for _ in range(env.spec.max_episode_steps - 1):
                positions = env.sim.joint_pos()[0].numpy()
                joints = JointObservation(positions, env.sim.joint_vel()[0].numpy())
                commanded = limit_step(controller.compute_action(joints), commanded, max_step)
                env.step(env.sim.action_of(torch.as_tensor(commanded)[None]))
            successes.append(float(env.task.metrics(env.sim)["success"][0]))
        return {"success": float(np.mean(successes))}


def preview(
    controller: So101PoseController, start: np.ndarray, seconds: float, max_step: float, camera: str, size: int
) -> tuple[list[torch.Tensor], float | None]:
    """Run the controller from `start` (rad) for `seconds` with the sim stepped directly (no episode resets),
    rendering every step. Returns the frames and the final distance to the goal."""
    task = So101Pose(**controller.sim_kwargs)
    with closing(TaskEnv(task, make_sim("mujoco", task.scene, num_envs=1))) as env:
        sim = env.sim
        env_ids = torch.tensor([0])
        start_pose = torch.as_tensor(start, dtype=torch.float32)[None]
        sim.set_joint_state(env_ids, start_pose, torch.zeros_like(start_pose))
        commanded = start.astype(np.float32)
        controller.begin(commanded)
        frames = []
        for _ in range(round(seconds / controller.control_dt)):
            positions = sim.joint_pos()[0].numpy()
            joints = JointObservation(positions, sim.joint_vel()[0].numpy())
            commanded = limit_step(controller.compute_action(joints), commanded, max_step)
            sim.set_action(sim.action_of(torch.as_tensor(commanded)[None]))
            sim.step()
            frames.append(sim.render(camera, env_ids, size, size)[0])
        error = controller.goal_error(sim.joint_pos()[0].numpy())
        return frames, error


def add_parser(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser("deploy-sim", help="check a policy in the sim as it would run on a robot")
    parser.add_argument("run", help="a training run directory (or its policy.pt)")
    parser.add_argument("--episodes", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-step", type=float, default=0.02, help="rad per control step (0.02 at 50 Hz = 1 rad/s)")
    parser.add_argument(
        "--goal", type=float, nargs="+", help="preview one run to this goal (see the task's controller)"
    )
    parser.add_argument("--start", type=float, nargs="+", help="the preview's start pose (deg, task joint order)")
    parser.add_argument("--seconds", type=float, default=10.0, help="preview length")
    parser.add_argument("--video", type=Path, default=Path("deploy_preview.mp4"), help="preview video")
    parser.add_argument("--camera", default="front")
    parser.add_argument("--deadband", type=float, default=2.0, help="deg: hold the goal pose once this close")
    parser.set_defaults(fn=cmd_deploy_sim)


def cmd_deploy_sim(args: argparse.Namespace) -> None:
    controller = load_so101_pose(args.run, deadband=math.radians(args.deadband))
    if args.goal is None:
        results = validate_in_sim(controller, args.episodes, args.seed, args.max_step)
        print("sim", json.dumps({key: round(value, 4) for key, value in results.items()}))
        return
    if args.start is None:
        raise SystemExit("--goal previews one run: give its --start pose too")
    controller.set_goal(args.goal, args.seed)
    start = np.radians(np.asarray(args.start, dtype=np.float32))
    frames, error = preview(controller, start, args.seconds, args.max_step, args.camera, size=480)
    save_video(frames, args.video, fps=1 / controller.control_dt)
    final = "" if error is None else f"; final error {math.degrees(error):.2f} deg"
    print(f"saved {args.video} ({args.seconds:.0f} s){final}")
