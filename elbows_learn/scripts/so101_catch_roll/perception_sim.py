"""Run a catch-roll policy with perception in the loop, in simulation, against the same starts with exact state.

The camera pipeline as on the robot, minus the learned detector: frames rendered at the camera's rate from a scene
camera (`--camera`; the simulator's `front` until the calibrated camera is in the scene), a perfect detector from
MuJoCo's segmentation (plus `--pixel-noise` on the centroid and `--dropout` of frames), each detection reaching the
tracker `--latency` seconds after its frame, a `RollTracker` per env, and the policy's observation built from the
tracker's estimate (`So101CatchRoll.observation`). Until the first detection arrives, the arm holds still.

Reports success with perception against success with exact, delayed state (the recipe's own randomised delay), and
the tracker's position and velocity errors against the true state at each control step.

usage: uv run python elbows_learn/scripts/so101_catch_roll/perception_sim.py CHECKPOINT [--recipe NAME]
           [--object D,L,M,H] [--episodes 64] [--latency 0.04] [--pixel-noise 1.0] [--dropout 0.05]
           [--extrapolate] [--camera front]
"""

from __future__ import annotations

import argparse
import dataclasses

import numpy as np
import torch
from elbows_learn.perception import (
    CameraModel,
    Detection,
    RollTracker,
    TrackerConfig,
    locate_cylinder,
    occluded_fraction,
)
from elbows_learn.rl import MLPPolicy
from elbows_learn.rl.recipes import RECIPES
from elbows_sim.tasks.so101_catch_roll import OBJECT, So101CatchRoll
from failures import run, with_object

from elbows_sim import TaskEnv, make_sim

WIDTH = 640
HEIGHT = 480


def detect(sim, camera: str, env: int, object_geoms: list[int], robot_geoms: np.ndarray):
    """A perfect detector: the object's visible pixels in this env's frame; and the robot's silhouette, which the
    robot knows from its own pose."""
    ids = sim.render_geom_ids(camera, WIDTH, HEIGHT, env)
    mask = np.isin(ids, object_geoms)
    robot = np.isin(ids, robot_geoms)
    if mask.sum() < 10:
        return None, robot
    rows, cols = np.nonzero(mask)
    return Detection(np.array([cols.min(), rows.min(), cols.max() + 1, rows.max() + 1], float), 1.0, mask), robot


def run_with_perception(policy, task_kwargs: dict, episodes: int, seed: int, args) -> dict:
    randomisation = dataclasses.replace(task_kwargs["randomisation"], object_delay=(0.0, 0.0))
    task = So101CatchRoll(**{**task_kwargs, "randomisation": randomisation})
    env = TaskEnv(task, make_sim("mujoco", task.scene, episodes, "cpu"), seed=seed)
    env.reset(seed=seed)
    sim = env.sim
    object_geoms = sim._contacts.geoms_named(OBJECT)
    robot_geoms = np.flatnonzero(sim._robot_body[sim.model.geom_bodyid])
    rng = np.random.default_rng(seed)
    control_dt = env.spec.control_dt
    config = TrackerConfig(acceleration_std=args.accel_std, measurement_std=args.meas_std, rest_spread=args.rest_spread)
    trackers = [RollTracker(float(task.object_shape[i, 0]), config) for i in range(episodes)]
    pending: list[tuple] = []  # (available at, env, position, axis, std scale)
    next_frame = 0.0
    hold = sim.action_of(sim.joint_pos())
    done = torch.zeros(episodes, dtype=torch.bool)
    success = torch.zeros(episodes, dtype=torch.bool)
    position_errors, velocity_errors = [], []
    for step in range(task.max_episode_steps):
        now = step * control_dt
        if now + 1e-9 >= next_frame:
            # The camera's frame: render, detect and measure now; the tracker gets it `latency` later.
            camera = CameraModel.from_mujoco(sim.model, sim.datas[0], args.camera, WIDTH, HEIGHT)
            for i in range(episodes):
                if done[i] or rng.random() < args.dropout:
                    continue
                detection, robot = detect(sim, args.camera, i, object_geoms, robot_geoms)
                if detection is None:
                    continue
                occluded = occluded_fraction(detection, robot)
                if occluded > args.skip_occluded:
                    continue
                std_scale = 1.0 + args.occlusion_scale * occluded
                measurement = locate_cylinder(detection, camera, trackers[i].radius)
                rows, cols = np.nonzero(detection.mask)
                centroid = np.array([cols.mean() + 0.5, rows.mean() + 0.5]) + rng.normal(0, args.pixel_noise, 2)
                position = camera.pixel_to_plane(centroid[None], trackers[i].radius)[0, :2]
                if args.true_positions:  # diagnostic: skip the camera's measurement error
                    position = sim.body_state(OBJECT)[i, :2].numpy()
                pending.append((now + args.latency, i, position, measurement.axis, std_scale))
            next_frame += 1 / args.fps
        for item in [p for p in pending if p[0] <= now + 1e-9]:
            available, i, position, axis, std_scale = item
            trackers[i].update(position, available - args.latency, axis, std_scale)
            pending.remove(item)
        truth = sim.body_state(OBJECT)
        states = truth.clone()
        ready = torch.zeros(episodes, dtype=torch.bool)
        for i in range(episodes):
            if trackers[i].tracking:
                estimate = trackers[i].state(now if args.extrapolate else None)
                states[i] = torch.as_tensor(estimate, dtype=torch.float32)
                ready[i] = True
                if not done[i]:
                    position_errors.append(float(np.linalg.norm(estimate[:2] - truth[i, :2].numpy())))
                    velocity_errors.append(float(np.linalg.norm(estimate[7:9] - truth[i, 7:9].numpy())))
        action = policy.act(task.observation(sim, states))
        action = torch.where(ready[:, None], action, hold)
        result = env.step(action)
        episode = result.info.get("episode")
        ended = (result.terminated | result.truncated).nonzero().squeeze(-1).tolist()
        for k, i in enumerate(ended):
            if not done[i]:
                success[i] = bool(episode["success"][k])
                done[i] = True
            trackers[i] = RollTracker(float(task.object_shape[i, 0]), config)  # a new episode, a new object
            pending = [p for p in pending if p[1] != i]
        if bool(done.all()):
            break
    env.close()
    position_errors = np.array(position_errors)
    velocity_errors = np.array(velocity_errors)
    return {
        "success": success.float().mean().item(),
        "position error mm (median, p95)": (
            1000 * np.median(position_errors),
            1000 * np.percentile(position_errors, 95),
        ),
        "velocity error m/s (median, p95)": (np.median(velocity_errors), np.percentile(velocity_errors, 95)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint")
    parser.add_argument("--recipe", default="so101_catch_roll_ppo_v9")
    parser.add_argument("--object", default=None, metavar="D,L,M,H")
    parser.add_argument("--episodes", type=int, default=64)
    parser.add_argument("--seed", type=int, default=3)
    parser.add_argument("--camera", default="front")
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument(
        "--latency", type=float, default=0.04, help="s from a frame to its detection reaching the tracker"
    )
    parser.add_argument("--pixel-noise", type=float, default=1.0, help="std of the centroid, pixels")
    parser.add_argument("--dropout", type=float, default=0.05, help="fraction of frames with no detection")
    parser.add_argument("--extrapolate", action="store_true", help="predict the estimate forward to the control step")
    parser.add_argument("--occlusion-scale", type=float, default=0.0, help="std scale per unit occluded fraction")
    parser.add_argument("--skip-occluded", type=float, default=1.0, help="drop detections more occluded than this")
    parser.add_argument("--accel-std", type=float, default=TrackerConfig.acceleration_std)
    parser.add_argument("--meas-std", type=float, default=TrackerConfig.measurement_std)
    parser.add_argument("--rest-spread", type=float, default=TrackerConfig.rest_spread, help="0: no rest detection")
    parser.add_argument(
        "--true-positions", action="store_true", help="diagnostic: track true positions, not detections"
    )
    args = parser.parse_args()
    task_kwargs = with_object(dict(RECIPES[args.recipe].task_kwargs), args.object)
    policy = MLPPolicy.load(args.checkpoint)[0]
    exact = run(policy, task_kwargs, args.episodes, args.seed)
    print(f"exact state (trained delay): success {(exact.outcome['success'] == 1).float().mean():.1%}")
    result = run_with_perception(policy, task_kwargs, args.episodes, args.seed, args)
    print(
        f"perception (latency {1000 * args.latency:.0f} ms, {args.pixel_noise} px noise, {args.dropout:.0%} dropout,"
        f" {'extrapolated' if args.extrapolate else 'not extrapolated'}): success {result['success']:.1%}"
    )
    for key, value in result.items():
        if key != "success":
            print(f"  {key}: {value[0]:.3g}, {value[1]:.3g}")


if __name__ == "__main__":
    main()
