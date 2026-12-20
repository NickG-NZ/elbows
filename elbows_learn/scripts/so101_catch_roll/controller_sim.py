"""Test the real-robot catch-roll controller end to end in simulation: rendered frames in, actions out.

One simulated rig at a time, under the recipe's conditions. Every `1 / fps` seconds the scene camera's RGB frame is
rendered and reaches the controller `--latency` seconds later (`CatchRollController.see`); every control step the
controller gets the measured joints and returns targets (`act`), or holds until it has seen the object. The
controller is told the object's true size, as an operator would measure a test object. `--segmenter` is a trained
checkpoint (segmenter.pt, run with PyTorch) or its CoreML export (segmenter.mlpackage); `--oracle` uses MuJoCo's
segmentation instead, a perfect segmenter.

usage: uv run python elbows_learn/scripts/so101_catch_roll/controller_sim.py POLICY (--segmenter PATH | --oracle)
           [--recipe so101_catch_roll_ppo_v9] [--object D,L,M,H] [--episodes 20] [--latency 0.04] [--camera front]
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import torch
from elbows_learn.deploy.so101_catch_roll import CatchRollController, Cylinder, trained_tracker_config
from elbows_learn.perception import CameraModel
from elbows_learn.perception.segmenter import CoreMLSegmenter, Segmenter
from elbows_learn.rl import MLPPolicy
from elbows_learn.rl.recipes import RECIPES
from elbows_sim.tasks.so101_catch_roll import OBJECT, So101CatchRoll
from failures import with_object

from elbows_sim import TaskEnv, make_sim

WIDTH = 640
HEIGHT = 480


class OracleSegmenter:
    """MuJoCo's segmentation of the world's object: a perfect segmenter. `capture` renders the mask when a frame is
    taken, since the frame reaches `probability` only after the latency, when the scene has moved on."""

    def __init__(self, sim, camera: str):
        self.sim = sim
        self.camera = camera
        self.object_geoms = sim._contacts.geoms_named(OBJECT)
        self.masks: dict[int, np.ndarray] = {}

    def capture(self, frame: np.ndarray) -> None:
        ids = self.sim.render_geom_ids(self.camera, WIDTH, HEIGHT)
        self.masks[id(frame)] = np.isin(ids, self.object_geoms).astype(np.float32)

    def probability(self, image: np.ndarray) -> np.ndarray:
        return self.masks.pop(id(image))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("policy")
    parser.add_argument("--segmenter", default=None, help="segmenter.pt or segmenter.mlpackage")
    parser.add_argument("--oracle", action="store_true", help="use MuJoCo's segmentation instead")
    parser.add_argument("--recipe", default="so101_catch_roll_ppo_v9")
    parser.add_argument("--object", default=None, metavar="D,L,M,H")
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--camera", default="front")
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--latency", type=float, default=0.04)
    parser.add_argument(
        "--occlusion-std", type=float, default=0.12, help="m per hidden fraction of the silhouette; 0: off"
    )
    args = parser.parse_args()
    if args.oracle == (args.segmenter is not None):
        raise SystemExit("give exactly one of --segmenter and --oracle")
    task_kwargs = with_object(dict(RECIPES[args.recipe].task_kwargs), args.object)
    policy, checkpoint = MLPPolicy.load(args.policy)
    tracker_config = trained_tracker_config(checkpoint)
    world_task = So101CatchRoll(**task_kwargs)
    world = TaskEnv(world_task, make_sim("mujoco", world_task.scene, 1, "cpu"), seed=args.seed)
    camera = CameraModel.from_mujoco(world.sim.model, world.sim.datas[0], args.camera, WIDTH, HEIGHT)
    if args.oracle:
        segmenter = OracleSegmenter(world.sim, args.camera)
    elif args.segmenter.endswith(".mlpackage"):
        segmenter = CoreMLSegmenter(args.segmenter)
    else:
        segmenter = Segmenter(args.segmenter)
    successes, falls, see_times = [], [], []
    control_dt = world.spec.control_dt
    for episode in range(args.episodes):
        world.reset(seed=args.seed + episode)
        shape = world_task.object_shape[0]
        cylinder = Cylinder(diameter=2 * float(shape[0]), length=2 * float(shape[1]))
        controller = CatchRollController(
            policy, task_kwargs, camera, segmenter, cylinder, tracker_config, occlusion_std=args.occlusion_std
        )
        controller.begin(world.sim.joint_pos()[0].numpy())
        hold = world.sim.action_of(world.sim.joint_pos())
        pending: list[tuple[float, float, np.ndarray]] = []  # (arrives at, taken at, frame)
        next_frame = 0.0
        for step in range(world_task.max_episode_steps):
            now = step * control_dt
            if now + 1e-9 >= next_frame:
                frame = world.render(args.camera, width=WIDTH, height=HEIGHT)[0].cpu().numpy()
                if isinstance(segmenter, OracleSegmenter):
                    segmenter.capture(frame)
                pending.append((now + args.latency, now, frame))
                next_frame += 1 / args.fps
            for item in [p for p in pending if p[0] <= now + 1e-9]:
                start = time.perf_counter()
                controller.see(item[2], item[1])
                see_times.append(time.perf_counter() - start)
                pending.remove(item)
            targets = controller.act(world.sim.joint_pos()[0].numpy(), world.sim.joint_vel()[0].numpy())
            action = hold if targets is None else world.sim.action_of(torch.as_tensor(targets)[None])
            result = world.step(action)
            if result.terminated[0] or result.truncated[0]:
                episode_stats = result.info["episode"]
                successes.append(float(episode_stats["success"][0]))
                falls.append(float(episode_stats["fell"][0]))
                break
        print(
            f"episode {episode}: {'success' if successes[-1] else 'fell' if falls[-1] else 'not at rest'}", flush=True
        )
    world.close()
    print(
        f"{'oracle' if args.oracle else args.segmenter}: success {np.mean(successes):.0%} of {len(successes)},"
        f" fell {np.mean(falls):.0%}; see() median {1000 * np.median(see_times):.1f} ms"
    )


if __name__ == "__main__":
    main()
