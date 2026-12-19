"""Frozen setup shared by train.py and eval.py: the task's settings, environment construction and the Warp kernel
cache. Import this before anything that imports warp.

The task is elbows_sim's `so101_reactive` (shipped to the GPU container as a frozen package): an SO-101 arm and one
object per episode, drawn from rolling cylinders and spheres, tipping poles, bottles and blocks, wobbles that settle
on their own and objects at rest, with the SO-101 rig's domain randomisation. The policy observes privileged state
("policy", 54 values); "critic" adds the exact object state, size, mass and scenario for training only.
"""

from __future__ import annotations

import atexit
import os
import shutil

# MuJoCo Warp compiles its kernels on first use (~4 min). Keep them on the cache volume between runs; compile into
# local disk, since Warp crashed compiling into the volume's network filesystem.
KERNEL_CACHE = os.path.join(os.environ.get("AR_CACHE_DIR", os.path.expanduser("~/.cache/autoresearch")), "warp-kernels")
LOCAL_KERNEL_CACHE = "/tmp/warp-kernel-cache"


def _save_kernels() -> None:
    if os.path.isdir(LOCAL_KERNEL_CACHE):
        shutil.copytree(LOCAL_KERNEL_CACHE, KERNEL_CACHE, dirs_exist_ok=True)


if os.path.isdir(KERNEL_CACHE):
    shutil.copytree(KERNEL_CACHE, LOCAL_KERNEL_CACHE, dirs_exist_ok=True)
os.environ.setdefault("WARP_CACHE_PATH", LOCAL_KERNEL_CACHE)
atexit.register(_save_kernels)

import dataclasses

import torch
from elbows_sim.tasks.so101_catch_roll import RandomisationConfig, RewardConfig, SpawnConfig
from elbows_sim.tasks.so101_reactive import SCENARIOS, ScenarioConfig, So101Reactive

from elbows_sim import TaskEnv, make_sim

ACTION_DIM = 6
CONTROL_HZ = 50
# The task as evaluated: catch-roll v9's rewards, spawns and rig randomisation (proximity reward off), and
# `so101_reactive_ppo_v3`'s scenarios. Training may use other settings (a curriculum, other scenario weights); the
# evaluation uses these, with equal scenario weights.
TASK_KWARGS: dict = {
    "max_episode_steps": 200,
    "reward": RewardConfig(
        smooth_rest_speed=0.05,
        proximity_reward=0.0,
        approach_reward=10.0,
        contact_penalty=0.2,
        still_arm_speed=0.2,
    ),
    "spawn": SpawnConfig(
        radius_range=(0.015, 0.05),
        half_length_range=(0.02, 0.15),
        mass_range=(0.02, 0.8),
        log_mass=True,
        hollowness=(0.0, 1.0),
        toward_arm_fraction=0.3,
        base_clearance=0.08,
    ),
    "randomisation": RandomisationConfig(
        action_delay=(0.005, 0.03),
        object_delay=(0.02, 0.08),
        servo_response_scale=0.2,
        joint_offset=0.025,
        object_friction=(0.2, 1.0),
        object_rolling_friction=(1e-4, 4e-4),
        robot_friction=(0.25, 0.5),
        gripper_timeconst=(0.02, 0.05),
        contact_dampratio=(0.3, 1.0),
        size_noise=0.1,
        observe_mass=False,
    ),
    "scenarios": ScenarioConfig(weights={"roll": 0.4, "tip": 0.4, "wobble": 0.1, "still": 0.1}),
}
EVAL_WEIGHTS = {name: 1.0 for name in SCENARIOS}


def device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def make_env(num_envs: int, seed: int, task_kwargs: dict | None = None) -> TaskEnv:
    """The task on MuJoCo Warp when a GPU is present, else on MuJoCo's CPU backend (slow; for local debugging)."""
    task = So101Reactive(**(TASK_KWARGS if task_kwargs is None else task_kwargs))
    backend = "mjwarp" if torch.cuda.is_available() else "mujoco"
    return TaskEnv(task, make_sim(backend, task.scene, num_envs, device()), seed=seed)


def eval_task_kwargs() -> dict:
    return {**TASK_KWARGS, "scenarios": dataclasses.replace(TASK_KWARGS["scenarios"], weights=EVAL_WEIGHTS)}
