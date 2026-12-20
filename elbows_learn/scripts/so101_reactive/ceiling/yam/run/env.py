"""Setup shared by train.py and eval.py for the YAM tip ceiling runs: autoresearch so101-reactive's env.py with the
YAM (`yam_tip`) in place of the SO-101 and tip-only scenarios. `YAM_ACTUATORS` (real | ideal) picks the actuators.
Import this before anything that imports warp.
"""

from __future__ import annotations

import atexit
import os
import shutil

KERNEL_CACHE = os.path.join(
    os.environ.get("AR_CACHE_DIR", os.path.expanduser("~/.cache/autoresearch")), "warp-kernels-yam"
)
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
from elbows_sim.tasks.so101_reactive import ScenarioConfig
from yam_tip import JOINTS, YamReactive

from elbows_sim import TaskEnv, make_sim

ACTUATORS = os.environ.get("YAM_ACTUATORS", "real")
ACTION_DIM = len(JOINTS)
CONTROL_HZ = 50
# so101-reactive's evaluated settings (autoresearch/tasks/so101-reactive/env.py), tip only, and no servo response
# randomisation (the YAM's actuators have no fitted response stage).
TASK_KWARGS: dict = {
    "actuators": ACTUATORS,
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
        servo_response_scale=0.0,
        joint_offset=0.025,
        object_friction=(0.2, 1.0),
        object_rolling_friction=(1e-4, 4e-4),
        robot_friction=(0.25, 0.5),
        gripper_timeconst=(0.02, 0.05),
        contact_dampratio=(0.3, 1.0),
        size_noise=0.1,
        observe_mass=False,
    ),
    "scenarios": ScenarioConfig(weights={"tip": 1.0}),
}


# What train.py trains on. `YAM_TRAIN_STILL_ARM=0` drops the stillness gate from the rest reward in training only:
# with fast, stiff actuators the exploration noise keeps the arm moving well above `still_arm_speed` (0.2 rad/s), so
# the gated rest reward never pays during training and PPO sees no reward for saving an object (the SO-101's slow
# servo response low-passes the noise). Evaluation keeps the gate.
TRAIN_TASK_KWARGS: dict = (
    {**TASK_KWARGS, "reward": dataclasses.replace(TASK_KWARGS["reward"], still_arm_speed=None)}
    if os.environ.get("YAM_TRAIN_STILL_ARM", "1") == "0"
    else TASK_KWARGS
)


def device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def make_env(num_envs: int, seed: int, task_kwargs: dict | None = None) -> TaskEnv:
    task = YamReactive(**(TASK_KWARGS if task_kwargs is None else task_kwargs))
    backend = "mjwarp" if torch.cuda.is_available() else "mujoco"
    return TaskEnv(task, make_sim(backend, task.scene, num_envs, device()), seed=seed)
