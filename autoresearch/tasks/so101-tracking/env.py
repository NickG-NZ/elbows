"""Frozen simulator setup. Import before constructing a Warp simulator."""

from __future__ import annotations

import atexit
import os
import shutil
from pathlib import Path

import torch
from elbows_sim.tasks.so101_tracking import So101Tracking

from elbows_sim import TaskEnv, make_sim


def prepare_cache() -> None:
    # Compile on local disk and persist kernels between Modal containers.
    if "AR_CACHE_DIR" not in os.environ or "WARP_CACHE_PATH" in os.environ:
        return
    cache = Path(os.environ["AR_CACHE_DIR"]) / "tracking-warp"
    local = Path("/tmp/tracking-warp")
    if cache.is_dir():
        shutil.copytree(cache, local, dirs_exist_ok=True)
    local.mkdir(exist_ok=True)
    os.environ["WARP_CACHE_PATH"] = str(local)
    atexit.register(shutil.copytree, local, cache, dirs_exist_ok=True)


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if DEVICE.type == "cuda":
    prepare_cache()


def make_env(num_envs: int, seed: int, family: str = "mixed") -> TaskEnv:
    training = family == "mixed"
    task = So101Tracking(family=family, motion_seed=0 if training else seed, random_start=training, outcome_only=True)
    backend = "mjwarp" if DEVICE.type == "cuda" else "mujoco"
    return TaskEnv(task, make_sim(backend, task.scene, num_envs, DEVICE), seed=seed)
