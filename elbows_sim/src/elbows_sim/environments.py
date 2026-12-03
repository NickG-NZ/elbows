"""Build environments by name: `make_task_env("reach", backend="mujoco", num_envs=64)`."""

from __future__ import annotations

import torch

from .backends.registry import make_sim
from .core.env import TaskEnv
from .tasks.registry import TASKS


def make_task_env(
    task: str,
    backend: str = "mujoco",
    num_envs: int = 1,
    device: str | torch.device | None = None,
    seed: int = 0,
    **task_kwargs,
) -> TaskEnv:
    """Build a vectorised env, e.g. `elbows_sim.make_task_env("reach", backend="mujoco", num_envs=64)`."""
    if task not in TASKS:
        raise KeyError(f"unknown task {task!r}; choose from {sorted(TASKS)}")
    t = TASKS[task](**task_kwargs)
    return TaskEnv(t, make_sim(backend, t.scene, num_envs, device), seed=seed)
