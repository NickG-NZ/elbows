"""Deployable tasks by name, each with its `TaskController`. Register a new one here."""

from __future__ import annotations

from pathlib import Path

from elbows_sim import make

from ..rl import MLPPolicy
from .controller import TaskController
from .so101_pose import So101PoseController

CONTROLLERS: dict[str, type[TaskController]] = {
    "so101_pose": So101PoseController,
}


def load_controller(run: str | Path, deadband: float = 0.0) -> TaskController:
    """The controller for a training run (its directory, or its policy.pt); `deadband` in rad (see `controller`)."""
    run = Path(run)
    checkpoint = run / "policy.pt" if run.is_dir() else run
    policy, saved = MLPPolicy.load(checkpoint)
    recipe = saved["recipe"]
    task_name = recipe["task"]
    if task_name not in CONTROLLERS:
        raise ValueError(f"no controller for task {task_name!r}; deployable: {sorted(CONTROLLERS)}")
    env = make(task_name, backend="mujoco", num_envs=1, **recipe["task_kwargs"])
    return CONTROLLERS[task_name](policy, env, deadband)
