"""Run trained policies outside training: in the sim as a robot would (`sim.py`), and on a robot through robotd
(`robotd.py`, needs `uv sync --extra robot`).

    uv run elbows-learn deploy-sim runs/so101_pose_ppo-mujoco-s0                      # check in sim first
    uv run elbows-deploy runs/so101_pose_ppo-mujoco-s0 --goal 0 -45 20 40 0 10 --dry-run
    uv run elbows-deploy runs/so101_pose_ppo-mujoco-s0 --goal 0 -45 20 40 0 10 --enable --duration 10

Each deployable task has a `TaskController` (the interface, in `controller.py`), registered in `CONTROLLERS`.
"""

from __future__ import annotations

from pathlib import Path

from elbows_sim import make

from ..rl import MLPPolicy
from .controller import JointObservation, TaskController, VelocityEstimator, limit_step
from .so101_pose import So101PoseController

CONTROLLERS: dict[str, type[TaskController]] = {
    "so101_pose": So101PoseController,
}


def load_controller(run: str | Path) -> TaskController:
    """The controller for a training run (its directory, or its policy.pt)."""
    run = Path(run)
    checkpoint = run / "policy.pt" if run.is_dir() else run
    policy, saved = MLPPolicy.load(checkpoint)
    recipe = saved["recipe"]
    task_name = recipe["task"]
    if task_name not in CONTROLLERS:
        raise ValueError(f"no controller for task {task_name!r}; deployable: {sorted(CONTROLLERS)}")
    env = make(task_name, backend="mujoco", num_envs=1, **recipe["task_kwargs"])
    return CONTROLLERS[task_name](policy, env)


__all__ = [
    "CONTROLLERS",
    "JointObservation",
    "TaskController",
    "VelocityEstimator",
    "limit_step",
    "load_controller",
]
