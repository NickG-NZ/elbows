"""Run trained policies outside training: in the sim as a robot would (`sim.py`), and on a robot through robotd
(`robotd.py`, needs `uv sync --extra robot`).

    uv run elbows-learn deploy-sim runs/so101_pose_ppo-mujoco-s0                      # check in sim first
    uv run elbows-deploy runs/so101_pose_ppo-mujoco-s0 --goal 0 -45 20 40 0 10 --dry-run
    uv run elbows-deploy runs/so101_pose_ppo-mujoco-s0 --goal 0 -45 20 40 0 10 --enable --duration 10

Each deployable task has a `TaskController` (the interface, in `controller.py`), registered in `registry.py`.
"""

from .controller import JointObservation, TaskController, VelocityEstimator, limit_step
from .registry import CONTROLLERS, load_controller

__all__ = [
    "CONTROLLERS",
    "JointObservation",
    "TaskController",
    "VelocityEstimator",
    "limit_step",
    "load_controller",
]
