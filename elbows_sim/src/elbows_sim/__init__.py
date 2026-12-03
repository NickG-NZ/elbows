"""elbows_sim: simulator-agnostic robot environments. `make_task_env()` (in `environments.py`) is the main entry point."""

from .backends.registry import available_backends, make_sim
from .core import EnvSpec, SceneSpec, Sim, StepResult, Task, TaskEnv, TensorSpec, VecEnv
from .environments import make_task_env
from .tasks.registry import TASKS

__all__ = [
    "TASKS",
    "EnvSpec",
    "SceneSpec",
    "Sim",
    "StepResult",
    "Task",
    "TaskEnv",
    "TensorSpec",
    "VecEnv",
    "available_backends",
    "make_sim",
    "make_task_env",
]
