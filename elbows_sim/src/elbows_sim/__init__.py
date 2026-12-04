"""elbows_sim: simulator-agnostic robot environments.

An environment is a task and a simulator, joined by `TaskEnv`:

    task = Reach()
    env = TaskEnv(task, make_sim("mujoco", task.scene, num_envs=64))
"""

from .backends.registry import available_backends, make_sim
from .core import EnvSpec, SceneSpec, Sim, StepResult, Task, TaskEnv, TensorSpec, VecEnv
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
]
