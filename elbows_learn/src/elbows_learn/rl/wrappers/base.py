"""Task wrappers: change what a task's policy observes during training without changing the task itself.

A wrapper holds the task and forwards everything it doesn't override, so `TaskEnv`, evaluation and scripts use it as
the task. Recipes name their wrapper (`Recipe.wrapper`, `Recipe.wrapper_kwargs`) and the name is saved with each
checkpoint, so evaluation rebuilds the same observations.
"""

from __future__ import annotations

from typing import Any

from elbows_sim.core.task import Task

from elbows_sim import TASKS


class TaskWrapper:
    def __init__(self, task: Task):
        self.task = task

    def __getattr__(self, name: str) -> Any:
        # Only called for attributes the wrapper doesn't have itself.
        return getattr(self.task, name)


def build_task(task: str, task_kwargs: dict, wrapper: str | None = None, wrapper_kwargs: dict | None = None):
    """A task (a key of elbows_sim.TASKS) with its kwargs, wrapped as a recipe or checkpoint names."""
    from . import WRAPPERS

    built = TASKS[task](**task_kwargs)
    if wrapper is None:
        return built
    return WRAPPERS[wrapper](built, **(wrapper_kwargs or {}))
