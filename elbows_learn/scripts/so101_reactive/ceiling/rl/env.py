"""The so101-reactive autoresearch task's frozen setup (`ar_env.py`, copied from autoresearch/tasks/so101-reactive/env.py
into the bundle) with the tip-ceiling level's actuators (`$CEILING_LEVEL`) and only the tip scenario, for train.py
(the critic lane's best, unchanged) and eval_tip.py.
"""

from __future__ import annotations

import dataclasses
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for path in (HERE, HERE.parent):  # the bundle holds levels.py next to this file; in the repo it is one up
    if (path / "levels.py").is_file() and str(path) not in sys.path:
        sys.path.insert(0, str(path))

import ar_env
from levels import task_kwargs_for

from elbows_sim import TaskEnv, make_sim

LEVEL = os.environ.get("CEILING_LEVEL", "stock")
ACTION_DIM = ar_env.ACTION_DIM
CONTROL_HZ = ar_env.CONTROL_HZ
TIP_ONLY = {"tip": 1.0}
TASK_KWARGS: dict = task_kwargs_for(
    LEVEL,
    {**ar_env.TASK_KWARGS, "scenarios": dataclasses.replace(ar_env.TASK_KWARGS["scenarios"], weights=TIP_ONLY)},
)
device = ar_env.device


def make_env(num_envs: int, seed: int, task_kwargs: dict | None = None) -> TaskEnv:
    from elbows_sim.tasks.so101_reactive import So101Reactive

    task = So101Reactive(**(TASK_KWARGS if task_kwargs is None else task_kwargs))
    # Faster arms hit objects harder and overflowed the task's 256 solver rows per world on Warp (none at stock).
    rows = int(os.environ.get("CEILING_CONSTRAINT_ROWS", "0"))
    if rows:
        task.scene = dataclasses.replace(task.scene, max_constraint_rows=rows)
    num_envs = int(os.environ.get("CEILING_NUM_ENVS", num_envs))  # a local smoke test's override
    backend = "mjwarp" if ar_env.torch.cuda.is_available() else "mujoco"
    return TaskEnv(task, make_sim(backend, task.scene, num_envs, device()), seed=seed)


def eval_task_kwargs() -> dict:
    return TASK_KWARGS
