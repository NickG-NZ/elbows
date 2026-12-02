"""Deployable tasks by name, each with its `TaskController`. Register a new one here."""

from __future__ import annotations

from pathlib import Path

import torch
from elbows_sim.core.actions import ActionMapping
from elbows_sim.core.actuators import PositionServo
from elbows_sim.formats.urdf import urdf_joints
from elbows_sim.robots.so101 import so101_robot
from elbows_sim.tasks.pose import POSE_PARAMETERS, PoseTask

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
    kwargs = recipe["task_kwargs"]
    robot = so101_robot(kwargs.get("urdf"), kwargs.get("actuators"))
    task = PoseTask(robot.urdf, **{key: value for key, value in kwargs.items() if key in POSE_PARAMETERS})
    task.bind(1, torch.device("cpu"))
    joints = urdf_joints(robot.urdf)
    if any(not isinstance(robot.actuators[j.name], PositionServo) for j in joints):
        raise ValueError("pose deployment requires position servos")
    mapping = ActionMapping(
        torch.tensor([j.lower for j in joints]),
        torch.tensor([j.upper for j in joints]),
        torch.tensor([robot.actuators[j.name].action_origin == "zero" for j in joints]),
    )
    controller = CONTROLLERS[task_name](policy, task, mapping, control_dt=task.control_dt, deadband=deadband)
    controller.task_name = task_name
    controller.task_kwargs = dict(kwargs)
    return controller
