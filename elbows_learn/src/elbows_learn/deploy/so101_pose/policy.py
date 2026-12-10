"""Concrete SO-101 pose-MLP adapter: joint observations to joint-position plans.

This is one supported model/robot pairing, not the interface all policies implement.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from elbows_sim.core.actions import ActionMapping
from elbows_sim.core.actuators import PositionServo
from elbows_sim.formats.urdf import urdf_joints
from elbows_sim.policies import Policy
from elbows_sim.robots.so101 import so101_robot
from elbows_sim.tasks.pose import POSE_PARAMETERS, PoseTask
from jaxtyping import Float
from torch import Tensor

from ...rl import MLPPolicy
from ..joints import JointObservation


class So101PoseController:
    sim_kwargs: dict

    def __init__(
        self, policy: Policy, task: PoseTask, mapping: ActionMapping, control_dt: float, deadband: float = 0.0
    ):
        self.policy = policy
        self.task = task
        self.mapping = mapping
        # rad; 0 turns the deadband off.
        self.deadband = deadband
        # The policy's last normalised action, for tasks that observe it; set by `begin`.
        self.previous_action: Float[Tensor, "1 num_joints"] | None = None
        # Per joint: holding its goal (inside the deadband).
        self.holding_goal = np.zeros(len(task.joints), dtype=bool)
        self.joints: list[str] = list(task.joints)
        self.control_dt = control_dt
        num_joints = len(self.joints)
        extremes = mapping.target_of(torch.stack([-torch.ones(num_joints), torch.ones(num_joints)]))
        self.lower = extremes.min(0).values.numpy()
        self.upper = extremes.max(0).values.numpy()

    def begin(self, positions: np.ndarray) -> None:
        """Start a run from joint `positions` (rad): the previous action is the one holding them, as training's
        episodes start."""
        start = torch.as_tensor(positions, dtype=torch.float32)[None]
        self.previous_action = self.mapping.action_of(start)
        self.holding_goal[:] = False

    goal_help = (
        "--goal is the target pose: one angle per joint, in degrees, in the task's joint order, with the gripper in "
        "the task's goal cone (forward and up)"
    )

    def observe(self, joints: JointObservation) -> dict[str, Float[Tensor, "1 obs_dim"]]:
        positions = torch.as_tensor(joints.positions, dtype=torch.float32)[None]
        velocities = torch.as_tensor(joints.velocities, dtype=torch.float32)[None]
        return self.task.observe_joints(positions, velocities, self.previous_action)

    def set_goal(self, goal: list[float] | None, seed: int) -> None:
        """A goal pose in degrees, or None for one drawn as in training. Either way it must put the gripper in the
        task's goal cone (forward and up, clear of the table)."""
        self.holding_goal[:] = False
        if goal is None:
            self.task.target[:] = self.task.draw_goals(1, torch.Generator().manual_seed(seed))
            return
        pose = np.radians(np.asarray(goal, dtype=np.float32))
        if pose.shape != (len(self.joints),):
            raise ValueError(f"the goal needs {len(self.joints)} angles ({self.joints}), got {len(pose)}")
        if np.any(pose < self.lower) or np.any(pose > self.upper):
            lower = np.degrees(self.lower).round(1)
            upper = np.degrees(self.upper).round(1)
            raise ValueError(f"goal outside the joints' ranges: lower {lower}, upper {upper} (deg)")
        pose_tensor = torch.as_tensor(pose)[None]
        if not self.task.contains_goal(pose_tensor)[0]:
            raise ValueError("goal puts the gripper outside the goal cone (forward, 45 deg up, 30 deg either side)")
        self.task.target[:] = pose_tensor

    def goal_pose(self) -> np.ndarray:
        return self.task.target[0].numpy()

    def goal_error(self, positions: np.ndarray) -> float | None:
        """The largest joint distance (rad) from the goal pose, or None if the goal isn't a pose."""
        goal = self.goal_pose()
        if goal is None:
            return None
        return float(np.abs(positions - goal).max())

    def compute_action(self, joints: JointObservation) -> np.ndarray:
        """Run the policy on this observation: joint position targets (rad, controller order), within the joints'
        ranges. The policy's own normalised action becomes positions through the sim's actuator mapping. Joints
        inside the deadband get their goal instead."""
        action = self.policy.act(self.observe(joints))
        self.previous_action = action.clone()
        targets = self.mapping.target_of(action)[0].numpy()
        goal = self.goal_pose()
        if goal is not None:
            held = self.update_deadband(joints.positions, goal)
            targets = np.where(held, goal, targets)
        return np.clip(targets, self.lower, self.upper)

    def update_deadband(self, positions: np.ndarray, goal: np.ndarray) -> np.ndarray:
        """Which joints hold their goal: each enters within `deadband` and leaves beyond twice it."""
        if self.deadband <= 0:
            return self.holding_goal
        limit = np.where(self.holding_goal, 2 * self.deadband, self.deadband)
        self.holding_goal = np.abs(positions - goal) <= limit
        return self.holding_goal


def load_so101_pose(run: str | Path, deadband: float = 0.0) -> So101PoseController:
    """The controller for a training run (its directory, or its policy.pt); `deadband` in rad (see `controller`)."""
    run = Path(run)
    checkpoint = run / "policy.pt" if run.is_dir() else run
    policy, saved = MLPPolicy.load(checkpoint)
    deployment = saved.get("deployment")
    if deployment is not None:
        if deployment.get("adapter") != "so101_pose":
            raise ValueError("checkpoint deployment adapter is not so101_pose")
        kwargs = dict(deployment["config"])
    else:
        # Old checkpoints predate an explicit deployment contract. Only this known
        # format can safely recover its observation/action semantics from a recipe.
        recipe = saved.get("recipe", {})
        if recipe.get("task") != "so101_pose":
            raise ValueError("checkpoint needs an explicit so101_pose deployment contract")
        kwargs = dict(recipe["task_kwargs"])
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
    controller = So101PoseController(policy, task, mapping, control_dt=task.control_dt, deadband=deadband)
    expected_obs = len(joints) * (4 if task.observe_previous_action else 3)
    if saved["obs_dim"] != expected_obs or saved["act_dim"] != len(joints):
        raise ValueError("checkpoint dimensions do not match the SO-101 pose deployment contract")
    controller.sim_kwargs = dict(kwargs)
    return controller
