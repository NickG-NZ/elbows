"""The interface between a trained policy and a robot, defined per task: joint state in, joint position targets out.

A task decides what a policy observes and what it is asked to do (its goal), so each deployable task has a
`TaskController` (see `so101_pose.py`). Turning actions into joint targets is the same for every task: the
shared actuator mapping (`ActionMapping.target_of`), which a position-controlled robot is sent directly.

Deadband: for a task whose goal is a pose, each joint within `deadband` of its goal is commanded to the goal itself
instead of the policy's (possibly chattering) target, until it drifts beyond twice that.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np
import torch
from elbows_sim.core.actions import ActionMapping
from elbows_sim.policies import Policy
from elbows_sim.tasks.pose import PoseTask


@dataclass
class JointObservation:
    """What the robot reports about its joints, in the controller's joint order."""

    # rad
    positions: np.ndarray
    # rad/s
    velocities: np.ndarray


class TaskController(ABC):
    """Policy execution using shared task semantics, without a physics environment."""

    task_name: str
    task_kwargs: dict

    goal_help = "this task takes no goal"

    def __init__(
        self, policy: Policy, task: PoseTask, mapping: ActionMapping, control_dt: float, deadband: float = 0.0
    ):
        self.policy = policy
        self.task = task
        self.mapping = mapping
        # rad; 0 turns the deadband off.
        self.deadband = deadband
        # The policy's last normalised action [1, joints], for tasks that observe it; set by `begin`.
        self.previous_action: torch.Tensor | None = None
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

    @abstractmethod
    def observe(self, joints: JointObservation) -> dict[str, torch.Tensor]:
        """The policy's observation (a batch of one) from the robot's joints."""

    def set_goal(self, goal: list[float] | None, seed: int) -> None:
        """What the policy is asked to do, as `goal_help` describes; None picks one as training did."""
        if goal is not None:
            raise ValueError(f"{type(self).__name__}: {self.goal_help}")

    def goal_pose(self) -> np.ndarray | None:
        """The joint positions (rad) the goal asks for, if the task's goal is a pose; None otherwise."""
        return None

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


def limit_step(targets: np.ndarray, commanded: np.ndarray, max_step: float) -> np.ndarray:
    """`targets` moved at most `max_step` (rad) from the `commanded` pose: a speed limit of max_step per step."""
    return np.clip(targets, commanded - max_step, commanded + max_step)
