"""The interface between a trained policy and a robot, defined per task: joint state in, joint position targets out.

A task decides what a policy observes and what it is asked to do (its goal), so each deployable task has a
`TaskController` (see `so101_pose.py`). Turning actions into joint targets is the same for every task: the sim's
actuator mapping (`Sim.target_of`), which a position-controlled robot is sent directly.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np
import torch
from elbows_sim.core.env import TaskEnv
from elbows_sim.policies import Policy


@dataclass
class JointObservation:
    """What the robot reports about its joints, in the controller's joint order."""

    # rad
    positions: np.ndarray
    # rad/s, estimated from successive positions (see `VelocityEstimator`)
    velocities: np.ndarray


class TaskController(ABC):
    """How a policy trained on one task runs on a robot. `env` is a one-env instance of the task: it gives the
    joint names, control rate, observation and action mapping. Runners may step it (the sim check) or not (a
    robot)."""

    goal_help = "this task takes no goal"

    def __init__(self, policy: Policy, env: TaskEnv):
        self.policy = policy
        self.env = env
        self.joints: list[str] = list(env.task.scene.actuated_joints)
        self.control_dt = env.spec.control_dt
        num_joints = len(self.joints)
        extremes = env.sim.target_of(torch.stack([-torch.ones(num_joints), torch.ones(num_joints)]))
        self.lower = extremes.min(0).values.numpy()
        self.upper = extremes.max(0).values.numpy()

    @abstractmethod
    def observe(self, joints: JointObservation) -> dict[str, torch.Tensor]:
        """The policy's observation (a batch of one) from the robot's joints."""

    def set_goal(self, goal: list[float] | None, seed: int) -> None:
        """What the policy is asked to do, as `goal_help` describes; None picks one as training did."""
        if goal is not None:
            raise ValueError(f"{type(self).__name__}: {self.goal_help}")

    def goal_error(self, positions: np.ndarray) -> float | None:
        """How far the joints are from the goal, for progress reports; None if the task has no such measure."""
        return None

    def compute_action(self, joints: JointObservation) -> np.ndarray:
        """Run the policy on this observation: joint position targets (rad, controller order), within the joints'
        ranges. The policy's own normalised action becomes positions through the sim's actuator mapping."""
        action = self.policy.act(self.observe(joints))
        targets = self.env.sim.target_of(action)[0].numpy()
        return np.clip(targets, self.lower, self.upper)


class VelocityEstimator:
    """Joint velocities from successive positions, exponentially smoothed (`smoothing` of the old estimate)."""

    def __init__(self, num_joints: int, smoothing: float = 0.5):
        self.smoothing = smoothing
        self.velocities = np.zeros(num_joints, dtype=np.float32)
        self.previous: np.ndarray | None = None

    def reset(self) -> None:
        self.velocities[:] = 0
        self.previous = None

    def update(self, positions: np.ndarray, dt: float) -> np.ndarray:
        if self.previous is not None and dt > 0:
            measured = (positions - self.previous) / dt
            self.velocities = self.smoothing * self.velocities + (1 - self.smoothing) * measured
        self.previous = positions.copy()
        return self.velocities.copy()


def limit_step(targets: np.ndarray, commanded: np.ndarray, max_step: float) -> np.ndarray:
    """`targets` moved at most `max_step` (rad) from the `commanded` pose: a speed limit of max_step per step."""
    return np.clip(targets, commanded - max_step, commanded + max_step)
