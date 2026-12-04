"""Small joint utilities shared by joint-position policy nodes; not a universal action interface."""

from dataclasses import dataclass, field

import numpy as np


@dataclass
class JointObservation:
    """What the robot reports about its joints, in the policy's joint order."""

    # rad
    positions: np.ndarray
    # rad/s
    velocities: np.ndarray


@dataclass
class JointOrder:
    """A policy's joints, matched by name among the robot's (robotd's `describe` order).

    The robot may have joints the policy doesn't drive; commands keep those at their commanded position.
    """

    policy_joints: list[str]
    robot_joints: list[str]
    # Where each policy joint is among the robot's joints.
    indices: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if len(set(self.robot_joints)) != len(self.robot_joints):
            raise ValueError(f"robot joints must be unique: {self.robot_joints}")
        missing = [joint for joint in self.policy_joints if joint not in self.robot_joints]
        if missing:
            raise ValueError(f"the robot has no joints {missing} (it has {self.robot_joints})")
        self.indices = np.array([self.robot_joints.index(joint) for joint in self.policy_joints])

    def to_policy(self, robot_values: np.ndarray) -> np.ndarray:
        """Robot-order values [..., robot joints] in policy order [..., policy joints]."""
        return robot_values[..., self.indices]

    def to_robot(self, policy_values: np.ndarray, commanded: np.ndarray) -> np.ndarray:
        """Policy-order targets [..., policy joints] in robot order: `commanded` with the policy's joints replaced."""
        targets = np.broadcast_to(commanded, (*policy_values.shape[:-1], len(self.robot_joints))).copy()
        targets[..., self.indices] = policy_values
        return targets


def limit_step(targets: np.ndarray, commanded: np.ndarray, max_step: float) -> np.ndarray:
    """`targets` moved at most `max_step` (rad) from the `commanded` pose: a speed limit of max_step per step."""
    return np.clip(targets, commanded - max_step, commanded + max_step)
