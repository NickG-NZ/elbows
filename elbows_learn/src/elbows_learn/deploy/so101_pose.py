"""`so101_pose` on a robot: drive every joint to a goal pose, observed from joint state alone."""

from __future__ import annotations

import numpy as np
import torch
from elbows_sim.core.env import TaskEnv
from elbows_sim.policies import Policy
from elbows_sim.tasks import So101Pose

from .controller import JointObservation, TaskController


class So101PoseController(TaskController):
    goal_help = (
        "--goal is the target pose: one angle per joint, in degrees, in the task's joint order, with the gripper in "
        "the task's goal cone (forward and up)"
    )

    def __init__(self, policy: Policy, env: TaskEnv):
        super().__init__(policy, env)
        if not isinstance(env.task, So101Pose):
            raise TypeError(f"So101PoseController needs the so101_pose task, not {type(env.task).__name__}")
        self.task = env.task

    def observe(self, joints: JointObservation) -> dict[str, torch.Tensor]:
        positions = torch.as_tensor(joints.positions, dtype=torch.float32)[None]
        velocities = torch.as_tensor(joints.velocities, dtype=torch.float32)[None]
        return self.task.observe_joints(positions, velocities)

    def set_goal(self, goal: list[float] | None, seed: int) -> None:
        """A goal pose in degrees, or None for one drawn as in training. Either way it must put the gripper in the
        task's goal cone (forward and up, clear of the table)."""
        env_ids = torch.tensor([0])
        if goal is None:
            self.task.target[:] = self.task.sample_goals(self.env.sim, env_ids, torch.Generator().manual_seed(seed))
            return
        pose = np.radians(np.asarray(goal, dtype=np.float32))
        if pose.shape != (len(self.joints),):
            raise ValueError(f"the goal needs {len(self.joints)} angles ({self.joints}), got {len(pose)}")
        if np.any(pose < self.lower) or np.any(pose > self.upper):
            lower = np.degrees(self.lower).round(1)
            upper = np.degrees(self.upper).round(1)
            raise ValueError(f"goal outside the joints' ranges: lower {lower}, upper {upper} (deg)")
        pose_tensor = torch.as_tensor(pose)[None]
        if not self.task.in_goal_cone(self.env.sim, env_ids, pose_tensor)[0]:
            raise ValueError("goal puts the gripper outside the goal cone (forward, 45 deg up, 30 deg either side)")
        self.task.target[:] = pose_tensor

    def goal(self) -> np.ndarray:
        return self.task.target[0].numpy()

    def goal_error(self, positions: np.ndarray) -> float:
        return float(np.abs(positions - self.goal()).max())
