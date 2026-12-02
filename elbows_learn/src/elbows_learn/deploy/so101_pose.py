"""`so101_pose` on a robot: drive every joint to a goal pose, observed from joint state alone."""

from __future__ import annotations

import numpy as np
import torch

from .controller import JointObservation, TaskController


class So101PoseController(TaskController):
    goal_help = (
        "--goal is the target pose: one angle per joint, in degrees, in the task's joint order, with the gripper in "
        "the task's goal cone (forward and up)"
    )

    def observe(self, joints: JointObservation) -> dict[str, torch.Tensor]:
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
