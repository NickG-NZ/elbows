"""so101_pose draws its targets with the gripper in the goal cone: forward and up, clear of the table."""

import torch
from elbows_sim.tasks.so101_pose import GRIPPER_FRAME

from elbows_sim import make


def test_targets_are_in_the_goal_cone():
    env = make("so101_pose", num_envs=16)
    env.reset()
    task = env.task
    env_ids = torch.arange(16)
    env.sim.set_joint_state(env_ids, task.target, torch.zeros_like(task.target))
    reach = env.sim.frame_pos(GRIPPER_FRAME) - env.sim.frame_pos(task.shoulder_frame)
    elevation = torch.rad2deg(torch.atan2(reach[:, 2], reach[:, :2].norm(dim=-1)))
    assert torch.all(elevation >= 15 - 1e-3)
    assert torch.all(elevation <= 75 + 1e-3)
    assert torch.all(reach[:, 0] > 0)
    env.close()
