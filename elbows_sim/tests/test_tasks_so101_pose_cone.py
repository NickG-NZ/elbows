"""Initial state and goal direction for the SO-101 joint-control experiment."""

import torch
from elbows_sim.tasks import So101Pose
from elbows_sim.tasks.so101_pose import GRIPPER_FRAME

from elbows_sim import TaskEnv, make_sim


def test_reset_restores_a_clear_start_and_randomizes_only_the_target():
    task = So101Pose(observe_previous_action=True)
    env = TaskEnv(task, make_sim("mujoco", task.scene, num_envs=4))
    try:
        env.reset(seed=5)
        start = env.sim.joint_pos()
        targets = task.target.clone()
        assert not env.sim.robot_contacts().any()
        torch.testing.assert_close(start, start[:1].expand_as(start))
        env.step(torch.full_like(start, 0.5))
        before = env.sim.joint_pos()
        task.reset(env.sim, torch.tensor([0, 2]), env.rng)
        torch.testing.assert_close(env.sim.joint_pos()[::2], start[::2])
        torch.testing.assert_close(task.previous_action[::2], env.sim.action_of(start[::2]))
        assert not torch.equal(task.target[::2], targets[::2])
        torch.testing.assert_close(env.sim.joint_pos()[1::2], before[1::2])
        torch.testing.assert_close(task.target[1::2], targets[1::2])
        env.reset(seed=5)
        torch.testing.assert_close(task.target, targets)
    finally:
        env.close()


def test_targets_are_in_the_goal_cone():
    task = So101Pose()
    env = TaskEnv(task, make_sim("mujoco", task.scene, num_envs=16))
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


def test_kinematic_goal_checks_match_mujoco_without_mutating_state():
    task = So101Pose()
    env = TaskEnv(task, make_sim("mujoco", task.scene, num_envs=64))
    task = env.task
    poses = task.sample_pose(64, torch.Generator().manual_seed(123))
    env.sim.set_joint_state(torch.arange(64), poses, torch.zeros_like(poses))
    reach = env.sim.frame_pos(GRIPPER_FRAME) - env.sim.frame_pos(task.shoulder_frame)
    frames = task.kinematics.positions(poses)
    torch.testing.assert_close(frames[GRIPPER_FRAME] - frames[task.shoulder_frame], reach, atol=1e-6, rtol=1e-5)
    expected = (reach / reach.norm(dim=-1, keepdim=True)) @ task.goal_cone_axis >= task.goal_cone_cos
    assert torch.equal(task.contains_goal(poses), expected)
    task.draw_goals(64, torch.Generator().manual_seed(12))
    torch.testing.assert_close(env.sim.joint_pos(), poses)
    env.close()
