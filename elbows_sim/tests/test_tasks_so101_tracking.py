import pytest
import torch
from elbows_sim.tasks.pose import GRIPPER_FRAME
from elbows_sim.tasks.so101_motions import FAMILIES, MOVING_STEPS, SEGMENT, STEPS
from elbows_sim.tasks.so101_tracking import HISTORY, MOTION_DIM, PREVIEW, So101Tracking

from elbows_sim import TaskEnv, make_sim


@pytest.fixture
def env():
    task = So101Tracking(random_start=False)
    env = TaskEnv(task, make_sim("mujoco", task.scene, 8, "cpu"))
    try:
        yield env
    finally:
        env.close()


def test_motion_bank_and_pose_frames(env):
    task = env.task
    env.reset()
    bank = task.bank
    q, dq = bank.reference.chunk(2, -1)
    assert torch.equal(q[:, MOVING_STEPS:], q[:, -1:].expand_as(q[:, MOVING_STEPS:]))
    assert dq[:, :MOVING_STEPS:SEGMENT].abs().max() == 0
    assert dq[:, MOVING_STEPS:].abs().max() == 0
    torch.testing.assert_close(env.sim.target_of(env.sim.action_of(bank.command)), bank.command)
    pose = bank.pose[task.clip, 0]
    torch.testing.assert_close(env.sim.frame_pos(GRIPPER_FRAME), pose[:, :3, 3])
    torch.testing.assert_close(env.sim.frame_rot(GRIPPER_FRAME), pose[:, :3, :3])


def test_preview_history_and_partial_reset(env):
    task = env.task
    task.random_start = True
    obs = env.reset(seed=7)["policy"]
    assert (task.tick > 0).any() and (task.tick == 0).any()
    assert obs.shape == (env.num_envs, MOTION_DIM + HISTORY * 18)
    motion = obs[:, :MOTION_DIM].reshape(env.num_envs, -1, 12)
    for i, offset in enumerate(PREVIEW):
        torch.testing.assert_close(motion[:, i], task.bank.reference[task.clip, task.tick + offset])
    action = torch.zeros(env.num_envs, 6)
    env.step(action)
    torch.testing.assert_close(task.history[:, 0, 12:], action)
    torch.testing.assert_close(task.history[:, 1], obs[:, MOTION_DIM : MOTION_DIM + 18])
    before = task.observe(env.sim)["policy"]
    task.reset(env.sim, torch.tensor([0]), env.rng)
    after = task.observe(env.sim)["policy"]
    torch.testing.assert_close(after[1:], before[1:])
    torch.testing.assert_close(task.history[0], task.history[0, :1].expand(HISTORY, -1))
    task.tick[0] = STEPS - 1
    assert env.step(task.observe(env.sim)["expert"]).terminated.tolist() == [True] + [False] * 7


@pytest.mark.parametrize("family", FAMILIES)
def test_feedforward_tracks_full_clips(family):
    task = So101Tracking(family=family, random_start=False, motion_seed=31)
    env = TaskEnv(task, make_sim("mujoco", task.scene, 4, "cpu"))
    try:
        obs = env.reset()
        for _ in range(STEPS):
            result = env.step(obs["expert"])
            assert result.reward.isfinite().all()
            obs = result.obs
        stats = result.info["episode"]
        assert result.terminated.all() and (stats["length"] == STEPS).all()
        assert stats["finished"].all() and not stats["contact"].any()
        assert stats["joint_rmse"].mean() < 0.05
        assert stats["hand_mm"].mean() < 25
    finally:
        env.close()


def test_outcome_reward_is_independent_of_command_and_reference_arm_posture(env):
    task = env.task
    task.outcome_only = True
    env.reset()
    action = torch.ones(env.num_envs, 6)
    reward = task.reward(env.sim, action)
    # Keep the requested tool transform and opening fixed. Changing the arm reference
    # and velocity targets may change diagnostic errors but cannot change the reward.
    task.bank.reference[:, 0, :5] += 1
    task.bank.reference[:, 0, 6:] += 2
    torch.testing.assert_close(task.reward(env.sim, -action), reward)
    task.bank.reference[:, 0, 5] += 0.4
    assert (task.reward(env.sim, action) < reward).all()
