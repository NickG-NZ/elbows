"""Paired launches, tracking, delayed observations and end-of-episode scoring."""

import pytest
import torch
from elbows_sim.tasks.so101_catch_roll import OBJECT, RandomisationConfig
from elbows_sim.tasks.so101_reactive_execution import (
    HOLD_STEPS,
    SCENARIOS,
    So101ReactiveExecution,
)

from elbows_sim import TaskEnv, make_sim


@pytest.fixture
def env():
    task = So101ReactiveExecution()
    env = TaskEnv(task, make_sim("mujoco", task.scene, 6, "cpu"))
    try:
        yield env
    finally:
        env.close()


def test_matched_physics_and_hidden_launch(env):
    task = env.task
    initial, rolls = {}, {}
    for case in SCENARIOS:
        task.scenario = case
        initial[case] = env.reset(seed=31)["policy"]
        assert (task.pause < task.launch).all()
        assert (task.launch < task.pause + task.duration).all()
        for _ in range(int(task.launch.min()) - 1):
            env.step(env.sim.action_of(task.reference(1)))
        assert env.sim.body_state(OBJECT)[:, 7:10].norm(dim=-1).max() < 0.001
        env.step(env.sim.action_of(task.reference(1)))
        rolls[case] = env.sim.body_state(OBJECT)
    for case in SCENARIOS:
        torch.testing.assert_close(initial[case][:, :-1], initial["still"][:, :-1])
        assert (initial[case][:, -1] == int(case == "pass")).all()
    torch.testing.assert_close(rolls["save"], rolls["pass"])
    assert rolls["save"][:, 8].abs().max() > 0.39
    assert rolls["settle"][:, 8].abs().max() < 0.09


@pytest.mark.parametrize("case", SCENARIOS)
def test_nominal_playback(env, case):
    task = env.task
    task.scenario = case
    obs = env.reset(seed=31)
    assert obs["policy"].shape == (env.num_envs, *env.spec.observations["policy"].shape)
    torch.testing.assert_close(env.mirror_observation(env.mirror_observation(obs))["policy"], obs["policy"])
    for _ in range(task.max_episode_steps):
        action = obs["policy"][:, task.catch_roll_dim : task.catch_roll_dim + task.num_joints]
        torch.testing.assert_close(env.sim.target_of(action), task.reference(1))
        result = env.step(action)
        assert result.reward.isfinite().all()
        obs = result.obs
    assert result.terminated.all() and not result.truncated.any()
    stats = result.info["episode"]
    assert (stats["success"] == int(case != "save")).all()
    assert stats["reach"].all() and not stats["touched"].any()
    assert stats["tracking_rmse"].max() < 0.05
    assert not task.hold.any() and not task.tick.any()


def test_launch_respects_sensor_delay():
    task = So101ReactiveExecution(scenario="save", randomisation=RandomisationConfig(object_delay=(0.04, 0.04)))
    env = TaskEnv(task, make_sim("mujoco", task.scene, 1, "cpu"))
    try:
        env.reset()
        task.launch[:] = 1
        for tick in (1, 2, 3):
            obs = env.step(env.sim.action_of(task.reference(1))).obs["policy"]
            assert env.sim.body_state(OBJECT)[0, 8].abs() > 0.35
            assert bool(obs[0, 24:27].norm() > 0.35) == (tick == 3)
    finally:
        env.close()


def test_success_requires_recovery_release_and_sustained_hold(env, monkeypatch):
    task = env.task
    task.scenario = "save"
    env.reset()
    task.tick[:] = task.max_episode_steps - HOLD_STEPS
    task.launch[:] = 25
    task.launch[0] = task.tick[0] + 1
    force = torch.zeros(env.num_envs)
    monkeypatch.setattr(env.sim, "robot_contact_force", lambda allowed_bodies=(): force * (not allowed_bodies))
    # Put the arm at its target except world 1, which stopped the object but never finished its reach.
    q = task.end.clone()
    q[1] = task.start[1]
    env.sim.set_joint_state(torch.arange(env.num_envs), q, torch.zeros_like(q))
    for step in range(HOLD_STEPS):
        task.tick += 1
        force[0] = float(step == 0)  # premature contact
        force[2] = float(step == 2)  # released too late to complete the dwell
        force[3] = 1  # still holding the cylinder
        task.reward(env.sim, env.sim.action_of(q))
    stats = task.metrics(env.sim)
    assert stats["invalid_contact"].tolist() == [1, 0, 0, 0, 0, 0]
    assert stats["success"].tolist() == [0, 0, 0, 0, 1, 1]
    task.reset(env.sim, torch.tensor([0, 4]), env.rng)
    assert not task.invalid_contact.any()
    assert task.hold[4] == 0 and task.hold[5] == HOLD_STEPS


def test_delay_experiment_keeps_same_first_batch(env):
    config = RandomisationConfig(action_delay=(0.005, 0.03), object_delay=(0.02, 0.08))
    delayed = So101ReactiveExecution(randomisation=config)
    other = TaskEnv(delayed, make_sim("mujoco", delayed.scene, env.num_envs, "cpu"))
    try:
        torch.testing.assert_close(env.reset(seed=31)["policy"], other.reset(seed=31)["policy"])
        for name in ("case", "launch", "roll_velocity", "pause", "duration", "end", "curve"):
            torch.testing.assert_close(getattr(env.task, name), getattr(delayed, name))
        assert (delayed.object_delay >= 1).all()
    finally:
        other.close()


def test_joint_tracking_credits_progress_even_with_large_wrist_error():
    pose = So101ReactiveExecution()
    joint = So101ReactiveExecution(tracking_reward="joint")
    difference = torch.zeros(4, 6)
    difference[1:, 3] = 1.4
    difference[1, 0] = 0.5
    difference[3, 3] = 1.3
    original = pose._tracking_score(difference)
    torch.testing.assert_close(original, torch.exp(-difference.square().mean(-1) / 0.015))
    assert original[1:].max() < 1e-8
    scores = joint._tracking_score(difference)
    assert scores[1] < scores[2] < scores[3] < scores[0] == 1
    torch.testing.assert_close(scores, joint._tracking_score(-difference))
