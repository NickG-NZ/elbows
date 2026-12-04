"""Servo setpoint profiles: speed and acceleration limits, no overshoot, and the SO-101 robotd actuator file."""

import numpy as np
import pytest
import torch
from elbows_sim.core.actuators import PositionServo
from elbows_sim.core.setpoint import SetpointProfile
from elbows_sim.tasks import So101Pose

from elbows_sim import TaskEnv, make_sim

DT = 0.005


def run(profile: SetpointProfile, goal: float, seconds: float) -> np.ndarray:
    goals = np.full((1, 1), goal)
    return np.array([profile.step(goals, DT)[0, 0] for _ in range(round(seconds / DT))])


def test_speed_and_acceleration_limits_without_overshoot():
    profile = SetpointProfile(1, np.array([1.0]), np.array([8.0]))
    path = run(profile, 1.0, 2.0)
    speeds = np.diff(np.concatenate([[0.0], path])) / DT
    assert speeds.max() <= 1.0 + 1e-9
    assert np.diff(speeds).max() <= 8.0 * DT + 1e-9  # accelerating
    assert path.max() <= 1.0  # no overshoot
    assert path[-1] == pytest.approx(1.0)
    assert path[round(0.5 / DT)] < 0.5  # slower than an instant jump


def test_speed_limit_alone():
    profile = SetpointProfile(1, np.array([1.0]), np.array([0.0]))
    path = run(profile, 0.5, 1.0)
    assert np.isfinite(path).all()
    assert path[round(0.25 / DT)] == pytest.approx(0.25, abs=0.01)
    assert path[-1] == pytest.approx(0.5)


def test_response_stage_is_an_underdamped_second_order_filter():
    profile = SetpointProfile(1, np.array([0.0]), np.array([0.0]), np.array([6.73]), np.array([0.43]))
    assert profile.active
    path = run(profile, 1.0, 3.0)
    assert path[0] < 0.01  # responds gradually, not at once
    assert 1.1 < path.max() < 1.3  # overshoot of a damping ratio of 0.43 is ~22 %
    assert path[-1] == pytest.approx(1.0, abs=0.02)


def test_unlimited_joints_follow_the_goal_at_once():
    profile = SetpointProfile(1, np.array([0.0]), np.array([0.0]))
    assert not profile.active
    assert run(profile, 0.7, DT)[0] == 0.7


def test_torque_limit_is_a_fraction():
    with pytest.raises(ValueError):
        PositionServo(stall_torque=1.0, no_load_speed=1.0, kp=1.0, torque_limit=1.5)


def test_so101_robotd_actuators_slew_the_joints():
    task = So101Pose(actuators="actuators_robotd.toml")
    env = TaskEnv(task, make_sim("mujoco", task.scene, num_envs=1))
    env.reset(seed=0)
    start = torch.zeros(1, env.spec.action_dim)  # arm forward and level, clear of the table
    env.sim.set_joint_state(torch.tensor([0]), start, torch.zeros_like(start))
    target = start.clone()
    target[0, 0] += 0.5
    env.sim.set_action(env.sim.action_of(target))
    positions = []
    for _ in range(150):  # 3 s at 50 Hz
        env.sim.step()
        positions.append(env.sim.joint_pos()[0, 0].item())
    moved = np.array(positions) - start[0, 0].item()
    assert moved[4] < 0.1  # after 0.1 s: < 0.1 rad (1 rad/s at most, and the slow response)
    assert moved.max() > 0.52  # the fitted response is underdamped: it overshoots
    assert moved[-1] == pytest.approx(0.5, abs=0.03)
    env.close()
