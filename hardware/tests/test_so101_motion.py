from __future__ import annotations

import math

import numpy as np
import pytest
from fake_servos import FakeServos
from hardware.feetech import FeetechBus
from hardware.so101.calibrate import Arm
from hardware.so101.motion import MOTIONS, Mapping, build, load_motion, run

from hardware import Calibration

JOINTS = ["a", "b"]


def _cal(direction=(1, -1)) -> Calibration:
    data = {
        "joints": JOINTS,
        "ids": [1, 2],
        "homing_offset": [0, 0],
        "center": [2048, 2048],
        "min": [1024, 1024],  # +-90 deg around the centre
        "max": [3072, 3072],
        "direction": list(direction),
        "sim_center": [2048, 2148],  # b's sim zero is 100 ticks (8.8 deg) off its centre
        "sim_aligned": [True, True],
        "sim_correction": [0.0, 0.0],
        "ticks_per_rev": 4096,
    }
    return Calibration("joint_ranges", 4, "motor_bus", data)


def test_trajectory_is_smooth_and_speed_limited():
    start = np.array([0.0, 10.0])
    traj = build(JOINTS, start, [(np.array([60.0, np.nan]), 1.0, 0.5)], max_speed=30.0)
    first = traj.segments[0]
    assert first.duration == pytest.approx(60 * math.pi / 2 / 30)  # stretched from 1 s to stay under 30 deg/s
    assert traj.peak_speed()[0] == pytest.approx(30.0)
    np.testing.assert_allclose(traj(0.0), start)
    np.testing.assert_allclose(traj(first.duration / 2), [30.0, 10.0])  # halfway; b, left out, holds
    np.testing.assert_allclose(traj(first.duration + 0.25), [60.0, 10.0])  # holding
    np.testing.assert_allclose(traj(traj.duration), start)  # back where it started
    v = np.diff([traj(t)[0] for t in np.linspace(0, first.duration, 200)])
    assert abs(v[0]) < 0.05 and abs(v[-1]) < 0.05  # starts and stops gently


def test_mapping_round_trips_and_clamps_to_the_margin():
    m = Mapping(_cal(), margin_deg=5.0)
    q = np.array([20.0, -30.0])
    np.testing.assert_allclose(m.to_deg(m.to_ticks(q)), q, atol=0.1)
    assert m.to_ticks(np.array([0.0, 0.0])).tolist() == [2048, 2148]
    lo, hi = m.to_ticks(np.array([-200.0, -200.0])), m.to_ticks(np.array([200.0, 200.0]))
    assert lo.tolist() == [1024 + 57, 3072 - 57] and hi.tolist() == [3072 - 57, 1024 + 57]  # 5 deg = 57 ticks
    traj = build(JOINTS, np.zeros(2), [(np.array([85.0, 0.0]), 3.0, 0.5)], max_speed=30.0)
    assert any("a +85.0" in v for v in m.violations(traj))  # within the 90 deg range but not the margin


def test_demo_motion_loads_for_the_so101():
    so101 = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
    wps = load_motion(MOTIONS / "demo.toml", so101)
    assert len(wps) > 10 and not np.isnan(wps[0][0]).any()  # the first waypoint sets every joint


def _arm(servos: FakeServos) -> Arm:
    return Arm(FeetechBus(servos), {"a": 1, "b": 2})


class _Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self) -> float:
        return self.t

    def sleep(self, s: float) -> None:
        self.t += max(s, 0.001)


def test_run_sets_goals_before_torque_and_follows_the_trajectory():
    servos = FakeServos({1: 2048, 2: 2148})
    servos.follow = True
    m = Mapping(_cal(), margin_deg=5.0)
    traj = build(JOINTS, np.zeros(2), [(np.array([30.0, -20.0]), 2.0, 0.5)], max_speed=30.0)
    clock = _Clock()
    report = run(_arm(servos), m, traj, 45.0, 600, 15.0, clock=clock, sleep=clock.sleep)
    assert report["status"] == "done"
    for motor in (1, 2):
        writes = [(addr, v) for kind, mot, addr, v in servos.log if mot == motor]
        torque_on = writes.index((40, 1))
        assert (42, [2048, 2148][motor - 1]) in writes[:torque_on]  # goal = present before torque
        assert (48, 600) in writes[:torque_on] and (46, round(45 * 4096 / 360)) in writes[:torque_on]
    assert servos.reg(1, 40, 1) == 1  # still holding: the caller releases
    sync_a = [v for kind, mot, addr, v in servos.log if kind == "sync" and mot == 1]
    assert max(sync_a) == pytest.approx(2048 + round(30 * 4096 / 360), abs=1)  # reached +30 deg
    assert sync_a[-1] == 2048  # and came back


def test_run_aborts_and_holds_when_a_joint_cannot_follow():
    servos = FakeServos({1: 2048, 2: 2148})
    servos.follow, servos.stuck = True, {2}
    m = Mapping(_cal(), margin_deg=5.0)
    traj = build(JOINTS, np.zeros(2), [(np.array([0.0, 60.0]), 2.0, 0.5)], max_speed=30.0)
    clock = _Clock()
    report = run(_arm(servos), m, traj, 45.0, 600, 15.0, clock=clock, sleep=clock.sleep)
    assert report["status"].startswith("aborted") and " b " in report["status"]
    last_goal_b = [v for kind, mot, addr, v in servos.log if kind == "sync" and mot == 2][-1]
    assert last_goal_b == servos.present(2)  # holds where it stopped


def test_hold_check_passes_healthy_servos_and_catches_a_stale_target():
    from hardware.so101.motion import HOLD_CHECK_DEG, hold_check

    servos = FakeServos({1: 2048, 2: 2148})
    servos.follow = True
    clock = _Clock()
    drift = hold_check(_arm(servos), 45.0, 600, clock=clock, sleep=clock.sleep)
    assert drift == {"a": 0.0, "b": 0.0}
    assert servos.reg(1, 40, 1) == 0 and servos.reg(2, 40, 1) == 0  # torque off after

    servos.stale = {1: 1296}  # what shoulder_pan chased on the real arm
    clock = _Clock()
    drift = hold_check(_arm(servos), 45.0, 600, clock=clock, sleep=clock.sleep)
    assert drift["a"] > HOLD_CHECK_DEG and drift["b"] == 0.0
    assert servos.reg(1, 40, 1) == 0  # torque off even though it failed
