"""The catch-roll node's episodes: watching for a roll, acting at the control rate, ending; without robotd."""

import logging
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("elbows_rt")

from elbows_learn.deploy.joints import JointOrder
from elbows_learn.deploy.so101_catch_roll.robotd import CatchRollOptions, Episode
from elbows_learn.deploy.so101_pose.robotd import PlanMaker, RunOptions

JOINTS = ["a", "b"]


class FakeController:
    joints = JOINTS
    control_dt = 0.02

    def __init__(self):
        self.speed = None
        self.begun = 0
        self.seen = True
        self.last_visible = 0.7
        self.last_measurement = np.array([0.2, -0.1])
        self.cylinder = SimpleNamespace(diameter=0.05, length=0.1)
        self.occlusion_std = 0.12
        self.camera = SimpleNamespace(
            width=4, height=3, K=np.eye(3), dist=np.zeros(5), rotation=np.eye(3), position=np.zeros(3)
        )

    def forget(self):
        self.speed = None

    def see(self, rgb, time):
        return SimpleNamespace(box=np.zeros(4), score=1.0, mask=np.ones((2, 2), bool)) if self.seen else None

    def object_speed(self):
        return self.speed

    def object_state(self):
        return None if self.speed is None else np.zeros(13)

    def begin(self, positions):
        self.begun += 1

    def compute_action(self, joints):
        return np.array([0.5, -0.5])


def state(time_s: float):
    zeros = np.zeros(2, dtype=np.float32)
    return SimpleNamespace(stamp_ns=round(time_s * 1e9), q_cmd=zeros, q_meas=zeros, qd_meas=zeros)


def make_episode(controller, **options):
    order = JointOrder(JOINTS, JOINTS)
    run_options = RunOptions(max_step=0.08, hold_steps=2)
    plans = PlanMaker(controller, order, run_options)
    return Episode(controller, plans, order, CatchRollOptions(run=run_options, **options), logging.getLogger())


def test_waits_for_a_roll_then_acts_at_the_control_rate_until_time():
    controller = FakeController()
    episode = make_episode(controller, episode_seconds=1.0)
    frame = np.zeros((2, 2, 3), np.uint8)
    plans = []
    for cycle in range(300):  # robotd at 100 Hz, the camera at ~33 Hz
        now = cycle / 100
        if cycle == 50:
            controller.speed = 0.05  # moving, but too slowly to start
        if cycle == 100:
            controller.speed = 0.3
        if cycle % 3 == 0:
            episode.see(frame, round(now * 1e9))
        step = episode.step(state(now))
        if step is not None:
            plans.append((now, step))
    assert controller.begun == 1
    assert plans[0][0] == pytest.approx(1.0)
    assert 48 <= len(plans) <= 51  # 50 Hz for 1 s
    assert episode.phase == "done" and episode.end_reason == "time"
    plan, prediction = plans[0][1]
    np.testing.assert_allclose(plan.waypoints[1], [0.08, -0.08])  # step-limited from q_cmd
    assert prediction["context"]["camera_stamps"]["scene_camera"] == round(0.99 * 1e9)


def test_ends_when_the_object_is_lost():
    controller = FakeController()
    episode = make_episode(controller, lost_seconds=0.2)
    controller.speed = 0.3
    frame = np.zeros((2, 2, 3), np.uint8)
    episode.see(frame, 0)
    controller.seen = False
    for cycle in range(100):
        if cycle % 3 == 0:
            episode.see(frame, round(cycle / 100 * 1e9))
        episode.step(state(cycle / 100))
        if episode.phase == "done":
            break
    assert episode.end_reason == "object lost"
    assert cycle == pytest.approx(21, abs=1)


def test_records_what_the_episode_saw_and_did(tmp_path):
    controller = FakeController()
    episode = make_episode(controller, episode_seconds=1.0, record=tmp_path)
    controller.speed = 0.5
    episode.see(np.zeros((3, 4, 3), np.uint8), 0)
    episode.step(state(0.01))
    episode.step(state(0.03))
    path = tmp_path / "episode_000.npz"
    episode.record.save(path, controller, "runs/x", episode.start_time, "time")
    data = np.load(path)
    np.testing.assert_allclose(data["detections"][0, 6:], [0.7, 0.2, -0.1])
    assert data["frames"].shape == (1, 3, 4, 3)
    assert float(data["object_diameter"]) == 0.05
    assert str(data["policy"]) == "runs/x"
