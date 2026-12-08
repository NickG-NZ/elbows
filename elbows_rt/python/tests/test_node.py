"""The bindings: plans built from numpy, and a plan published by one local node reaching another."""

import os
import threading
import time

import numpy as np
import pytest

from elbows_rt import MAX_WAYPOINTS, ImageSubscriber, Node, Plan


def test_plan_from_waypoints():
    waypoints = np.arange(12, dtype=np.float64).reshape(2, 6) / 10
    plan = Plan(7, t0_ns=1_000, obs_stamp_ns=900, dt_ns=20_000_000, waypoints=waypoints)
    assert plan.state_targets is None
    assert plan.seq == 7
    assert plan.t0_ns == 1_000
    assert plan.dt_ns == 20_000_000
    np.testing.assert_allclose(plan.waypoints, waypoints, rtol=1e-6)


def test_plan_shape_checked():
    with pytest.raises(ValueError, match="state_targets"):
        Plan(1, 0, 0, 1, np.ones((2, 3)), state_targets=np.zeros((3, 2)))
    with pytest.raises(ValueError):
        Plan(1, 0, 0, 1, np.zeros((0, 6)))
    with pytest.raises(ValueError):
        Plan(1, 0, 0, 1, np.zeros((MAX_WAYPOINTS + 1, 6)))


def test_local_nodes_exchange_plans():
    robot = f"pytest{os.getpid()}"
    publisher = Node(robot, "policy").publisher("plan")
    subscriber = Node(robot, "listener").subscriber("plan")
    reference = np.full((2, 4), 0.6)
    plan = Plan(3, t0_ns=5, obs_stamp_ns=5, dt_ns=10, waypoints=np.ones((2, 4)), state_targets=reference)
    publisher.publish(plan)
    deadline = time.monotonic() + 2
    received = subscriber.latest()
    while received is None and time.monotonic() < deadline:
        time.sleep(0.01)
        received = subscriber.latest()
    assert received is not None
    np.testing.assert_allclose(received.state_targets, reference)
    assert received.seq == 3
    np.testing.assert_array_equal(received.waypoints, np.ones((2, 4)))


def test_wait_sleeps_until_a_plan_arrives():
    robot = f"pytestwait{os.getpid()}"
    subscriber = Node(robot, "listener").subscriber("plan")
    started = time.monotonic()
    assert subscriber.wait(0.05) is None
    assert time.monotonic() - started >= 0.05

    def publish_later():
        publisher = Node(robot, "policy").publisher("plan")  # ports belong to the thread that made them
        time.sleep(0.2)
        publisher.publish(Plan(9, t0_ns=0, obs_stamp_ns=0, dt_ns=1, waypoints=np.zeros((1, 6))))
        time.sleep(1)  # samples live in their publisher's memory

    threading.Thread(target=publish_later, daemon=True).start()
    started = time.monotonic()
    received = subscriber.wait(5)
    assert received is not None and received.seq == 9
    assert time.monotonic() - started < 2, "woken, not timed out"


def test_unknown_topics_and_services_are_refused():
    node = Node(f"pytest{os.getpid()}", "tool")
    with pytest.raises(ValueError):
        node.publisher("nope")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        node.call("nope")  # type: ignore[arg-type]


def test_camera_topics_use_subscriber():
    node = Node(f"pytestcamera{os.getpid()}", "viewer")
    frames = node.subscriber("camera/wrist")
    assert isinstance(frames, ImageSubscriber)
    assert frames.latest() is None
    for topic in ("camera/", "camera/wrist/extra", "unknown"):
        with pytest.raises(ValueError):
            node.subscriber(topic)


def test_camera_topics_reject_remote_nodes():
    node = Node(f"pytestremote{os.getpid()}", "viewer", remote="tcp/127.0.0.1:7447")
    with pytest.raises(ValueError, match="local-only"):
        node.subscriber("camera/wrist")


def test_diagnostic_arguments_checked_before_connecting():
    node = Node(f"pytest_log_{os.getpid()}", "policy")
    with pytest.raises(ValueError, match="severity"):
        node.log("invalid", "hello")
    with pytest.raises(ValueError, match="JSON object"):
        node.log("info", "hello", fields=[1, 2])


def test_subscriber_capacity_is_an_option():
    node = Node(f"pytestbuffer{os.getpid()}", "tool")
    publisher = node.publisher("plan")
    latest = node.subscriber("plan")
    buffered = node.subscriber("plan", max_buffer=3)
    for seq in range(1, 6):
        publisher.publish(Plan(seq, 0, 0, 1, np.zeros((1, 6))))
    assert latest.latest().seq == 5
    assert buffered.wait(0).seq == 3  # Older entries overflowed this subscriber's private queue.
    assert buffered.latest().seq == 5  # Explicit latest still skips the remaining backlog.
    assert buffered.latest() is None
    for invalid in (0, 65):
        with pytest.raises(RuntimeError, match="subscriber capacity"):
            node.subscriber("plan", max_buffer=invalid)
