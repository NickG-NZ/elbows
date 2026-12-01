"""The bindings: plans built from numpy, and a plan published by one local node reaching another."""

import os
import time

import numpy as np
import pytest

from elbows_rt import MAX_WAYPOINTS, Node, Plan


def test_plan_from_waypoints():
    waypoints = np.arange(12, dtype=np.float64).reshape(2, 6) / 10
    plan = Plan(7, t0_ns=1_000, obs_stamp_ns=900, dt_ns=20_000_000, waypoints=waypoints)
    assert plan.seq == 7
    assert plan.t0_ns == 1_000
    assert plan.dt_ns == 20_000_000
    np.testing.assert_allclose(plan.waypoints, waypoints, rtol=1e-6)


def test_plan_shape_checked():
    with pytest.raises(ValueError):
        Plan(1, 0, 0, 1, np.zeros((0, 6)))
    with pytest.raises(ValueError):
        Plan(1, 0, 0, 1, np.zeros((MAX_WAYPOINTS + 1, 6)))


def test_local_nodes_exchange_plans():
    robot = f"pytest{os.getpid()}"
    publisher = Node(robot, "policy").publisher("plan")
    subscriber = Node(robot, "listener").subscriber("plan")
    plan = Plan(3, t0_ns=5, obs_stamp_ns=5, dt_ns=10, waypoints=np.ones((2, 4)))
    publisher.publish(plan)
    deadline = time.monotonic() + 2
    received = subscriber.latest()
    while received is None and time.monotonic() < deadline:
        time.sleep(0.01)
        received = subscriber.latest()
    assert received is not None
    assert received.seq == 3
    np.testing.assert_array_equal(received.waypoints, np.ones((2, 4)))


def test_unknown_topics_and_services_are_refused():
    node = Node(f"pytest{os.getpid()}", "tool")
    with pytest.raises(ValueError):
        node.publisher("nope")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        node.call("nope")  # type: ignore[arg-type]
