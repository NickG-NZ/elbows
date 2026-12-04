"""The SO-101 pose runner's plans and their policy_prediction records, without robotd or hardware."""

import os
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("elbows_rt")

from elbows_learn.deploy.joints import JointOrder
from elbows_learn.deploy.so101_pose.robotd import PlanMaker, RunOptions

from elbows_rt import Node


def test_plan_and_prediction_keep_unmapped_joints_and_limit_steps():
    policy_joints = ["b", "a"]
    controller = SimpleNamespace(
        joints=policy_joints, control_dt=0.02, compute_action=lambda joints: np.array([1.0, -1.0])
    )
    order = JointOrder(policy_joints, ["a", "extra", "b"])
    plans = PlanMaker(controller, order, RunOptions(max_step=0.1, hold_steps=2))
    state = SimpleNamespace(
        stamp_ns=1_000,
        q_cmd=np.array([0.0, 0.5, 0.0], dtype=np.float32),
        q_meas=np.zeros(3, dtype=np.float32),
        qd_meas=np.zeros(3, dtype=np.float32),
    )
    plan, prediction = plans.next_plan(state)
    np.testing.assert_allclose(plan.waypoints, [[0, 0.5, 0], [-0.1, 0.5, 0.1], [-0.1, 0.5, 0.1], [-0.1, 0.5, 0.1]])
    assert prediction["context"]["robot_targets"] == [[-1.0, 0.5, 1.0]]  # before step limiting
    assert prediction["context"]["plan"]["seq"] == plan.seq

    node = Node(f"pose_prediction_pytest{os.getpid()}", "policy")
    subscriber = node.subscriber("policy_prediction", max_buffer=2)
    publisher = node.publisher("policy_prediction")
    prediction["context"]["outcome"] = "published"
    publisher.publish(prediction)
    received = subscriber.wait(0.2)
    assert received["outcome"] == 4 and received["plan"]["seq"] == plan.seq and received["plan"]["n"] == 4
    assert received["actions"][0][:2] == [1.0, -1.0]
