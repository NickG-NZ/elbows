"""Fixed-capacity predictions use ordinary topic ports and never issue commands."""

import os

import pytest

from elbows_rt import MAX_WAYPOINTS, Node


def test_prediction_ports_validate_bounds_and_preserve_raw_actions():
    node = Node(f"prediction_pytest{os.getpid()}", "policy")
    commands = node.subscriber("plan")
    publisher = node.publisher("policy_prediction")
    subscriber = node.subscriber("policy_prediction", max_buffer=2)
    prediction = {
        "run_id": 123,
        "prediction_seq": 1,
        "obs_stamp_ns": 10,
        "received_ns": 20,
        "dt_ns": 5,
        "actions": [[0.5], [0.75]],
        "context": {
            "state_stamp_ns": 10,
            "q_meas": [0.0],
            "q_cmd": [0.0],
            "camera_stamps": {"wrist": 9},
            "outcome": "stale",
            "robot_targets": [[0.25], [0.375]],
        },
    }
    publisher.publish(prediction)
    received = subscriber.wait(0.2)
    assert received["run_id"] == 123
    assert received["n"] == 2 and received["n_model_joints"] == 1
    assert received["actions"][0][0] == 0.5
    assert received["targets"][0][0] == 0.25
    assert received["actions"][2] == [0.0] * 64
    assert received["outcome"] == 1
    assert commands.latest() is None
    for changes in (
        {"actions": [[0.5, 0.75], [0.5]]},
        {"actions": [[float("nan")]]},
        {"actions": [[0.5]] * (MAX_WAYPOINTS + 1)},
        {"prediction_seq": 0},
    ):
        with pytest.raises(ValueError):
            publisher.publish({**prediction, **changes})
    assert subscriber.latest() is None
