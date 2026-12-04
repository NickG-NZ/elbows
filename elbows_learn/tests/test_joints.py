"""Joint order between a policy and a robot, matched by name."""

import numpy as np
import pytest
from elbows_learn.deploy.joints import JointOrder


def test_joint_order_selects_and_scatters_by_name():
    order = JointOrder(["b", "a"], ["a", "extra", "b"])
    robot = np.array([1.0, 2.0, 3.0])
    np.testing.assert_array_equal(order.to_policy(robot), [3.0, 1.0])
    commanded = np.array([10.0, 20.0, 30.0])
    np.testing.assert_array_equal(order.to_robot(np.array([5.0, 4.0]), commanded), [4.0, 20.0, 5.0])
    chunk = order.to_robot(np.array([[5.0, 4.0], [7.0, 6.0]]), commanded)
    np.testing.assert_array_equal(chunk, [[4.0, 20.0, 5.0], [6.0, 20.0, 7.0]])
    np.testing.assert_array_equal(commanded, [10.0, 20.0, 30.0])  # untouched


@pytest.mark.parametrize(("policy", "robot"), [(["a", "missing"], ["a", "b"]), (["a"], ["a", "a"])])
def test_joint_order_rejects_missing_or_duplicate_joints(policy, robot):
    with pytest.raises(ValueError):
        JointOrder(policy, robot)
