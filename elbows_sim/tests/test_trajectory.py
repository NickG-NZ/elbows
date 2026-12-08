import numpy as np
import pytest
from elbows_sim.core.setpoint import SetpointProfile
from elbows_sim.core.trajectory import minimum_jerk_feedforward


def test_quintic_boundary_conditions_and_time_scaling():
    start = np.array([0.1, 1.0, -0.4])
    end = np.array([0.6, -0.3, -0.4])
    delta = end - start
    path = minimum_jerk_feedforward(start, end, duration=2.0, samples=5, response_frequency=0, response_damping=1)
    np.testing.assert_array_equal(path.time, [0, 0.5, 1, 1.5, 2])
    np.testing.assert_allclose(path.position, start + np.outer([0, 0.103515625, 0.5, 0.896484375, 1], delta))
    np.testing.assert_array_equal(path.velocity[[0, -1]], 0)
    np.testing.assert_array_equal(path.acceleration[[0, -1]], 0)
    np.testing.assert_allclose(path.velocity[2], 1.875 * delta / 2)
    np.testing.assert_allclose(path.acceleration[1], 5.625 * delta / 4)
    np.testing.assert_array_equal(path.command, path.position)


def test_inverse_tracks_through_forward_response():
    omega = np.array([6.65, 8.28, 0.0])
    zeta = np.array([0.4, 0.8, 1.0])
    path = minimum_jerk_feedforward(
        [0.3, 0.1, 1.0], [-0.6, 0.7, 0.5], duration=1, samples=2001, response_frequency=omega, response_damping=zeta
    )
    np.testing.assert_array_equal(path.command[[0, -1]], path.position[[0, -1]])
    profile = SetpointProfile(1, np.zeros(3), np.zeros(3), omega, zeta)
    profile.reset([0], path.position[:1])
    # The forward simulator advances with semi-implicit Euler. Its residual scales with the sample interval.
    actual = [profile.step(command[None], path.time[1])[0] for command in path.command[1:]]
    np.testing.assert_allclose(actual, path.position[1:], atol=0.0015)


@pytest.mark.parametrize("invalid", [{"duration": 0}, {"response_frequency": -1}, {"samples": 1}])
def test_invalid_parameters(invalid):
    parameters = {"duration": 1, "response_frequency": 6, "response_damping": 0.5}
    with pytest.raises(ValueError):
        minimum_jerk_feedforward([0], [1], **(parameters | invalid))
