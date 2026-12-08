"""Rest-to-rest minimum-jerk trajectories and position feedforward for a second-order servo."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray


@dataclass(frozen=True)
class JointTrajectory:
    """Time in seconds; all other arrays have shape (samples, joints), in rad, rad/s, or rad/s²."""

    time: NDArray[np.float64]
    position: NDArray[np.float64]
    velocity: NDArray[np.float64]
    acceleration: NDArray[np.float64]
    command: NDArray[np.float64]


def minimum_jerk_feedforward(
    start: ArrayLike,
    end: ArrayLike,
    *,
    duration: float,
    response_frequency: ArrayLike,
    response_damping: ArrayLike,
    samples: int = 64,
) -> JointTrajectory:
    """Sample a minimum-jerk trajectory. Feedforward assumes a second-order position response for each joint.

    For desired position q, the required absolute position input is
    u = q + 2*zeta*q_dot/omega + q_ddot/omega². Frequency is in rad/s and damping is
    dimensionless. Each may be scalar or per joint. A zero frequency bypasses the response.
    Both endpoints are included, with zero desired velocity and acceleration. Command range
    and slew limits apply to u downstream; clipping u invalidates exact model tracking.
    """
    start = np.asarray(start, dtype=float)
    end = np.asarray(end, dtype=float)
    if start.ndim != 1 or not start.size or start.shape != end.shape:
        raise ValueError("start and end must be joint vectors of the same nonzero length")
    if not (np.isfinite(start).all() and np.isfinite(end).all()):
        raise ValueError("joint positions must be finite")
    if not np.isfinite(duration) or duration <= 0:
        raise ValueError("duration must be finite and positive")
    if not isinstance(samples, (int, np.integer)) or samples < 2:
        raise ValueError("samples must be an integer of at least 2")

    omega = np.broadcast_to(np.asarray(response_frequency, dtype=float), start.shape)
    zeta = np.broadcast_to(np.asarray(response_damping, dtype=float), start.shape)
    if not (np.isfinite(omega).all() and np.isfinite(zeta).all()) or np.any(omega < 0) or np.any(zeta < 0):
        raise ValueError("response frequencies and damping ratios must be finite and nonnegative")

    time = np.linspace(0.0, duration, samples)
    s = (time / duration)[:, None]
    delta = end - start
    position = start + delta * s**3 * (10 + s * (-15 + 6 * s))
    position[-1] = end
    velocity = delta * 30 * s**2 * (1 - s) ** 2 / duration
    acceleration = delta * 60 * s * (1 - s) * (1 - 2 * s) / duration**2
    inv_omega = np.divide(1.0, omega, out=np.zeros_like(omega), where=omega > 0)
    command = position + 2 * zeta * inv_omega * velocity + inv_omega**2 * acceleration
    return JointTrajectory(time, position, velocity, acceleration, command)
