"""Small utilities used by joint-position policy nodes; not a universal action interface."""

from dataclasses import dataclass

import numpy as np


@dataclass
class JointObservation:
    """What the robot reports about its joints, in the controller's joint order."""

    # rad
    positions: np.ndarray
    # rad/s
    velocities: np.ndarray


def limit_step(targets: np.ndarray, commanded: np.ndarray, max_step: float) -> np.ndarray:
    """`targets` moved at most `max_step` (rad) from the `commanded` pose: a speed limit of max_step per step."""
    return np.clip(targets, commanded - max_step, commanded + max_step)
