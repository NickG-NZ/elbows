"""A servo's setpoint profile: how a position servo's internal setpoint moves toward a new goal.

Bus servos such as the STS3215 don't jump to a new goal: they move their setpoint toward it at up to
`max_speed`, accelerating and braking at up to `max_acceleration` (a trapezoidal profile), and the position loop
tracks the setpoint. A runtime that caps commanded speed (robotd's `max_speed_rad_s`) adds the same kind of limit.
Simulating it matters: a policy trained on targets applied at once can rely on that, and misbehave when the
robot's goals are slewed (see .notes/lessons.md).

Per joint, 0 means unlimited. Arrays are [num_envs, joints].
"""

from __future__ import annotations

import numpy as np


class SetpointProfile:
    def __init__(self, num_envs: int, max_speed: np.ndarray, max_acceleration: np.ndarray):
        self.max_speed = np.where(max_speed > 0, max_speed, np.inf)
        self.max_acceleration = np.where(max_acceleration > 0, max_acceleration, np.inf)
        self.unlimited = (max_speed <= 0) & (max_acceleration <= 0)
        joints = len(max_speed)
        self.position = np.zeros((num_envs, joints))
        self.velocity = np.zeros((num_envs, joints))

    @property
    def active(self) -> bool:
        return not bool(self.unlimited.all())

    def reset(self, env_ids: list[int], positions: np.ndarray) -> None:
        """Setpoints at rest at `positions` [len(env_ids), joints]."""
        self.position[env_ids] = positions
        self.velocity[env_ids] = 0.0

    def step(self, goal: np.ndarray, dt: float) -> np.ndarray:
        """Move every setpoint toward `goal` over `dt` seconds; the new setpoints."""
        error = goal - self.position
        distance = np.abs(error)
        direction = np.sign(error)
        # The fastest speed that can still stop at the goal, and that doesn't pass it within this step.
        braking_speed = np.sqrt(2 * self.max_acceleration * distance)
        desired = direction * np.minimum(np.minimum(self.max_speed, braking_speed), distance / dt)
        change = np.clip(desired - self.velocity, -self.max_acceleration * dt, self.max_acceleration * dt)
        self.velocity = np.where(np.isfinite(change), self.velocity + change, desired)
        self.position = self.position + self.velocity * dt
        passed = np.sign(goal - self.position) * direction < 0
        self.position = np.where(passed, goal, self.position)
        self.velocity = np.where(passed, 0.0, self.velocity)
        self.position = np.where(self.unlimited, goal, self.position)
        return self.position
