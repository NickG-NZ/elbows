"""A position servo's setpoint: how what the simulated servo tracks follows the commanded goal.

Two stages, each optional per joint (0 turns it off):
1. Profile. The setpoint moves toward the goal at up to `max_speed`, accelerating and braking at up to
   `max_acceleration` (a trapezoidal profile), as a bus servo's Goal_Speed/Acceleration or a runtime's speed
   cap (robotd's `max_speed_rad_s`) do.
2. Response. The tracked setpoint follows the profile through a second-order filter,
   y'' = w^2 (s - y) - 2 z w y', with natural frequency `response_frequency` (w, rad/s) and damping ratio
   `response_damping` (z): the servo's measured position response, identified from a recording. It reproduces
   how a real servo lags and overshoots in free motion; the simulated actuator under it stays stiff, so it doesn't
   model compliance under load or contact.

Simulating these matters: a policy trained on targets applied at once can rely on that, and misbehave on a robot
whose servos respond slower (see .notes/lessons.md). Arrays are [num_envs, joints].
"""

from __future__ import annotations

import numpy as np


class SetpointProfile:
    def __init__(
        self,
        num_envs: int,
        max_speed: np.ndarray,
        max_acceleration: np.ndarray,
        response_frequency: np.ndarray | None = None,
        response_damping: np.ndarray | None = None,
    ):
        joints = len(max_speed)
        self.max_speed = np.where(max_speed > 0, max_speed, np.inf)
        self.max_acceleration = np.where(max_acceleration > 0, max_acceleration, np.inf)
        self.unlimited = (max_speed <= 0) & (max_acceleration <= 0)
        frequency = np.zeros(joints) if response_frequency is None else np.asarray(response_frequency, float)
        damping = np.ones(joints) if response_damping is None else np.asarray(response_damping, float)
        self.responding = frequency > 0
        # Each env's own response, starting from the joints' (`set_response` varies it per env).
        self.base_response_frequency, self.base_response_damping = frequency, damping
        self.response_frequency = np.tile(frequency, (num_envs, 1))
        self.response_damping = np.tile(damping, (num_envs, 1))
        self.position = np.zeros((num_envs, joints))
        self.velocity = np.zeros((num_envs, joints))
        self.response_position = np.zeros((num_envs, joints))
        self.response_velocity = np.zeros((num_envs, joints))

    @property
    def active(self) -> bool:
        return not bool(self.unlimited.all()) or bool(self.responding.any())

    def reset(self, env_ids: list[int], positions: np.ndarray) -> None:
        """Setpoints at rest at `positions` [len(env_ids), joints]."""
        self.position[env_ids] = positions
        self.velocity[env_ids] = 0.0
        self.response_position[env_ids] = positions
        self.response_velocity[env_ids] = 0.0

    def set_response(self, env_ids: list[int], frequency_scale: np.ndarray, damping_scale: np.ndarray) -> None:
        """Scale the envs' response frequency and damping [len(env_ids), joints] from the joints' own."""
        self.response_frequency[env_ids] = self.base_response_frequency * frequency_scale
        self.response_damping[env_ids] = self.base_response_damping * damping_scale

    def step(self, goal: np.ndarray, dt: float) -> np.ndarray:
        """Advance both stages toward `goal` by `dt` seconds; the setpoints the servos track."""
        profiled = self.step_profile(goal, dt)
        return self.step_response(profiled, dt)

    def step_response(self, setpoint: np.ndarray, dt: float) -> np.ndarray:
        """The second-order response to `setpoint` (semi-implicit Euler), for joints that have one."""
        frequency = self.response_frequency
        acceleration = frequency**2 * (setpoint - self.response_position)
        acceleration -= 2 * self.response_damping * frequency * self.response_velocity
        self.response_velocity = self.response_velocity + acceleration * dt
        self.response_position = self.response_position + self.response_velocity * dt
        return np.where(self.responding, self.response_position, setpoint)

    def step_profile(self, goal: np.ndarray, dt: float) -> np.ndarray:
        """Move every profiled setpoint toward `goal` over `dt` seconds."""
        error = goal - self.position
        distance = np.abs(error)
        direction = np.sign(error)
        # The fastest speed that can still stop at the goal, and that doesn't pass it within this step.
        with np.errstate(invalid="ignore"):  # inf * 0 where acceleration is unlimited and the goal reached
            braking_speed = np.sqrt(2 * self.max_acceleration * distance)
        braking_speed = np.where(np.isinf(self.max_acceleration), np.inf, braking_speed)
        desired = direction * np.minimum(np.minimum(self.max_speed, braking_speed), distance / dt)
        change = np.clip(desired - self.velocity, -self.max_acceleration * dt, self.max_acceleration * dt)
        self.velocity = np.where(np.isfinite(change), self.velocity + change, desired)
        self.position = self.position + self.velocity * dt
        passed = np.sign(goal - self.position) * direction < 0
        self.position = np.where(passed, goal, self.position)
        self.velocity = np.where(passed, 0.0, self.velocity)
        self.position = np.where(self.unlimited, goal, self.position)
        return self.position
