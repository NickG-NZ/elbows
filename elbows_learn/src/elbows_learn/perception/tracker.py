"""Track a cylinder rolling on the table from timestamped position measurements, and give the policy its state.

A constant-velocity Kalman filter on the table plane (x, y, vx, vy). Measurements that fall outside a gate around the
prediction are rejected (and restart the track if they keep coming); missed frames just coast. A measurement far from
the prediction (an impact) inflates the velocity's uncertainty so the filter catches up. When the recent measurements
all lie within a few millimetres of each other, the object is taken to be at rest and its velocity is set to zero,
so measurement noise doesn't read as motion. `state(t)` returns
what the simulator's `body_state` would: position (the axis at height = radius), quaternion, linear and angular
velocity. A rolling cylinder's axis is horizontal and across its motion, and it spins at speed / radius about it;
at rest the axis comes from the footprint, or stays as it was.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
from elbows_sim.tasks.so101_catch_roll import horizontal_axis_quaternion
from jaxtyping import Float


@dataclass
class TrackerConfig:
    measurement_std: float = 0.004  # m, per position measurement
    acceleration_std: float = 0.2  # m/s^2, the process noise: rolling objects change speed slowly...
    impact_innovation: float = 3.0  # ...but a measurement this many standard deviations off is an impact:
    impact_velocity_std: float = 0.3  # m/s added to the velocity's uncertainty
    rest_window: float = 0.15  # s of recent measurements that decide whether the object is at rest
    rest_spread: float = 0.006  # m: all within this of their mean means at rest; 0 turns rest detection off
    gate: float = 4.0  # reject measurements more than this many standard deviations from the prediction
    restart_after: int = 3  # consecutive rejected measurements that restart the track
    rolling_speed: float = 0.05  # m/s: faster than this, the axis follows the motion


@dataclass
class RollTracker:
    radius: float  # m
    config: TrackerConfig = field(default_factory=TrackerConfig)
    x: Float[np.ndarray, " 4"] | None = None  # px, py, vx, vy
    P: Float[np.ndarray, "4 4"] | None = None
    time: float | None = None  # of the last update (s)
    recent: list = field(default_factory=list)  # (time, position) of measurements within the rest window
    axis: Float[np.ndarray, " 2"] = field(default_factory=lambda: np.array([0.0, 1.0]))
    rejected: int = 0

    @property
    def tracking(self) -> bool:
        return self.x is not None

    def _predict(self, x, P, dt):
        F = np.eye(4)
        F[0, 2] = F[1, 3] = dt
        q = self.config.acceleration_std**2
        G = np.array([[dt * dt / 2, 0], [0, dt * dt / 2], [dt, 0], [0, dt]])
        return F @ x, F @ P @ F.T + q * (G @ G.T)

    def update(
        self,
        position: Float[np.ndarray, " 2"],
        time: float,
        axis: Float[np.ndarray, " 2"] | None = None,
        std_scale: float = 1.0,
    ):
        """Add a measurement of the axis's midpoint on the table, taken at `time` (s). `std_scale` widens its
        uncertainty, e.g. for a detection the arm partly hides."""
        r2 = (self.config.measurement_std * std_scale) ** 2
        if self.x is None:
            self.x = np.array([position[0], position[1], 0.0, 0.0])
            self.P = np.diag([r2, r2, 0.5**2, 0.5**2])
            self.time = time
        else:
            x, P = self._predict(self.x, self.P, max(time - self.time, 0.0))
            H = np.eye(2, 4)
            S = H @ P @ H.T + r2 * np.eye(2)
            innovation = position - H @ x
            distance2 = innovation @ np.linalg.solve(S, innovation)
            if distance2 > self.config.gate**2 and self.config.impact_velocity_std > 0:
                # An impact rather than an outlier? Widen the velocity's uncertainty and test again.
                P = P + np.diag([0, 0, self.config.impact_velocity_std**2, self.config.impact_velocity_std**2])
                S = H @ P @ H.T + r2 * np.eye(2)
                distance2 = innovation @ np.linalg.solve(S, innovation)
            elif distance2 > self.config.impact_innovation**2:
                P = P + np.diag([0, 0, self.config.impact_velocity_std**2, self.config.impact_velocity_std**2])
                S = H @ P @ H.T + r2 * np.eye(2)
            if distance2 > self.config.gate**2:
                self.rejected += 1
                if self.rejected >= self.config.restart_after:
                    self.x = None
                    self.rejected = 0
                    self.update(position, time, axis)
                return
            K = P @ H.T @ np.linalg.inv(S)
            self.x = x + K @ innovation
            self.P = (np.eye(4) - K @ H) @ P
            self.time = time
            self.rejected = 0
        if std_scale <= 1.0:  # a doubtful measurement neither proves nor disproves rest
            self._detect_rest(np.asarray(position, float), time)
        if np.hypot(self.x[2], self.x[3]) > self.config.rolling_speed:
            velocity = self.x[2:] / np.hypot(self.x[2], self.x[3])
            self.axis = np.array([-velocity[1], velocity[0]])
        elif axis is not None:
            # Keep the sign that's nearest the current axis (a footprint's direction has no sign).
            self.axis = axis if axis @ self.axis >= 0 else -axis

    def _detect_rest(self, position: Float[np.ndarray, " 2"], time: float) -> None:
        self.recent = [(t, p) for t, p in self.recent if t > time - self.config.rest_window] + [(time, position)]
        if self.config.rest_spread <= 0 or self.recent[0][0] > time - 0.8 * self.config.rest_window:
            return  # rest detection off, or not enough history yet
        points = np.array([p for _, p in self.recent])
        if np.linalg.norm(points - points.mean(axis=0), axis=1).max() < self.config.rest_spread:
            self.x[0:2] = points.mean(axis=0)
            self.x[2:] = 0.0
            self.P[2:, :] = 0.0
            self.P[:, 2:] = 0.0
            self.P[2, 2] = 0.01**2
            self.P[3, 3] = 0.01**2

    def state(self, time: float | None = None) -> Float[np.ndarray, " 13"]:
        """The body state (position, quaternion, linear velocity, angular velocity), extrapolated to `time`."""
        if self.x is None:
            raise RuntimeError("no measurement yet")
        x = self.x if time is None else self._predict(self.x, self.P, max(time - self.time, 0.0))[0]
        axis = torch.tensor([[self.axis[0], self.axis[1], 0.0]], dtype=torch.float32)
        quaternion = horizontal_axis_quaternion(axis)[0].numpy()
        velocity = np.array([x[2], x[3], 0.0])
        angular = np.array([-x[3], x[2], 0.0]) / self.radius  # rolling without slipping: z x v / r
        return np.concatenate([[x[0], x[1], self.radius], quaternion, velocity, angular])
