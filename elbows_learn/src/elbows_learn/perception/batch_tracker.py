"""`RollTracker` for many environments at once, in torch: the same filter, so a policy can train on what the real
robot's tracker will tell it.

Each env's x and y share one 2x2 (position, velocity) covariance, since the filter treats both axes alike (one
measurement noise, one process noise, impacts inflating both velocities). Updates take a mask of the envs with a
measurement; the rest coast. `tests/test_perception.py` checks it against `RollTracker` measurement by measurement.
"""

from __future__ import annotations

import math

import torch
from elbows_sim.tasks.so101_catch_roll import horizontal_axis_quaternion
from jaxtyping import Bool, Float
from torch import Tensor

from .tracker import TrackerConfig

RECENT = 8  # measurements kept for rest detection: a 0.15 s window holds 5 at 30 FPS


class BatchRollTracker:
    def __init__(self, num_envs: int, config: TrackerConfig, device: torch.device | str = "cpu"):
        self.config = config
        self.position = torch.zeros(num_envs, 2, device=device)
        self.velocity = torch.zeros(num_envs, 2, device=device)
        self.covariance = torch.zeros(num_envs, 2, 2, device=device)  # (position, velocity), per axis
        self.time = torch.zeros(num_envs, device=device)
        self.tracking = torch.zeros(num_envs, dtype=torch.bool, device=device)
        self.rejected = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.recent_time = torch.full((num_envs, RECENT), -math.inf, device=device)
        self.recent_position = torch.zeros(num_envs, RECENT, 2, device=device)
        self.axis = torch.zeros(num_envs, 2, device=device)
        self.axis[:, 1] = 1.0

    def reset(self, env_ids: Tensor) -> None:
        self.tracking[env_ids] = False
        self.rejected[env_ids] = 0
        self.recent_time[env_ids] = -math.inf
        self.axis[env_ids] = torch.tensor([0.0, 1.0], device=self.axis.device)

    def _start(self, mask: Bool[Tensor, " n"], position: Float[Tensor, "n 2"], time: Float[Tensor, " n"]) -> None:
        r2 = self.config.measurement_std**2
        start = torch.tensor([[r2, 0.0], [0.0, 0.25]], device=position.device)
        self.position = torch.where(mask[:, None], position, self.position)
        self.velocity = torch.where(mask[:, None], 0.0, self.velocity)
        self.covariance = torch.where(mask[:, None, None], start, self.covariance)
        self.time = torch.where(mask, time, self.time)
        self.tracking |= mask
        self.rejected = torch.where(mask, 0, self.rejected)

    def update(
        self,
        mask: Bool[Tensor, " n"],
        position: Float[Tensor, "n 2"],
        time: Float[Tensor, " n"],
        axis: Float[Tensor, "n 2"],
    ) -> None:
        """A measurement of the axis's midpoint on the table, taken at `time` (s), and the footprint's axis, for the
        envs in `mask`."""
        config = self.config
        r2 = config.measurement_std**2
        new = mask & ~self.tracking
        old = mask & self.tracking
        # Predict.
        dt = (time - self.time).clamp(min=0.0)
        P = self.covariance
        p00 = P[:, 0, 0] + 2 * dt * P[:, 0, 1] + dt * dt * P[:, 1, 1] + config.acceleration_std**2 * dt**4 / 4
        p01 = P[:, 0, 1] + dt * P[:, 1, 1] + config.acceleration_std**2 * dt**3 / 2
        p11 = P[:, 1, 1] + config.acceleration_std**2 * dt * dt
        predicted = self.position + self.velocity * dt[:, None]
        innovation = position - predicted
        distance2 = innovation.square().sum(-1) / (p00 + r2)
        # A large innovation is taken for an impact: widen the velocity's uncertainty. (As in `RollTracker`, this
        # changes neither the gate, which depends on the position's variance only, nor this measurement's gain.)
        inflate = distance2 > config.impact_innovation**2
        p11 = p11 + torch.where(inflate, config.impact_velocity_std**2, 0.0)
        rejected = old & (distance2 > config.gate**2)
        accepted = old & ~rejected
        # Correct.
        s = p00 + r2
        gain_position = p00 / s
        gain_velocity = p01 / s
        self.position = torch.where(accepted[:, None], predicted + gain_position[:, None] * innovation, self.position)
        self.velocity = torch.where(
            accepted[:, None], self.velocity + gain_velocity[:, None] * innovation, self.velocity
        )
        corrected = torch.stack(
            [
                torch.stack([p00 - gain_position * p00, p01 - gain_position * p01], -1),
                torch.stack([p01 - gain_velocity * p00, p11 - gain_velocity * p01], -1),
            ],
            -2,
        )
        self.covariance = torch.where(accepted[:, None, None], corrected, self.covariance)
        self.time = torch.where(accepted, time, self.time)
        self.rejected = torch.where(accepted, 0, self.rejected + rejected.long())
        # Too many rejections in a row: start again from this measurement.
        restart = rejected & (self.rejected >= config.restart_after)
        self._start(new | restart, position, time)
        updated = new | accepted | restart
        self._detect_rest(updated, position, time)
        self._update_axis(updated, axis)

    def _detect_rest(self, mask: Bool[Tensor, " n"], position: Float[Tensor, "n 2"], time: Float[Tensor, " n"]):
        config = self.config
        self.recent_time = torch.where(
            mask[:, None], torch.cat([self.recent_time[:, 1:], time[:, None]], 1), self.recent_time
        )
        self.recent_position = torch.where(
            mask[:, None, None],
            torch.cat([self.recent_position[:, 1:], position[:, None]], 1),
            self.recent_position,
        )
        if config.rest_spread <= 0:
            return
        valid = self.recent_time > (time - config.rest_window)[:, None]
        oldest = torch.where(valid, self.recent_time, math.inf).amin(1)
        enough = oldest <= time - 0.8 * config.rest_window
        weights = valid.float()[..., None]
        mean = (self.recent_position * weights).sum(1) / weights.sum(1).clamp(min=1.0)
        spread = torch.where(valid, (self.recent_position - mean[:, None]).norm(dim=-1), 0.0).amax(1)
        rest = mask & enough & (spread < config.rest_spread)
        self.position = torch.where(rest[:, None], mean, self.position)
        self.velocity = torch.where(rest[:, None], 0.0, self.velocity)
        at_rest = torch.zeros_like(self.covariance)
        at_rest[:, 0, 0] = self.covariance[:, 0, 0]
        at_rest[:, 1, 1] = 0.01**2
        self.covariance = torch.where(rest[:, None, None], at_rest, self.covariance)

    def _update_axis(self, mask: Bool[Tensor, " n"], axis: Float[Tensor, "n 2"]) -> None:
        speed = self.velocity.norm(dim=-1, keepdim=True)
        rolling = speed > self.config.rolling_speed
        across = torch.stack([-self.velocity[:, 1], self.velocity[:, 0]], -1) / speed.clamp(min=1e-9)
        # A footprint's direction has no sign: keep the one nearest the current axis.
        footprint = torch.where((axis * self.axis).sum(-1, keepdim=True) >= 0, axis, -axis)
        chosen = torch.where(rolling, across, footprint)
        self.axis = torch.where(mask[:, None], chosen, self.axis)

    def state(self, radius: Float[Tensor, " n"]) -> Float[Tensor, "n 13"]:
        """The body state (position, quaternion, linear velocity, angular velocity) as of each env's last
        measurement, as `RollTracker.state()` gives it."""
        n = len(radius)
        zeros = torch.zeros(n, 1, device=radius.device)
        axis = torch.cat([self.axis, zeros], -1)
        velocity = torch.cat([self.velocity, zeros], -1)
        angular = torch.cat([-self.velocity[:, 1:2], self.velocity[:, 0:1], zeros], -1) / radius[:, None]
        return torch.cat([self.position, radius[:, None], horizontal_axis_quaternion(axis), velocity, angular], -1)
