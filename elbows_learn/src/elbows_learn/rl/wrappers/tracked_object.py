"""The object as the real robot's camera tracker reports it, for `so101_catch_roll`.

Instead of the object's exact (delayed) state, the policy observes `BatchRollTracker`'s estimate, the same filter
that runs on the robot (`perception/tracker.py`), fed by simulated camera measurements: frames at the camera's rate
with a random phase, each measuring the object as it was the task's `object_delay` earlier; position errors per
episode (a bias, from calibration and the size estimate) and per frame (detection jitter, with occasional outliers);
frames with no detection; and, when the gripper is near, detections shifted away from it and missed more often, as
the arm hides part of the object. Error sizes come from the perception-in-the-loop tests in simulation
(`.notes/research/rl-policies.md`, Perception): 3.6 mm median (18 mm p95) with the arm clear, 10 mm median near the
gripper. The object's height is the radius the policy is told (with the task's size error), as on the robot.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from elbows_sim.tasks.pose import GRIPPER_FRAME
from elbows_sim.tasks.so101_catch_roll import So101CatchRoll, body_z_axis
from jaxtyping import Bool, Float, Int
from torch import Tensor

from elbows_sim import Sim

from ...perception.batch_tracker import BatchRollTracker
from ...perception.tracker import TrackerConfig
from .base import TaskWrapper


@dataclass(frozen=True)
class TrackingNoise:
    fps: float = 30.0
    position_std: tuple[float, float] = (0.002, 0.008)  # m per frame and axis, log-uniform per episode
    bias_std: float = 0.003  # m per axis, fixed for an episode
    outlier_fraction: float = 0.03  # of frames, displaced by...
    outlier_std: float = 0.02  # ...this much more (m per axis)
    dropout: tuple[float, float] = (0.0, 0.15)  # fraction of frames with no detection, uniform per episode
    occlusion_range: float = 0.06  # m from the object's surface to the gripper within which the arm hides it
    occlusion_shift: float = 0.015  # m: at most this far away from the gripper, at the closest
    occlusion_dropout: float = 0.3  # extra fraction of frames missed, at the closest
    axis_std: float = 0.15  # rad of the footprint's axis
    # Against fitting one tracker's quirks: a fraction of episodes observe the exact (delayed) state instead, and
    # each tracked episode scales every error above by a factor drawn uniformly from `scale` (0: clean detections).
    # The policy isn't told which it gets.
    exact_fraction: float = 0.0
    scale: tuple[float, float] = (1.0, 1.0)


class TrackedObject(TaskWrapper):
    task: So101CatchRoll

    def __init__(
        self,
        task: So101CatchRoll,
        noise: TrackingNoise | dict | None = None,
        tracker: TrackerConfig | dict | None = None,
    ):
        super().__init__(task)
        if isinstance(noise, dict):  # from a saved recipe, whose ranges came back as lists
            noise = TrackingNoise(**{key: tuple(v) if isinstance(v, list) else v for key, v in noise.items()})
        self.noise = noise or TrackingNoise()
        self.tracker_config = TrackerConfig(**tracker) if isinstance(tracker, dict) else tracker or TrackerConfig()
        self.control_dt = task.scene.physics_dt * task.scene.decimation

    def bind(self, num_envs: int, device: torch.device) -> None:
        self.task.bind(num_envs, device)
        self.tracker = BatchRollTracker(num_envs, self.tracker_config, device)
        self.time = torch.zeros(num_envs, device=device)  # since the episode began (s)
        self.next_frame = torch.zeros(num_envs, device=device)
        self.position_std = torch.zeros(num_envs, 2, device=device)
        self.bias = torch.zeros(num_envs, 2, device=device)
        self.dropout = torch.zeros(num_envs, device=device)
        self.scale = torch.ones(num_envs, device=device)  # of this episode's errors
        self.exact = torch.zeros(num_envs, dtype=torch.bool, device=device)  # observes the exact state

    def reset(self, sim: Sim, env_ids: Int[Tensor, " num_ids"], rng: torch.Generator) -> None:
        self.task.reset(sim, env_ids, rng)
        noise = self.noise
        n = len(env_ids)
        device = self.time.device
        low, high = math.log(noise.position_std[0]), math.log(noise.position_std[1])
        self.position_std[env_ids] = (low + (high - low) * torch.rand(n, 2, device=device)).exp()
        self.bias[env_ids] = noise.bias_std * torch.randn(n, 2, device=device)
        self.dropout[env_ids] = noise.dropout[0] + (noise.dropout[1] - noise.dropout[0]) * torch.rand(n, device=device)
        self.scale[env_ids] = noise.scale[0] + (noise.scale[1] - noise.scale[0]) * torch.rand(n, device=device)
        self.exact[env_ids] = torch.rand(n, device=device) < noise.exact_fraction
        self.position_std[env_ids] *= self.scale[env_ids, None]
        self.bias[env_ids] *= self.scale[env_ids, None]
        self.dropout[env_ids] *= self.scale[env_ids]
        self.time[env_ids] = 0.0
        self.next_frame[env_ids] = torch.rand(n, device=device) / noise.fps
        self.tracker.reset(env_ids)
        # The camera has seen the object by the time the episode starts.
        seen = torch.zeros_like(self.tracker.tracking)
        seen[env_ids] = True
        self._measure(sim, seen, occludable=False)

    def advance(self, sim: Sim) -> None:
        self.task.advance(sim)
        self.time += self.control_dt
        frame = self.time >= self.next_frame
        self.next_frame = torch.where(frame, self.next_frame + 1 / self.noise.fps, self.next_frame)
        self._measure(sim, frame & (torch.rand_like(self.time) >= self.dropout))

    def _measure(self, sim: Sim, frame: Bool[Tensor, " num_envs"], occludable: bool = True) -> None:
        """A camera measurement of the delayed object, for the envs in `frame`; unless `occludable` is False, the
        gripper may hide it."""
        task = self.task
        noise = self.noise
        envs = torch.arange(task.num_envs, device=self.time.device)
        state = task.object_history[task.object_delay, envs]
        position = state[:, :2] + self.bias + self.position_std * torch.randn_like(self.bias)
        outlier = torch.rand_like(self.time) < noise.outlier_fraction
        outlier_std = noise.outlier_std * self.scale[:, None]
        position = position + outlier[:, None] * outlier_std * torch.randn_like(self.bias)
        # The gripper hides part of the object: the visible part's centroid moves away from it, or nothing is seen.
        away = state[:, :2] - sim.frame_pos(GRIPPER_FRAME)[:, :2].to(state.device)
        distance = away.norm(dim=-1).clamp(min=1e-6)
        surface = distance - task.object_shape[:, 0]
        closeness = (1 - surface / noise.occlusion_range).clamp(0.0, 1.0) * self.scale
        shift = noise.occlusion_shift * closeness * torch.rand_like(self.time)
        position = position + shift[:, None] * away / distance[:, None]
        hidden = (torch.rand_like(self.time) < noise.occlusion_dropout * closeness) & occludable
        # The footprint's axis: the object's axis on the table, give or take.
        on_table = body_z_axis(state[:, 3:7])[:, :2]
        axis_angle = torch.atan2(on_table[:, 1], on_table[:, 0]) + noise.axis_std * self.scale * torch.randn_like(
            self.time
        )
        axis = torch.stack([axis_angle.cos(), axis_angle.sin()], -1)
        measured_at = self.time - task.object_delay.to(self.time.dtype) * self.control_dt
        self.tracker.update(frame & ~hidden, position, measured_at, axis)

    def observe(self, sim: Sim) -> dict[str, Float[Tensor, "num_envs obs_dim"]]:
        state = self.tracker.state(self.task.observed_shape[:, 0])
        if self.noise.exact_fraction > 0:
            task = self.task
            exact = task.object_history[task.object_delay, torch.arange(task.num_envs, device=state.device)]
            state = torch.where(self.exact[:, None], exact, state)
        return self.task.observation(sim, state)
