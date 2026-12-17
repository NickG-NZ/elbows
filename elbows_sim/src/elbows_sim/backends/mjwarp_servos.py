"""Device-side equivalent of SetpointProfile and MujocoSim's command delay."""

import torch
import warp as wp
from torch import Tensor

from .mujoco_cpu import MujocoSim


@wp.kernel
def _apply(
    substep: int,
    decimation: int,
    dt: float,
    actuators: wp.array[int],
    history: wp.array3d[float],
    delay: wp.array[int],
    speed: wp.array[float],
    acceleration: wp.array[float],
    responding: wp.array[bool],
    frequency: wp.array2d[float],
    damping: wp.array2d[float],
    position: wp.array2d[float],
    velocity: wp.array2d[float],
    response: wp.array2d[float],
    response_velocity: wp.array2d[float],
    ctrl: wp.array2d[float],
):
    env, j = wp.tid()
    age = wp.max(0, delay[env] - substep + decimation - 1) // decimation
    goal = history[age, env, j]
    target = goal
    if wp.isfinite(speed[j]) or wp.isfinite(acceleration[j]):
        error = goal - position[env, j]
        limit = wp.min(speed[j], wp.abs(error) / dt)
        if wp.isfinite(acceleration[j]):
            limit = wp.min(limit, wp.sqrt(2.0 * acceleration[j] * wp.abs(error)))
        desired = wp.sign(error) * limit
        dv = acceleration[j] * dt
        v = velocity[env, j] + wp.clamp(desired - velocity[env, j], -dv, dv)
        target = position[env, j] + v * dt
        if (goal - target) * error < 0.0:
            target = goal
            v = 0.0
        position[env, j] = target
        velocity[env, j] = v
    w = frequency[env, j]
    if responding[j]:
        v = response_velocity[env, j]
        v += dt * (w * w * (target - response[env, j]) - 2.0 * damping[env, j] * w * v)
        target = response[env, j] + v * dt
        response[env, j] = target
        response_velocity[env, j] = v
    ctrl[env, actuators[j]] = target


class Servos:
    def __init__(self, cpu: MujocoSim, n: int, device: torch.device):
        self.scene = cpu.scene
        profile = cpu._profile
        shape = (n, len(cpu._act_ids))
        self.history = torch.zeros(cpu.MAX_DELAY_CONTROL_STEPS + 1, *shape, device=device)
        self.delay = torch.zeros(n, device=device, dtype=torch.int32)
        self.position, self.velocity, self.response, self.response_velocity = (
            torch.zeros(shape, device=device) for _ in range(4)
        )
        self.base_frequency = torch.tensor(profile.base_response_frequency, device=device, dtype=torch.float32)
        self.base_damping = torch.tensor(profile.base_response_damping, device=device, dtype=torch.float32)
        self.frequency = self.base_frequency.repeat(n, 1)
        self.damping = self.base_damping.repeat(n, 1)
        # Keep the same allocations across resets so captured kernel arguments stay valid.
        self.inputs = [
            wp.array(cpu._act_ids, dtype=wp.int32),
            wp.from_torch(self.history),
            wp.from_torch(self.delay),
            wp.array(profile.max_speed, dtype=wp.float32),
            wp.array(profile.max_acceleration, dtype=wp.float32),
            wp.array(profile.responding, dtype=wp.bool),
            wp.from_torch(self.frequency),
            wp.from_torch(self.damping),
            wp.from_torch(self.position),
            wp.from_torch(self.velocity),
            wp.from_torch(self.response),
            wp.from_torch(self.response_velocity),
        ]

    def reset(self, ids: Tensor, pos: Tensor) -> None:
        self.position[ids] = self.response[ids] = pos
        self.velocity[ids] = self.response_velocity[ids] = 0
        self.history[:, ids] = pos

    def set_delay(self, ids: Tensor, delay: Tensor) -> None:
        steps = torch.round(delay.to(self.delay.device) / self.scene.physics_dt)
        longest = (len(self.history) - 1) * self.scene.decimation
        if not ((steps >= 0) & (steps <= longest)).all():
            raise ValueError(f"action delays must be within [0, {longest * self.scene.physics_dt:.3f}] s")
        self.delay[ids] = steps.int()

    def set_response(self, ids: Tensor, frequency: Tensor, damping: Tensor) -> None:
        self.frequency[ids] = self.base_frequency * frequency.to(self.base_frequency)
        self.damping[ids] = self.base_damping * damping.to(self.base_damping)

    def command(self, goal: Tensor) -> None:
        for i in range(len(self.history) - 1, 0, -1):
            self.history[i].copy_(self.history[i - 1])
        self.history[0].copy_(goal)

    def apply(self, substep: int, ctrl: wp.array) -> None:
        wp.launch(
            _apply,
            dim=self.position.shape,
            inputs=[substep, self.scene.decimation, self.scene.physics_dt, *self.inputs],
            outputs=[ctrl],
        )
