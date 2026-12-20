"""Execute a reach while a cylinder may start rolling across the table.

The same actor commands all six joints throughout. The last observation value specifies the
object goal (0: keep on table, 1: let it roll into the opposite tray). Only the evaluator knows
the scenario and launch tick. With the same seed and batch size, changing scenario preserves
the reach, cylinder and launch parameters. 'save' and 'pass' differ only in the goal.

The reference is a smooth joint-space reach, followed by a hold. The policy sees the next
setpoint, a preview 200 ms ahead and the endpoint, all in action units. Time keeps advancing
during a diversion. The endpoint remains available for recovery even after the reach ends.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Literal

import torch
from torch import Tensor

from ..core.sim import Sim
from ..core.spec import TensorSpec
from .so101_catch_roll import (
    OBJECT,
    READY_POSE,
    TABLE_X,
    TABLE_Y,
    RandomisationConfig,
    So101CatchRoll,
    horizontal_axis_quaternion,
    uniform_sampler,
)

SCENARIOS = ("still", "settle", "save", "pass")
STILL, SETTLE, SAVE, PASS = range(len(SCENARIOS))
HOLD_STEPS = 15  # 300 ms of simultaneous success through the deadline
REACH_TOLERANCE = 0.12  # rad, every joint
TOUCH_FORCE = 0.01  # N


class So101ReactiveExecution(So101CatchRoll):
    instruction = "finish the reach and keep the cylinder on the table or let it roll into the tray"

    def __init__(
        self,
        *,
        scenario: str = "mixed",
        randomisation: RandomisationConfig | dict | None = None,
        tracking_weight: float = 0.3,
        tracking_reward: Literal["pose", "joint"] = "pose",
    ):
        if scenario != "mixed" and scenario not in SCENARIOS:
            raise ValueError(f"Expected mixed or one of {SCENARIOS}, got {scenario!r}")
        if tracking_reward not in ("pose", "joint"):
            raise ValueError(f"Expected pose or joint tracking reward, got {tracking_reward!r}")
        super().__init__(
            max_episode_steps=250,
            randomisation=randomisation,
            start_noise=0.025,
            radius_range=(0.026, 0.035),
            half_length_range=(0.04, 0.065),
        )
        # Calibrated in nominal playback: slow rolls settle before the deadline and fast rolls
        # cross the table. The collection trays have a more resistive lining.
        if self.randomisation.object_rolling_friction is None:
            self.randomisation = replace(self.randomisation, object_rolling_friction=(0.0007, 0.0007))
        self.scene = replace(
            self.scene,
            name="so101_reactive_execution",
            assets={"mjcf": self.scene.assets["mjcf"].with_name("arm_tabletop_execution.xml")},
        )
        self.scenario = scenario
        self.tracking_weight = tracking_weight
        self.tracking_reward = tracking_reward

    def bind(self, num_envs: int, device: torch.device) -> None:
        super().bind(num_envs, device)
        self.start = torch.zeros_like(self.previous_action)
        self.end = torch.zeros_like(self.start)
        self.curve = torch.zeros_like(self.start)
        self.tick = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.pause = torch.zeros_like(self.tick)
        self.duration = torch.zeros_like(self.tick)
        self.launch = torch.zeros_like(self.tick)
        self.case = torch.zeros_like(self.tick)
        self.hold = torch.zeros_like(self.tick)
        self.roll_velocity = torch.zeros(num_envs, device=device)
        self.tracking_error = torch.zeros_like(self.roll_velocity)
        self.touched = torch.zeros(num_envs, dtype=torch.bool, device=device)
        self.invalid_contact = torch.zeros_like(self.touched)
        self.left_table = torch.zeros_like(self.touched)
        self.at_goal = torch.zeros_like(self.touched)
        self.at_end = torch.zeros_like(self.touched)

    def reset(self, sim: Sim, env_ids: Tensor, rng: torch.Generator) -> None:
        n = len(env_ids)
        uniform = uniform_sampler(rng, n)
        sim.reset(env_ids)
        size, mass, _ = self._draw_object(uniform, n)
        self._set_object(sim, env_ids, size, mass, hollowness=None)
        direction = torch.where(uniform((-1, 1)) < 0, -1.0, 1.0)
        position = torch.stack([uniform((0.20, 0.26)), -direction * uniform((0.16, 0.20)), size[:, 0]], dim=-1)
        axis = torch.tensor([1.0, 0.0, 0.0]).expand(n, 3)
        state = torch.cat([position, horizontal_axis_quaternion(axis), torch.zeros(n, 6)], dim=-1)
        sim.set_body_state(OBJECT, env_ids, state.to(self.device))
        self.object_history[:, env_ids] = state.to(self.device)
        self._start_arm(sim, env_ids, rng)

        # An overhead sweep with independent direction, wrist motion and mid-reach bow.
        self.start[env_ids] = sim.joint_pos()[env_ids]
        delta = torch.stack(
            [
                uniform((0.50, 0.90)) * torch.where(uniform((-1, 1)) < 0, -1.0, 1.0),
                uniform((-0.18, 0.0)),
                uniform((-0.17, 0.0)),
                uniform((-0.28, 0.05)),
                uniform((-0.55, 0.55)),
                uniform((-0.2, 0.4)),
            ],
            dim=-1,
        )
        self.end[env_ids] = (torch.tensor(READY_POSE) + delta).to(self.device)
        self.curve[env_ids, 1] = uniform((-0.16, 0.0)).to(self.device)
        pause = torch.randint(0, 16, (n,), generator=rng)
        duration = torch.randint(70, 101, (n,), generator=rng)
        self.pause[env_ids] = pause.to(self.device)
        self.duration[env_ids] = duration.to(self.device)
        self.launch[env_ids] = (pause + (duration * uniform((0.2, 0.65))).long()).to(self.device)

        # Always consume the same random draws, including in single-scenario evaluations.
        case = torch.randint(len(SCENARIOS), (n,), generator=rng)
        if self.scenario != "mixed":
            case.fill_(SCENARIOS.index(self.scenario))
        self.case[env_ids] = case.to(self.device)
        speed = torch.where(case == SETTLE, uniform((0.045, 0.08)), uniform((0.40, 0.46)))
        self.roll_velocity[env_ids] = (direction * speed * (case != STILL)).to(self.device)
        # Draw delays last so enabling them leaves the first batch of evaluation starts unchanged.
        self._randomise(sim, env_ids, rng)
        for buffer in (
            self.tick,
            self.hold,
            self.tracking_error,
            self.touched,
            self.invalid_contact,
            self.left_table,
            self.at_goal,
            self.at_end,
        ):
            buffer[env_ids] = 0

    def reference(self, ahead: int = 0) -> Tensor:
        """Joint angles in radians at the current tick plus a preview offset."""
        t = ((self.tick + ahead - self.pause) / self.duration).clamp(0, 1)[:, None]
        phase = t.square() * (3 - 2 * t)
        return self.start.lerp(self.end, phase) + self.curve * (4 * phase * (1 - phase))

    @property
    def catch_roll_dim(self) -> int:
        """The prefix compatible with the standalone catch-roll actor."""
        return super().observation_spec()["policy"].shape[0]

    def observation_spec(self) -> dict[str, TensorSpec]:
        return {"policy": TensorSpec((self.catch_roll_dim + 3 * self.num_joints + 1,))}

    def observe(self, sim: Sim) -> dict[str, Tensor]:
        base = super().observe(sim)["policy"]
        plan = [sim.action_of(q) for q in (self.reference(1), self.reference(10), self.end)]
        return {"policy": torch.cat([base, *plan, (self.case == PASS).float()[:, None]], dim=-1)}

    def mirror_observation(self, observation, mirror_action):
        base = super().mirror_observation(observation, mirror_action)["policy"]
        x = observation["policy"]
        plan = x[:, base.shape[1] : -1].reshape(-1, 3, self.num_joints)
        return {"policy": torch.cat([base, mirror_action(plan).flatten(1), x[:, -1:]], dim=-1)}

    def advance(self, sim: Sim) -> None:
        self.tick += 1
        # Impart a rolling impulse at the current pose. Never teleport a displaced object back.
        ids = ((self.tick == self.launch) & (self.case != STILL)).nonzero().flatten()
        if len(ids):
            state = sim.body_state(OBJECT)[ids]
            state[:, 8] += self.roll_velocity[ids]
            state[:, 10] -= self.roll_velocity[ids] / self.object_shape[ids, 0]
            sim.set_body_state(OBJECT, ids, state)
        super().advance(sim)

    def _correct_location(self, position: Tensor) -> Tensor:
        x, y, z = position.unbind(-1)
        self.left_table |= ~self._on_table(position)
        on_table = (
            ~self.left_table & (x >= TABLE_X[0]) & (x <= TABLE_X[1]) & (y.abs() <= TABLE_Y[1]) & (z > 0) & (z < 0.08)
        )
        along = y * self.roll_velocity.sign()
        in_tray = (x > 0.06) & (x < 0.40) & (along > TABLE_Y[1]) & (along < 0.56) & (z < 0) & (z > -0.10)
        return torch.where(self.case == PASS, in_tray, on_table)

    def _tracking_score(self, difference: Tensor) -> Tensor:
        """Unit reward at the reference. One far-off wrist can suppress the whole pose score.

        The joint variant gives each joint independent credit and falls off more slowly
        with angular error, so approaching the reference from a distant pose still pays.
        """
        if self.tracking_reward == "joint":
            return torch.exp(-difference.abs() / 0.5).mean(-1)
        return torch.exp(-difference.square().mean(-1) / 0.015)

    def reward(self, sim: Sim, action: Tensor) -> Tensor:
        other = sim.robot_contact_force(allowed_bodies=(OBJECT,))
        touching = sim.robot_contact_force() - other > TOUCH_FORCE
        self.touched |= touching
        self.invalid_contact |= touching & ((self.case != SAVE) | (self.tick <= self.launch))

        position, speed = self._object(sim)
        location = self._correct_location(position)
        self.at_goal = location & (speed < self.reward_config.rest_speed) & ~touching & ~self.invalid_contact
        q = sim.joint_pos()
        self.at_end = ((q - self.end).abs().amax(-1) < REACH_TOLERANCE) & (sim.joint_vel().norm(dim=-1) < 0.3)
        self.hold = torch.where(self.at_goal & self.at_end & (other == 0), self.hold + 1, 0)

        difference = q - self.reference()
        self.tracking_error += difference.square().mean(-1)
        # Keep guidance soft so a long detour can pay off. Only a threatened roll needs approach shaping.
        stopping = (self.case == SAVE) & (self.tick > self.launch) & ~self.left_table
        potential = self._approach_potential(sim)
        approach = torch.where(stopping, potential - self.approach_potential, 0.0)
        self.approach_potential = potential
        rest = location.float() * torch.exp(-((speed / 0.05) ** 2))
        reward = (
            self.tracking_weight * self._tracking_score(difference)
            + rest * (~self.invalid_contact).float()
            + 10.0 * approach
            + 0.5 * (self.hold > 0).float()
            + 10.0 * ((self.tick == self.max_episode_steps) & (self.hold >= HOLD_STEPS)).float()
            - 0.2 * (other / 10).clamp(max=5)
            - 0.01 * (action - self.previous_action).square().sum(-1)
            - 0.001 * sim.joint_vel().square().sum(-1)
        )
        self.previous_action = action.detach().clone()
        return reward

    def terminated(self, sim: Sim) -> Tensor:
        # A tray delivery leaves the table intentionally. Score every case at the same deadline.
        return self.tick >= self.max_episode_steps

    def metrics(self, sim: Sim) -> dict[str, Tensor]:
        return {
            "success": (self.hold >= HOLD_STEPS).float(),
            "object_goal": self.at_goal.float(),
            "reach": self.at_end.float(),
            "touched": self.touched.float(),
            "invalid_contact": self.invalid_contact.float(),
            "tracking_rmse": (self.tracking_error / self.tick.clamp_min(1)).sqrt(),
        }
