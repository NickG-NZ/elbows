"""SO-101 reactive tabletop: one task drawing several scenarios, so one policy learns when an object's motion needs a
response and what to do about it, with no task label or goal in its observation.

Each episode draws a scenario for the scene's one cylinder:
- `roll`: catch-roll's rolling cylinder (`so101_catch_roll`); it must end at rest on the table.
- `pole`: a pole standing on its end, tilted past its tipping angle (`atan(radius / half-length)`) and falling. Its
  top must stay above half its length (caught, held or propped) and it must end at rest.
- `wobble`: the same pole tilted below its tipping angle, with less energy than tipping needs: it rocks and settles
  upright on its own. Nothing needs doing.
- `still`: a cylinder lying at rest, or a pole standing upright at rest. Nothing needs doing.

`wobble` and `still` are contrast cases: the right response is to leave the object alone, and touching it is a false
intervention. A pole's start (tilt, tip rate) differs between `pole` and `wobble` only near the tipping point, so the
policy has to predict the outcome rather than react to motion.

Objects that start standing (poles) must stay up: a pole whose top drops below a quarter of its length has fallen,
which ends the episode like falling off the table. The rest reward and success follow catch-roll's (with
`still_arm_speed`, stillness of the object and the arm is the objective), plus a small `touch_penalty` per step the
robot touches the object, so that leaving a safe object alone pays more than handling it. Holding a pole costs it
too, but much less than letting it fall.

The observation is catch-roll's (privileged object state, delays and noise as randomised) plus an empty goal slot of
`goal_size` zeros, kept so that goal conditioning can be added later without changing the layout.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable
from dataclasses import dataclass, field

import torch
from jaxtyping import Bool, Float, Int
from torch import Tensor

from ..core.sim import Sim
from ..core.spec import TensorSpec
from .pose import GRIPPER_FRAME
from .so101_catch_roll import (
    OBJECT,
    TABLE_X,
    TABLE_Y,
    So101CatchRoll,
    _config,
    body_z_axis,
    horizontal_axis_quaternion,
    uniform_sampler,
)

SCENARIOS = ("roll", "pole", "wobble", "still")
ROLL, POLE, WOBBLE, STILL = range(len(SCENARIOS))
HARMLESS = (WOBBLE, STILL)
GRAVITY = 9.81
# Object contact force (N) above which the robot counts as touching the object.
TOUCH_FORCE = 0.01
# A pole whose top is below this fraction of its length has fallen.
FALLEN_TOP = 0.25
# Its top must stay above this fraction of its length for success.
UPRIGHT_TOP = 0.5
# The gripper's horizontal position in the ready pose (m), and the directions near poles may start in from it.
READY_GRIPPER_XY = (0.226, 0.0)
NEAR_GRIPPER_SPREAD_DEG = 135.0
# Solver rows per world: standing poles pressed by the arm overflowed catch-roll's 128 on Warp.
MAX_CONSTRAINT_ROWS = 192
# Along a standing pole, from its foot, the fraction of its length that approach shaping guides the gripper to.
POLE_GRIP = 0.7


@dataclass(frozen=True, kw_only=True)
class ScenarioConfig:
    """Which scenarios episodes draw, their poles, and the shared terms the scenarios add to catch-roll's reward."""

    weights: dict[str, float] = field(default_factory=lambda: {"roll": 1.0})
    pole_radius: tuple[float, float] = (0.01, 0.02)  # m
    pole_length: tuple[float, float] = (0.25, 0.6)  # m, full length
    pole_mass: tuple[float, float] = (0.05, 0.3)  # kg
    pole_distance: tuple[float, float] = (0.15, 0.28)  # m from the arm's base
    # Bearing from straight ahead, either side. Poles start off to the side, clear of the arm in its ready pose
    # (gripper ~23 cm ahead, 12 cm up), which a standing pole straight ahead would pass through.
    pole_bearing_deg: tuple[float, float] = (22.0, 55.0)
    # When set, poles start this far (m) from where the gripper hangs in the ready pose instead, in any direction
    # within `NEAR_GRIPPER_SPREAD_DEG` of straight ahead (not back toward the forearm): a pole that tips next to an arm
    # already working near it. From `pole_distance`, most poles fall before the arm can arrive.
    pole_near_gripper: tuple[float, float] | None = None
    # Sliding friction of a pole's foot on the table, high enough to pivot rather than slide (replaces the object's
    # randomised friction for poles).
    pole_friction: tuple[float, float] = (0.6, 1.0)
    fall_tilt_beyond_deg: tuple[float, float] = (0.2, 3.0)  # pole: tilt past the tipping angle
    fall_rate: tuple[float, float] = (0.0, 0.2)  # pole: rad/s, toward the fall
    wobble_tilt: tuple[float, float] = (0.2, 0.8)  # wobble: fraction of the tipping angle
    # wobble: fraction of the energy needed to tip, either way. Rarely (~1%), a wobble still falls after rocking back.
    wobble_energy: tuple[float, float] = (0.0, 0.6)
    still_standing_fraction: float = 0.5  # still: a standing pole, else a lying cylinder
    touch_penalty: float = 0.02  # per step the robot touches the object
    goal_size: int = 8  # zeros appended to the observation


class So101Reactive(So101CatchRoll):
    instruction = "keep objects on the table and standing objects up; leave safe ones alone"

    def __init__(self, *args, scenarios: ScenarioConfig | dict | None = None, **overrides):
        self.scenarios = _config(ScenarioConfig, scenarios, overrides)
        unknown = set(self.scenarios.weights) - set(SCENARIOS)
        if unknown:
            raise ValueError(f"unknown scenarios {sorted(unknown)}; known: {SCENARIOS}")
        super().__init__(*args, **overrides)
        self.scene = dataclasses.replace(self.scene, max_constraint_rows=MAX_CONSTRAINT_ROWS)

    def bind(self, num_envs: int, device: torch.device) -> None:
        super().bind(num_envs, device)
        self.scenario = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.standing = torch.zeros(num_envs, dtype=torch.bool, device=device)  # must stay up
        self.touched = torch.zeros(num_envs, dtype=torch.bool, device=device)  # this episode, so far

    def observation_spec(self) -> dict[str, TensorSpec]:
        (size,) = super().observation_spec()["policy"].shape
        return {"policy": TensorSpec((size + self.scenarios.goal_size,))}

    # --- reset ---------------------------------------------------------------------------------------------------
    def reset(self, sim: Sim, env_ids: Int[Tensor, " num_ids"], rng: torch.Generator) -> None:
        config = self.scenarios
        n = len(env_ids)
        sim.reset(env_ids)
        weights = torch.tensor([config.weights.get(name, 0.0) for name in SCENARIOS], dtype=torch.float64)
        scenario = torch.multinomial(weights, n, replacement=True, generator=rng)
        size, mass, hollowness = torch.zeros(n, 3), torch.zeros(n), torch.zeros(n)
        state = torch.zeros(n, 13)
        standing = torch.zeros(n, dtype=torch.bool)
        for kind in range(len(SCENARIOS)):
            group = (scenario == kind).nonzero().squeeze(-1)
            if len(group) == 0:
                continue
            k = len(group)
            uniform = uniform_sampler(rng, k)
            if kind == ROLL:
                size[group], mass[group], hollowness[group] = self._draw_object(uniform, k)
                state[group] = self._roll_start(uniform, rng, size[group])
            elif kind in (POLE, WOBBLE):
                size[group], mass[group] = self._draw_pole(uniform, k)
                state[group] = self._pole_start(uniform, size[group], falling=kind == POLE)
                standing[group] = True
            else:
                upright = uniform((0.0, 1.0)) < config.still_standing_fraction
                pole_size, pole_mass = self._draw_pole(uniform, k)
                lying_size, lying_mass, lying_hollowness = self._draw_object(uniform, k)
                size[group] = torch.where(upright[:, None], pole_size, lying_size)
                mass[group] = torch.where(upright, pole_mass, lying_mass)
                hollowness[group] = torch.where(upright, 0.0, lying_hollowness)
                state[group] = self._still_start(uniform, rng, size[group], upright)
                standing[group] = upright
        self._set_object(sim, env_ids, size, mass, hollowness)
        sim.set_body_state(OBJECT, env_ids, state.to(sim.device))
        self._start_arm(sim, env_ids, rng)
        self._randomise(sim, env_ids, rng)
        if standing.any():
            uniform = uniform_sampler(rng, int(standing.sum()))
            sliding = uniform(config.pole_friction)
            friction = torch.stack([sliding, torch.full_like(sliding, 0.005), torch.full_like(sliding, 3e-4)], -1)
            sim.set_contact_properties(OBJECT, env_ids[standing.to(env_ids.device)], friction=friction.to(sim.device))
        self.scenario[env_ids] = scenario.to(self.device)
        self.standing[env_ids] = standing.to(self.device)
        self.touched[env_ids] = False
        self.object_history[:, env_ids] = sim.body_state(OBJECT)[env_ids].to(self.device)

    def _draw_pole(self, uniform, n: int) -> tuple[Float[Tensor, "n 3"], Float[Tensor, " n"]]:
        config = self.scenarios
        radius = uniform(config.pole_radius)
        half_length = uniform(config.pole_length) / 2
        mass = uniform(config.pole_mass)
        return torch.stack([radius, half_length, torch.zeros(n)], dim=-1), mass

    def _place_pole(self, uniform, n: int) -> Float[Tensor, "n 2"]:
        """Foot positions on the table, off to either side of the arm, or near the gripper."""
        config = self.scenarios
        if config.pole_near_gripper is not None:
            spread = math.radians(NEAR_GRIPPER_SPREAD_DEG)
            distance, direction = uniform(config.pole_near_gripper), uniform((-spread, spread))
            offset = torch.stack([distance * direction.cos(), distance * direction.sin()], dim=-1)
            return torch.tensor(READY_GRIPPER_XY) + offset
        low, high = (math.radians(b) for b in config.pole_bearing_deg)
        distance, bearing = uniform(config.pole_distance), uniform((low, high))
        bearing = torch.where(uniform((0.0, 1.0)) < 0.5, bearing, -bearing)
        return torch.stack([distance * bearing.cos(), distance * bearing.sin()], dim=-1)

    def _pole_start(self, uniform, size: Float[Tensor, "n 3"], falling: bool) -> Float[Tensor, "n 13"]:
        """A pole on the edge of its foot, tilted toward a random heading and turning about that edge."""
        config = self.scenarios
        n = len(size)
        radius, half_length = size[:, 0], size[:, 1]
        pivot = self._place_pole(uniform, n)
        heading = uniform((-math.pi, math.pi))
        tipping = torch.atan(radius / half_length)
        if falling:
            tilt = tipping + torch.deg2rad(uniform(config.fall_tilt_beyond_deg))
            rate = uniform(config.fall_rate)
        else:
            tilt = tipping * uniform(config.wobble_tilt)
            # Kinetic energy, either way, below the fraction `wobble_energy` of what tipping over the pivot needs.
            arm = torch.sqrt(half_length**2 + radius**2)  # pivot to centre
            barrier = GRAVITY * arm * (1 - torch.cos(tipping - tilt))  # per kg
            inertia = (3 * radius**2 + (2 * half_length) ** 2) / 12 + arm**2  # about the pivot, per kg
            rate = torch.sqrt(2 * uniform(config.wobble_energy) * barrier / inertia)
            rate = torch.where(uniform((0.0, 1.0)) < 0.5, rate, -rate)
        return standing_pole_state(pivot, heading, tilt, rate, radius, half_length)

    def _still_start(
        self, uniform, rng: torch.Generator, size: Float[Tensor, "n 3"], upright: Bool[Tensor, " n"]
    ) -> Float[Tensor, "n 13"]:
        """At rest: standing on its end where poles start, or lying on its side where rolls start (clear of the
        arm's base as rolls are), axis across a roll's heading."""
        n = len(size)
        radius, half_length = size[:, 0], size[:, 1]
        pole_position = self._place_pole(uniform, n)
        position, heading = self._clear_spawn(uniform, rng, size)
        zeros = torch.zeros(n)
        standing = standing_pole_state(pole_position, heading, zeros, zeros, radius, half_length)
        axis = torch.stack([-heading.sin(), heading.cos(), zeros], dim=-1)
        lying = torch.cat([position, radius[:, None], horizontal_axis_quaternion(axis), torch.zeros(n, 6)], dim=-1)
        return torch.where(upright[:, None], standing, lying)

    # --- observation ---------------------------------------------------------------------------------------------
    def observe(self, sim: Sim) -> dict[str, Float[Tensor, "num_envs obs_dim"]]:
        policy = super().observe(sim)["policy"]
        goal = torch.zeros(self.num_envs, self.scenarios.goal_size, device=policy.device)
        return {"policy": torch.cat([policy, goal], dim=-1)}

    def mirror_observation(
        self,
        observation: dict[str, Float[Tensor, "batch obs_dim"]],
        mirror_action: Callable[[Float[Tensor, "batch num_joints"]], Float[Tensor, "batch num_joints"]],
    ) -> dict[str, Float[Tensor, "batch obs_dim"]]:
        raise NotImplementedError("so101_reactive doesn't support mirroring")

    # --- outcome -------------------------------------------------------------------------------------------------
    def _top_height(self, state: Float[Tensor, "num_envs 13"]) -> Float[Tensor, " num_envs"]:
        """Height of the cylinder's highest point above the table."""
        radius, half_length = self.object_shape[:, 0], self.object_shape[:, 1]
        axis_z = body_z_axis(state[:, 3:7])[:, 2].abs()
        return state[:, 2] + half_length * axis_z + radius * (1 - axis_z**2).clamp(min=0).sqrt()

    def _outcome(self, sim: Sim) -> dict[str, Tensor]:
        state = sim.body_state(OBJECT)
        length = 2 * self.object_shape[:, 1]
        top = self._top_height(state)
        on_table = state[:, 2] > -0.02
        fallen = self.standing & (top < FALLEN_TOP * length)
        up = ~self.standing | (top > UPRIGHT_TOP * length)
        return {"state": state, "speed": state[:, 7:10].norm(dim=-1), "on_table": on_table, "fallen": fallen, "up": up}

    def _approach_potential(self, sim: Sim) -> Float[Tensor, " num_envs"]:
        """Catch-roll's approach potential, toward a point `POLE_GRIP` of the way up a standing pole instead of the
        centre, and weighted by that point's speed."""
        config = self.reward_config
        state = sim.body_state(OBJECT)
        centre, velocity, angular = state[:, :3], state[:, 7:10], state[:, 10:13]
        axis = body_z_axis(state[:, 3:7])
        offset = torch.where(self.standing[:, None], (2 * POLE_GRIP - 1) * self.object_shape[:, 1:2] * axis, 0.0)
        point = centre + offset
        point_velocity = velocity + torch.cross(angular, offset, dim=-1)
        lead = point + config.approach_lead * point_velocity
        lead = torch.stack([lead[:, 0].clamp(*TABLE_X), lead[:, 1].clamp(*TABLE_Y), point[:, 2]], dim=-1)
        distance = (lead - sim.frame_pos(GRIPPER_FRAME)).norm(dim=-1)
        rest_speed = config.smooth_rest_speed or config.rest_speed
        needs_stopping = 1 - torch.exp(-((point_velocity.norm(dim=-1) / rest_speed) ** 2))
        return -needs_stopping * (distance - config.approach_radius).clamp(min=0)

    def reward(self, sim: Sim, action: Float[Tensor, "num_envs num_joints"]) -> Float[Tensor, " num_envs"]:
        config = self.reward_config
        outcome = self._outcome(sim)
        speed, on_table = outcome["speed"], outcome["on_table"]
        safe = on_table & outcome["up"]
        if config.smooth_rest_speed is None:
            rest = (safe & (speed < config.rest_speed)).float()
        else:
            rest = safe.float() * torch.exp(-((speed / config.smooth_rest_speed) ** 2))
        other_force = sim.robot_contact_force(allowed_bodies=(OBJECT,))
        object_force = sim.robot_contact_force() - other_force
        touching = object_force > TOUCH_FORCE
        self.touched |= touching
        if config.still_arm_speed is not None:
            arm_speed = sim.joint_vel().norm(dim=-1)
            rest = rest * torch.exp(-((arm_speed / config.still_arm_speed) ** 2)) * (other_force == 0).float()
        approach = torch.zeros_like(speed)
        if config.approach_reward:
            potential = self._approach_potential(sim)
            approach = (potential - self.approach_potential).nan_to_num(0.0)
            self.approach_potential = potential
        gap = (outcome["state"][:, :3] - sim.frame_pos(GRIPPER_FRAME)).norm(dim=-1)
        failed = ~on_table | outcome["fallen"]
        reward = (
            rest
            - config.speed_penalty * speed.clamp(max=1.0) * on_table.float()
            + config.proximity_reward * torch.exp(-gap / 0.1)
            - config.fall_penalty * failed.float()
            - config.velocity_penalty * (sim.joint_vel() ** 2).sum(-1)
            - config.action_rate_penalty * ((action - self.previous_action) ** 2).sum(-1)
            + config.approach_reward * approach
            - config.contact_penalty * (other_force / 10.0).clamp(max=5.0)
            - config.settle_penalty * rest * (sim.joint_vel() ** 2).sum(-1)
            - self.scenarios.touch_penalty * touching.float()
        )
        self.previous_action = action.detach().clone()
        return reward

    def terminated(self, sim: Sim) -> Bool[Tensor, " num_envs"]:
        outcome = self._outcome(sim)
        return ~outcome["on_table"] | outcome["fallen"]

    def metrics(self, sim: Sim) -> dict[str, Float[Tensor, " num_envs"]]:
        config = self.reward_config
        outcome = self._outcome(sim)
        object_rest = outcome["on_table"] & outcome["up"] & (outcome["speed"] < config.rest_speed)
        success = object_rest
        if config.still_arm_speed is not None:
            arm_still = sim.joint_vel().norm(dim=-1) < config.still_arm_speed
            free = sim.robot_contact_force(allowed_bodies=(OBJECT,)) == 0
            success = object_rest & arm_still & free
        harmless = (self.scenario == WOBBLE) | (self.scenario == STILL)
        return {
            "success": success.float(),
            "object_rest": object_rest.float(),
            "fell": (~outcome["on_table"] | outcome["fallen"]).float(),
            "touched": self.touched.float(),
            "false_intervention": (harmless & self.touched).float(),
            "scenario": self.scenario.float(),
            "final_speed": outcome["speed"],
            "final_arm_speed": sim.joint_vel().norm(dim=-1),
        }


def standing_pole_state(
    pivot: Float[Tensor, "n 2"],
    heading: Float[Tensor, " n"],
    tilt: Float[Tensor, " n"],
    rate: Float[Tensor, " n"],
    radius: Float[Tensor, " n"],
    half_length: Float[Tensor, " n"],
) -> Float[Tensor, "n 13"]:
    """Free-body states of cylinders standing on the rim of their foot at `pivot` on the table, axis tilted by `tilt`
    toward `heading` and turning about the pivot at `rate` (rad/s, positive tilts further)."""
    direction = torch.stack([heading.cos(), heading.sin(), torch.zeros_like(heading)], dim=-1)
    up = torch.tensor([0.0, 0.0, 1.0]).expand_as(direction)
    axis = tilt.sin()[:, None] * direction + tilt.cos()[:, None] * up
    # Across the foot, from its centre down to its lowest rim point (toward the tilt).
    down_rim = tilt.cos()[:, None] * direction - tilt.sin()[:, None] * up
    foot_point = torch.cat([pivot, torch.zeros_like(pivot[:, :1])], dim=-1)
    centre = foot_point + half_length[:, None] * axis - radius[:, None] * down_rim
    turn = torch.stack([-heading.sin(), heading.cos(), torch.zeros_like(heading)], dim=-1)  # z x direction
    half = tilt / 2
    quaternion = torch.cat([half.cos()[:, None], half.sin()[:, None] * turn], dim=-1)
    angular = rate[:, None] * turn
    velocity = torch.cross(angular, centre - foot_point, dim=-1)
    return torch.cat([centre, quaternion, velocity, angular], dim=-1)
