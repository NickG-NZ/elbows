"""SO-101 reactive tabletop: one task drawing several scenarios and object shapes, so one policy learns when an
object's motion needs a response and what to do about it, with no task label or goal in its observation.

The scene (`arm_tabletop_reactive.xml`) holds a cylinder, a box and a sphere. Each episode uses one of them; the
other two stay on the floor beside the table. Each episode draws a scenario:
- `roll`: a cylinder rolling on its side (catch-roll's rolls, `so101_catch_roll`) or a rolling sphere, heading for the
  table's edge; it must end at rest on the table.
- `tip`: a standing object (a cylinder or a box, from a thin pole to a can or a block) tilted past its tipping angle
  (`atan(half-width / half-height)`) about the edge of its base, and falling. Its top must stay above half its
  height (caught, held or propped) and it must end at rest.
- `wobble`: the same kinds of object tilted below their tipping angle, with less energy than tipping needs: they
  rock and settle upright on their own. Nothing needs doing.
- `still`: an object at rest: standing (as `tip` draws them), or a cylinder lying on its side, a flat block or a
  sphere. Nothing needs doing.

`wobble` and `still` are contrast cases: the right response is to leave the object alone, and touching it is a false
intervention. A standing object's start (tilt, tip rate) differs between `tip` and `wobble` only near the tipping
point, so the policy has to predict the outcome rather than react to motion.

Objects that start standing must stay up: one whose top drops below a quarter of its height, or whose axis tilts
past 85 deg, has fallen, which ends the episode like falling off the table; success needs its top above half its
height and its axis within 70 deg of vertical. Standing objects never lean within 45 deg of straight away from the
arm's base, where they would fall out of its reach. The rest reward and success follow catch-roll's (with `still_arm_speed`,
stillness of the object and the arm is the objective), plus a small `touch_penalty` per step the robot touches the
object, so that leaving a safe object alone pays more than handling it.

Observations are privileged: joint positions, velocities and the previous action; the gripper's position; the
object's position, velocity, angular velocity, z and x axes (delays as randomised), its shape (one-hot), half-extents
along its own axes (with size noise as randomised), mass (unless hidden) and offset from the gripper; then an empty
goal slot of `goal_size` zeros, kept so that goal conditioning can be added later without changing the layout. A
"critic" observation adds the exact object state, size, mass and scenario, for training only.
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
from ..scenes import ARM_TABLETOP_REACTIVE
from .pose import GRIPPER_FRAME
from .so101_catch_roll import (
    OBJECT,
    TABLE_X,
    TABLE_Y,
    So101CatchRoll,
    _config,
    body_z_axis,
    distance_to_table_edge,
    horizontal_axis_quaternion,
    uniform_sampler,
)

SCENARIOS = ("roll", "tip", "wobble", "still")
ROLL, TIP, WOBBLE, STILL = range(len(SCENARIOS))
HARMLESS = (WOBBLE, STILL)
SHAPES = ("cylinder", "box", "sphere")
CYLINDER, BOX, SPHERE = range(len(SHAPES))
# The scene's body for each shape.
BODIES = (OBJECT, "object_box", "object_sphere")
GRAVITY = 9.81
# Object contact force (N) above which the robot counts as touching the object.
TOUCH_FORCE = 0.01
# A standing object whose top is below this fraction of its height has fallen.
FALLEN_TOP = 0.25
# Its top must stay above this fraction of its height for success.
UPRIGHT_TOP = 0.5
# And its axis within 70 deg of vertical; past 85 deg it has fallen (lying on its side).
UPRIGHT_TILT_COS = math.cos(math.radians(70))
FALLEN_TILT_COS = math.cos(math.radians(85))
# Along a standing object, from its base, the fraction of its height that approach shaping guides the gripper to.
GRIP_HEIGHT = 0.7
# The gripper's horizontal position in the ready pose (m), and the directions near objects may start in from it.
READY_GRIPPER_XY = (0.226, 0.0)
NEAR_GRIPPER_SPREAD_DEG = 135.0
# Solver rows per world: standing objects pressed by the arm overflowed catch-roll's 128 on Warp, and the two unused
# bodies resting on the floor add up to ~30 more.
MAX_CONSTRAINT_ROWS = 256
# Entries the "critic" observation adds to the policy's: exact object position, velocity, angular velocity, z and x
# axes (15), half-extents (3), mass (1), scenario (4) and whether it must stay standing (1).
PRIVILEGED_SIZE = 24


@dataclass(frozen=True, kw_only=True)
class ScenarioConfig:
    """Which scenarios and shapes episodes draw, and the shared terms the scenarios add to catch-roll's reward."""

    weights: dict[str, float] = field(default_factory=lambda: {"roll": 0.4, "tip": 0.4, "wobble": 0.1, "still": 0.1})
    # Rolls: this fraction are spheres, the rest catch-roll's cylinders (`SpawnConfig`).
    roll_sphere_fraction: float = 0.3
    sphere_radius: tuple[float, float] = (0.015, 0.05)  # m
    sphere_mass: tuple[float, float] = (0.01, 0.5)  # kg, log-uniform
    # Standing objects (tip, wobble, still): this fraction are boxes, the rest cylinders.
    tip_box_fraction: float = 0.4
    tip_half_width: tuple[float, float] = (0.01, 0.04)  # m: a cylinder's radius, each of a box's two base half-sides
    tip_half_height: tuple[float, float] = (0.06, 0.30)  # m: 12-60 cm tall
    tip_min_aspect: float = 2.0  # half-height at least this many times the half-width it tips over
    tip_min_base_ratio: float = 0.6  # a box's other base half-side at least this fraction of the one it tips over
    tip_mass: tuple[float, float] = (0.03, 0.6)  # kg, log-uniform
    tip_hollowness: tuple[float, float] = (0.0, 1.0)  # cylinders: solid to thin-walled (a bottle, a glass)
    # Where standing objects start: their base's edge this far (m) from where the gripper hangs in the ready pose (the
    # centre a half-width further), in any direction
    # within `NEAR_GRIPPER_SPREAD_DEG` of straight ahead, as if the arm were working beside one that starts to tip.
    # None: 15-28 cm from the base, 22-55 deg to either side (`tip_distance`, `tip_bearing_deg`), where an
    # SO-101 policy got to a falling pole before it passed 60 deg in only 12% of episodes (rl-policies.md, v1).
    tip_near_gripper: tuple[float, float] | None = (0.08, 0.14)
    tip_distance: tuple[float, float] = (0.15, 0.28)
    tip_bearing_deg: tuple[float, float] = (22.0, 55.0)
    # Sliding friction of a standing object's base on the table, high enough to pivot rather than slide (replaces
    # the object's randomised friction).
    tip_friction: tuple[float, float] = (0.6, 1.0)
    # Standing objects never lean within this angle (deg) of straight away from the arm's base: falling that way, their
    # upper half leaves the arm's reach (a scripted expert caught 2% of such falls; rl-policies.md). 0: any direction.
    tip_away_cone_deg: float = 45.0
    fall_tilt_beyond_deg: tuple[float, float] = (0.2, 3.0)  # tip: tilt past the tipping angle
    fall_rate: tuple[float, float] = (0.0, 0.2)  # tip: rad/s, toward the fall
    # wobble: fraction of the tipping angle. Started near it, an object holds most of the energy needed to go over its
    # other edge after rocking back (up to f(2 - f) of it from the tilt alone), and some boxes did: 4-9% at up to 0.8.
    wobble_tilt: tuple[float, float] = (0.1, 0.4)
    # wobble: extra kinetic energy, as a fraction of what tipping needs, either way. With these ranges ~1-2% of
    # wobbling boxes still fall (held arm).
    wobble_energy: tuple[float, float] = (0.0, 0.15)
    still_standing_fraction: float = 0.4  # still: standing, else lying (a cylinder, a flat block or a sphere)
    block_half_extent: tuple[float, float] = (0.015, 0.05)  # still: a flat block's half-sides (m)
    touch_penalty: float = 0.02  # per step the robot touches the object
    goal_size: int = 8  # zeros appended to the observation


@dataclass
class Draw:
    """One group of episodes' objects (CPU): shape, geom size parameters (MuJoCo's convention), half-extents along
    the body's axes, mass, hollowness, initial free-body state, and whether it must stay standing."""

    shape: Int[Tensor, " n"]
    size: Float[Tensor, "n 3"]
    half_extents: Float[Tensor, "n 3"]
    mass: Float[Tensor, " n"]
    hollowness: Float[Tensor, " n"]
    state: Float[Tensor, "n 13"]
    standing: Bool[Tensor, " n"]

    @staticmethod
    def select(choice: Bool[Tensor, " n"], a: Draw, b: Draw) -> Draw:
        """`a` where `choice`, else `b`."""
        return Draw(
            *(
                torch.where(choice.view(-1, *([1] * (x.dim() - 1))), x, y)
                for x, y in zip(a.fields(), b.fields(), strict=True)
            )
        )

    def fields(self) -> list[Tensor]:
        return [getattr(self, f.name) for f in dataclasses.fields(self)]


class So101Reactive(So101CatchRoll):
    instruction = "keep objects on the table and standing objects up; leave safe ones alone"
    object_bodies = BODIES

    def __init__(self, *args, scenarios: ScenarioConfig | dict | None = None, **overrides):
        self.scenarios = _config(ScenarioConfig, scenarios, overrides)
        unknown = set(self.scenarios.weights) - set(SCENARIOS)
        if unknown:
            raise ValueError(f"unknown scenarios {sorted(unknown)}; known: {SCENARIOS}")
        super().__init__(*args, **overrides)
        self.scene = dataclasses.replace(
            self.scene,
            name=self.scene.name.replace("so101_roll", "so101_reactive"),
            assets={"mjcf": ARM_TABLETOP_REACTIVE},
            bodies=BODIES,
            max_constraint_rows=MAX_CONSTRAINT_ROWS,
        )

    def bind(self, num_envs: int, device: torch.device) -> None:
        super().bind(num_envs, device)
        self.scenario = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.shape = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.half_extents = torch.full((num_envs, 3), 0.03, device=device)
        self.observed_half_extents = torch.zeros(num_envs, 3, device=device)
        self.observed_mass = torch.zeros(num_envs, device=device)
        self.standing = torch.zeros(num_envs, dtype=torch.bool, device=device)  # must stay up
        self.touched = torch.zeros(num_envs, dtype=torch.bool, device=device)  # this episode, so far
        self.all_envs = torch.arange(num_envs, device=device)

    def observation_spec(self) -> dict[str, TensorSpec]:
        j = self.num_joints
        policy = 3 * j + 3 + 3 * 5 + len(SHAPES) + 3 + 1 + 3 + self.scenarios.goal_size
        return {"policy": TensorSpec((policy,)), "critic": TensorSpec((policy + PRIVILEGED_SIZE,))}

    # --- reset ---------------------------------------------------------------------------------------------------
    def reset(self, sim: Sim, env_ids: Int[Tensor, " num_ids"], rng: torch.Generator) -> None:
        config = self.scenarios
        n = len(env_ids)
        sim.reset(env_ids)  # unused bodies back to their places beside the table
        weights = torch.tensor([config.weights.get(name, 0.0) for name in SCENARIOS], dtype=torch.float64)
        scenario = torch.multinomial(weights, n, replacement=True, generator=rng)
        draw = Draw(
            torch.zeros(n, dtype=torch.long),
            torch.zeros(n, 3),
            torch.zeros(n, 3),
            torch.zeros(n),
            torch.zeros(n),
            torch.zeros(n, 13),
            torch.zeros(n, dtype=torch.bool),
        )
        for kind in range(len(SCENARIOS)):
            group = (scenario == kind).nonzero().squeeze(-1)
            if len(group) == 0:
                continue
            uniform = uniform_sampler(rng, len(group))
            if kind == ROLL:
                part = self._draw_roll(uniform, rng, len(group))
            elif kind == STILL:
                part = self._draw_still(uniform, rng, len(group))
            else:
                part = self._draw_standing(uniform, len(group), falling=kind == TIP)
            for whole, value in zip(draw.fields(), part.fields(), strict=True):
                whole[group] = value
        for kind, body in enumerate(BODIES):
            group = (draw.shape == kind).nonzero().squeeze(-1)
            if len(group) == 0:
                continue
            ids = env_ids[group.to(env_ids.device)]
            hollowness = draw.hollowness[group].to(sim.device)
            sim.set_body_size_and_mass(
                body, ids, draw.size[group].to(sim.device), draw.mass[group].to(sim.device), hollowness
            )
            sim.set_body_state(body, ids, draw.state[group].to(sim.device))
        self.object_shape[env_ids] = torch.stack([draw.size[:, 0], draw.size[:, 1], draw.mass], dim=-1).to(self.device)
        self._start_arm(sim, env_ids, rng)
        self._randomise(sim, env_ids, rng)
        standing = draw.standing & (scenario != ROLL)
        for kind, body in enumerate(BODIES):
            group = (standing & (draw.shape == kind)).nonzero().squeeze(-1)
            if len(group) == 0:
                continue
            sliding = uniform_sampler(rng, len(group))(config.tip_friction)
            friction = torch.stack([sliding, torch.full_like(sliding, 0.005), torch.full_like(sliding, 3e-4)], -1)
            sim.set_contact_properties(body, env_ids[group.to(env_ids.device)], friction=friction.to(sim.device))
        observed = draw.half_extents.clone()
        if self.randomisation.size_noise:
            noise = self.randomisation.size_noise
            observed *= uniform_sampler(rng, n)((1 - noise, 1 + noise), n, 3)
        self.observed_half_extents[env_ids] = observed.to(self.device)
        self.observed_mass[env_ids] = (draw.mass if self.randomisation.observe_mass else torch.zeros(n)).to(self.device)
        self.scenario[env_ids] = scenario.to(self.device)
        self.shape[env_ids] = draw.shape.to(self.device)
        self.half_extents[env_ids] = draw.half_extents.to(self.device)
        self.standing[env_ids] = draw.standing.to(self.device)
        self.touched[env_ids] = False
        self.object_history[:, env_ids] = self.object_state(sim)[env_ids]

    def _draw_roll(self, uniform, rng: torch.Generator, n: int) -> Draw:
        """Cylinders rolling on their side (catch-roll's draw) or spheres, both heading for the edge."""
        config = self.scenarios
        sphere = uniform((0.0, 1.0)) < config.roll_sphere_fraction
        size, mass, hollowness = self._draw_object(uniform, n)
        cylinder = Draw(
            torch.full((n,), CYLINDER),
            size,
            torch.stack([size[:, 0], size[:, 0], size[:, 1]], dim=-1),
            mass,
            hollowness,
            self._roll_start(uniform, rng, size),
            torch.zeros(n, dtype=torch.bool),
        )
        radius = uniform(config.sphere_radius)
        ball = Draw(
            torch.full((n,), SPHERE),
            torch.stack([radius, torch.zeros(n), torch.zeros(n)], dim=-1),
            radius[:, None].expand(n, 3).clone(),
            _log_uniform(uniform, config.sphere_mass),
            torch.zeros(n),
            self._sphere_roll_start(uniform, rng, radius),
            torch.zeros(n, dtype=torch.bool),
        )
        return Draw.select(sphere, ball, cylinder)

    def _sphere_roll_start(self, uniform, rng: torch.Generator, radius: Float[Tensor, " n"]) -> Float[Tensor, "n 13"]:
        """Spheres rolling without slipping, started and timed as catch-roll's rolls are."""
        spawn = self.spawn
        n = len(radius)
        position, heading = self._clear_spawn(uniform, rng, torch.stack([radius, torch.zeros(n), torch.zeros(n)], -1))
        direction = torch.stack([heading.cos(), heading.sin()], dim=-1)
        speed = (distance_to_table_edge(position, direction) / uniform(spawn.time_to_edge)).clamp(max=spawn.max_speed)
        velocity = torch.cat([direction * speed[:, None], torch.zeros(n, 1)], dim=-1)
        angular_velocity = torch.stack([-velocity[:, 1], velocity[:, 0], torch.zeros(n)], dim=-1) / radius[:, None]
        identity = torch.tensor([1.0, 0.0, 0.0, 0.0]).expand(n, 4)
        return torch.cat([position, radius[:, None], identity, velocity, angular_velocity], dim=-1)

    def _draw_standing(self, uniform, n: int, falling: bool | None) -> Draw:
        """Standing cylinders or boxes, tilted about the edge of their base: past their tipping angle (`falling`),
        below it with less energy than tipping needs (False), or upright and at rest (None)."""
        config = self.scenarios
        box = uniform((0.0, 1.0)) < config.tip_box_fraction
        half_width = uniform(config.tip_half_width)  # over which it tips: a radius, or the box's x half-side
        # A box's other base side is at least `tip_min_base_ratio` of the one it tips over: a slab much thinner the
        # other way is barely stable sideways (a few degrees) and topples off any wobble.
        other_half_width = torch.where(
            box, torch.maximum(uniform(config.tip_half_width), config.tip_min_base_ratio * half_width), half_width
        )
        half_height = torch.maximum(uniform(config.tip_half_height), config.tip_min_aspect * half_width)
        mass = _log_uniform(uniform, config.tip_mass)
        hollowness = torch.where(box, 0.0, uniform(config.tip_hollowness))
        size = torch.where(
            box[:, None],
            torch.stack([half_width, other_half_width, half_height], dim=-1),
            torch.stack([half_width, half_height, torch.zeros(n)], dim=-1),
        )
        half_extents = torch.stack([half_width, other_half_width, half_height], dim=-1)
        footprint = torch.sqrt(half_width**2 + other_half_width**2)
        pivot = self._place_standing(uniform, n, torch.maximum(half_width, other_half_width), footprint)
        # Lean in any direction but within `tip_away_cone_deg` of straight away from the arm's base.
        toward_base = torch.atan2(-pivot[:, 1], -pivot[:, 0])
        spread = math.pi - math.radians(config.tip_away_cone_deg)
        heading = toward_base + uniform((-spread, spread))
        tipping = torch.atan(half_width / half_height)
        if falling is None:
            tilt, rate = torch.zeros(n), torch.zeros(n)
        elif falling:
            tilt = tipping + torch.deg2rad(uniform(config.fall_tilt_beyond_deg))
            rate = uniform(config.fall_rate)
        else:
            tilt = tipping * uniform(config.wobble_tilt)
            # Kinetic energy, either way, below the fraction `wobble_energy` of what tipping over the pivot needs.
            arm = torch.sqrt(half_height**2 + half_width**2)  # pivot to centre
            barrier = GRAVITY * arm * (1 - torch.cos(tipping - tilt))  # per kg
            # About a horizontal axis through the centre, per kg: (3 r^2 + L^2) / 12 for a solid cylinder (a thin wall
            # doubles the r^2 term), (W^2 + L^2) / 12 for a box; plus the parallel-axis term to the pivot.
            across = torch.where(
                box,
                (4 * half_width**2 + 4 * half_height**2) / 12,
                (3 * (1 + hollowness) * half_width**2 + 4 * half_height**2) / 12,
            )
            rate = torch.sqrt(2 * uniform(config.wobble_energy) * barrier / (across + arm**2))
            rate = torch.where(uniform((0.0, 1.0)) < 0.5, rate, -rate)
        state = standing_state(pivot, heading, tilt, rate, half_width, half_height)
        return Draw(
            torch.where(box, BOX, CYLINDER),
            size,
            half_extents,
            mass,
            hollowness,
            state,
            torch.ones(n, dtype=torch.bool),
        )

    def _place_standing(
        self, uniform, n: int, half_width: Float[Tensor, " n"], footprint: Float[Tensor, " n"]
    ) -> Float[Tensor, "n 2"]:
        """Base positions on the table: near the gripper, or off to either side of the arm. Bases are kept whole on
        the table (their circumscribed circle `footprint` 1 cm inside its edges): one overhanging the edge topples."""
        config = self.scenarios
        if config.tip_near_gripper is not None:
            spread = math.radians(NEAR_GRIPPER_SPREAD_DEG)
            distance = uniform(config.tip_near_gripper) + half_width
            direction = uniform((-spread, spread))
            offset = torch.stack([distance * direction.cos(), distance * direction.sin()], dim=-1)
            position = torch.tensor(READY_GRIPPER_XY) + offset
        else:
            low, high = (math.radians(b) for b in config.tip_bearing_deg)
            distance, bearing = uniform(config.tip_distance), uniform((low, high))
            bearing = torch.where(uniform((0.0, 1.0)) < 0.5, bearing, -bearing)
            position = torch.stack([distance * bearing.cos(), distance * bearing.sin()], dim=-1)
        inset = footprint + 0.01
        x = torch.minimum(torch.maximum(position[:, 0], TABLE_X[0] + inset), TABLE_X[1] - inset)
        y = torch.minimum(torch.maximum(position[:, 1], TABLE_Y[0] + inset), TABLE_Y[1] - inset)
        return torch.stack([x, y], dim=-1)

    def _draw_still(self, uniform, rng: torch.Generator, n: int) -> Draw:
        """At rest: standing upright, or lying where rolls start (clear of the arm's base): a cylinder on its side, a
        flat block or a sphere, in equal shares."""
        config = self.scenarios
        upright = uniform((0.0, 1.0)) < config.still_standing_fraction
        lying_kind = (uniform((0.0, 1.0)) * 3).long().clamp(max=2)
        standing = self._draw_standing(uniform, n, falling=None)
        zeros = torch.zeros(n)

        size, mass, hollowness = self._draw_object(uniform, n)
        position, heading = self._clear_spawn(uniform, rng, size)
        axis = torch.stack([-heading.sin(), heading.cos(), zeros], dim=-1)
        lying_state = torch.cat([position, size[:, :1], horizontal_axis_quaternion(axis), torch.zeros(n, 6)], dim=-1)
        cylinder = Draw(
            torch.full((n,), CYLINDER),
            size,
            torch.stack([size[:, 0], size[:, 0], size[:, 1]], dim=-1),
            mass,
            hollowness,
            lying_state,
            torch.zeros(n, dtype=torch.bool),
        )
        block_size = uniform(config.block_half_extent, n, 3)
        yaw = uniform((-math.pi, math.pi)) / 2
        block_state = torch.cat(
            [position, block_size[:, 2:], yaw.cos()[:, None], zeros[:, None], zeros[:, None], yaw.sin()[:, None]],
            dim=-1,
        )
        block = Draw(
            torch.full((n,), BOX),
            block_size,
            block_size,
            _log_uniform(uniform, config.tip_mass),
            zeros,
            torch.cat([block_state, torch.zeros(n, 6)], dim=-1),
            torch.zeros(n, dtype=torch.bool),
        )
        radius = uniform(config.sphere_radius)
        identity = torch.tensor([1.0, 0.0, 0.0, 0.0]).expand(n, 4)
        ball = Draw(
            torch.full((n,), SPHERE),
            torch.stack([radius, zeros, zeros], dim=-1),
            radius[:, None].expand(n, 3).clone(),
            _log_uniform(uniform, config.sphere_mass),
            zeros,
            torch.cat([position, radius[:, None], identity, torch.zeros(n, 6)], dim=-1),
            torch.zeros(n, dtype=torch.bool),
        )
        lying = Draw.select(lying_kind == BOX, block, Draw.select(lying_kind == SPHERE, ball, cylinder))
        return Draw.select(upright, standing, lying)

    # --- state ---------------------------------------------------------------------------------------------------
    def object_state(self, sim: Sim) -> Float[Tensor, "num_envs 13"]:
        """Each env's object's free-body state (the body of its episode's shape)."""
        states = torch.stack([sim.body_state(body).to(self.device) for body in BODIES])
        return states[self.shape, self.all_envs]

    def advance(self, sim: Sim) -> None:
        if len(self.object_history) > 1:
            self.object_history = torch.cat([self.object_state(sim)[None], self.object_history[:-1]])

    # --- observation ---------------------------------------------------------------------------------------------
    def observe(self, sim: Sim) -> dict[str, Float[Tensor, "num_envs obs_dim"]]:
        positions = (sim.joint_pos() + self.observed_joint_offset - self.joint_middle) / self.joint_half_range
        gripper = sim.frame_pos(GRIPPER_FRAME)
        if len(self.object_history) > 1:
            state = self.object_history[self.object_delay, self.all_envs]
        else:
            state = self.object_state(sim)
        position, quaternion = state[:, :3], state[:, 3:7]
        parts = [
            positions,
            0.1 * sim.joint_vel(),
            self.previous_action,
            gripper,
            position,
            state[:, 7:10],
            0.1 * state[:, 10:],
            body_z_axis(quaternion),
            body_x_axis(quaternion),
            torch.nn.functional.one_hot(self.shape, len(SHAPES)).float(),
            10.0 * self.observed_half_extents,
            self.observed_mass[:, None],
            position - gripper,
            torch.zeros(self.num_envs, self.scenarios.goal_size, device=self.device),
        ]
        policy = torch.cat(parts, dim=-1)
        # For training only (an asymmetric critic): the exact current object state, size and mass, and the scenario.
        true_state = self.object_state(sim)
        privileged = [
            true_state[:, :3],
            true_state[:, 7:10],
            0.1 * true_state[:, 10:],
            body_z_axis(true_state[:, 3:7]),
            body_x_axis(true_state[:, 3:7]),
            10.0 * self.half_extents,
            self.object_shape[:, 2:],
            torch.nn.functional.one_hot(self.scenario, len(SCENARIOS)).float(),
            self.standing[:, None].float(),
        ]
        return {"policy": policy, "critic": torch.cat([policy, *privileged], dim=-1)}

    def mirror_observation(
        self,
        observation: dict[str, Float[Tensor, "batch obs_dim"]],
        mirror_action: Callable[[Float[Tensor, "batch num_joints"]], Float[Tensor, "batch num_joints"]],
    ) -> dict[str, Float[Tensor, "batch obs_dim"]]:
        raise NotImplementedError("so101_reactive doesn't support mirroring")

    # --- outcome -------------------------------------------------------------------------------------------------
    def top_height(self, state: Float[Tensor, "num_envs 13"]) -> Float[Tensor, " num_envs"]:
        """Height of the object's highest point above the table."""
        quaternion = state[:, 3:7]
        rotation_z = torch.stack(
            [body_x_axis(quaternion)[:, 2], body_y_axis(quaternion)[:, 2], body_z_axis(quaternion)[:, 2]], -1
        )
        half = self.half_extents
        box = (rotation_z.abs() * half).sum(-1)
        axis_z = rotation_z[:, 2].abs()
        cylinder = half[:, 2] * axis_z + half[:, 0] * (1 - axis_z**2).clamp(min=0).sqrt()
        extent = torch.where(self.shape == BOX, box, torch.where(self.shape == SPHERE, half[:, 0], cylinder))
        return state[:, 2] + extent

    def _outcome(self, sim: Sim) -> dict[str, Tensor]:
        state = self.object_state(sim)
        height = 2 * self.half_extents[:, 2]
        top = self.top_height(state)
        on_table = state[:, 2] > -0.02
        tilt_cos = body_z_axis(state[:, 3:7])[:, 2]
        # A squat box lying on its side keeps its top above half its height: tilt counts too.
        fallen = self.standing & ((top < FALLEN_TOP * height) | (tilt_cos < FALLEN_TILT_COS))
        up = ~self.standing | ((top > UPRIGHT_TOP * height) & (tilt_cos > UPRIGHT_TILT_COS))
        return {"state": state, "speed": state[:, 7:10].norm(dim=-1), "on_table": on_table, "fallen": fallen, "up": up}

    def _approach_potential(self, sim: Sim, state: Float[Tensor, "num_envs 13"]) -> Float[Tensor, " num_envs"]:
        """Catch-roll's approach potential, toward a point `GRIP_HEIGHT` of the way up a standing object instead of
        its centre, and weighted by that point's speed."""
        config = self.reward_config
        centre, velocity, angular = state[:, :3], state[:, 7:10], state[:, 10:13]
        axis = body_z_axis(state[:, 3:7])
        offset = torch.where(self.standing[:, None], (2 * GRIP_HEIGHT - 1) * self.half_extents[:, 2:] * axis, 0.0)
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
        other_force = sim.robot_contact_force(allowed_bodies=BODIES)
        touching = sim.robot_contact_force() - other_force > TOUCH_FORCE
        self.touched |= touching
        if config.still_arm_speed is not None:
            arm_speed = sim.joint_vel().norm(dim=-1)
            rest = rest * torch.exp(-((arm_speed / config.still_arm_speed) ** 2)) * (other_force == 0).float()
        approach = torch.zeros_like(speed)
        if config.approach_reward:
            potential = self._approach_potential(sim, outcome["state"])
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
            free = sim.robot_contact_force(allowed_bodies=BODIES) == 0
            success = object_rest & arm_still & free
        harmless = (self.scenario == WOBBLE) | (self.scenario == STILL)
        return {
            "success": success.float(),
            "object_rest": object_rest.float(),
            "fell": (~outcome["on_table"] | outcome["fallen"]).float(),
            "touched": self.touched.float(),
            "false_intervention": (harmless & self.touched).float(),
            "scenario": self.scenario.float(),
            "shape": self.shape.float(),
            "final_speed": outcome["speed"],
            "final_arm_speed": sim.joint_vel().norm(dim=-1),
        }


def _log_uniform(uniform, bounds: tuple[float, float]) -> Float[Tensor, " n"]:
    return uniform((math.log(bounds[0]), math.log(bounds[1]))).exp()


def body_x_axis(quaternion: Float[Tensor, "n 4"]) -> Float[Tensor, "n 3"]:
    """The body's x axis in world from orientation quaternions (w, x, y, z)."""
    w, x, y, z = quaternion.unbind(-1)
    return torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)], dim=-1)


def body_y_axis(quaternion: Float[Tensor, "n 4"]) -> Float[Tensor, "n 3"]:
    """The body's y axis in world from orientation quaternions (w, x, y, z)."""
    w, x, y, z = quaternion.unbind(-1)
    return torch.stack([2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x)], dim=-1)


def quaternion_multiply(a: Float[Tensor, "n 4"], b: Float[Tensor, "n 4"]) -> Float[Tensor, "n 4"]:
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ],
        dim=-1,
    )


def standing_state(
    pivot: Float[Tensor, "n 2"],
    heading: Float[Tensor, " n"],
    tilt: Float[Tensor, " n"],
    rate: Float[Tensor, " n"],
    half_width: Float[Tensor, " n"],
    half_height: Float[Tensor, " n"],
) -> Float[Tensor, "n 13"]:
    """Free-body states of cylinders or boxes standing on the edge of their base at `pivot` on the table, axis tilted
    by `tilt` toward `heading` and turning about the pivot at `rate` (rad/s, positive tilts further). The body's x axis
    starts along `heading`, so a box tips over the edge of its x face, `half_width` from its centre."""
    direction = torch.stack([heading.cos(), heading.sin(), torch.zeros_like(heading)], dim=-1)
    up = torch.tensor([0.0, 0.0, 1.0]).expand_as(direction)
    axis = tilt.sin()[:, None] * direction + tilt.cos()[:, None] * up
    # Across the base, from its centre down to its lowest edge (toward the tilt).
    down_edge = tilt.cos()[:, None] * direction - tilt.sin()[:, None] * up
    foot_point = torch.cat([pivot, torch.zeros_like(pivot[:, :1])], dim=-1)
    centre = foot_point + half_height[:, None] * axis - half_width[:, None] * down_edge
    turn = torch.stack([-heading.sin(), heading.cos(), torch.zeros_like(heading)], dim=-1)  # z x direction
    half_tilt, half_heading = tilt / 2, heading / 2
    tilt_turn = torch.cat([half_tilt.cos()[:, None], half_tilt.sin()[:, None] * turn], dim=-1)
    zeros = torch.zeros_like(heading)
    yaw = torch.stack([half_heading.cos(), zeros, zeros, half_heading.sin()], dim=-1)
    quaternion = quaternion_multiply(tilt_turn, yaw)
    angular = rate[:, None] * turn
    velocity = torch.cross(angular, centre - foot_point, dim=-1)
    return torch.cat([centre, quaternion, velocity, angular], dim=-1)
