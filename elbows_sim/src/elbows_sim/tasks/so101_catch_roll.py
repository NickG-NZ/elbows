"""SO-101 catch-roll: stop a cylinder rolling across the table before it falls off the edge.

Each episode places a cylinder on its side somewhere in front of the arm, with a random radius, length and mass,
and sets it rolling in a random direction. Its speed is chosen so that, left alone, it reaches the table's edge
after `time_to_edge` seconds. The arm starts near a raised ready pose. It may block, trap, push back or grasp the
object: any way of leaving it on the table and at rest counts.

Observations are privileged sim state: joint positions, velocities and the previous action; the gripper's
position; the object's position, velocity, angular velocity, axis direction, size and mass. The reward pays every
step the object is on the table and at rest (or, with `smooth_rest_speed`, more the slower it is), charges for its
speed, adds a small term for keeping the gripper near it, and costs jerky or fast arm motion. An object falling off
ends the episode with a penalty.

With `approach_reward`, a shaping term also guides the gripper toward where the object is about to be. It is
potential-based (each step pays the change in a potential), so going back and forth earns nothing and the best
behaviour is unchanged; it only helps exploration find the object. The potential is minus the gripper's distance
beyond `approach_radius` from a lead point `approach_lead` seconds ahead of the object, weighted by how much the
object still needs stopping (1 while it moves, fading to 0 at rest). Inside the radius, and once the object is at
rest, the term is zero.

With `contact_penalty`, the robot pays for touching anything but the object (the table, other objects, itself) in
proportion to the contact force, so hard hits cost more than grazes, whatever the environment holds.

With `settle_penalty`, the arm pays for joint speed in proportion to how settled the task is (the rest term: 0 while
the object moves, 1 once it is at rest on the table), so once the object stops, so does the arm. Holding the object
still costs nothing.

With `still_arm_speed`, stillness is the objective: the rest reward pays only as much as the arm is also still
(exp(-(joint speed / it)^2), joint speed over all joints in rad/s) and touching nothing but the object, and success
needs the arm slower than it and free of other contact too. The arm may end anywhere, holding the object or not; it
is not led to any pose. Leaning on the table to keep still earns nothing.

Domain randomisation, all off by default and drawn per episode, covers what we have measured or can bound about
the real rig (`.notes/research/rl-policies.md`, v6, gives the sources):
- `action_delay`: the command path's latency, from the policy's state reading to the servos seeing its goal.
- `object_delay`: the age of the observed object state, as a camera tracker would give it (rounded to control steps).
- `servo_response_scale`: each joint's fitted servo response (`actuators_robotd.toml`) varies by up to this fraction.
- `joint_offset`: a constant bias on each observed joint angle, for backlash and calibration error.
- `object_friction`, `object_rolling_friction`, `robot_friction`: friction coefficients of the object (a smooth
  plastic or metal cylinder) and the printed robot. The table's own friction is then set low, so that the object's
  values govern its contact with the table (MuJoCo takes the larger of the two geoms' values).
- `gripper_timeconst`: contact softness of the gripper's jaws, for the compliance designed into the printed gripper.

The task is left-right symmetric (`mirror_observation`): the arm's base yaw and wrist roll flip sign in the mirror
image. The SO-101's gripper is not quite symmetric (one jaw is fixed), so the mirror image is approximate there.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import TypeVar

import torch
from jaxtyping import Bool, Float, Int
from torch import Tensor

from ..core.sim import Sim
from ..core.spec import SceneSpec, TensorSpec
from ..core.task import Task
from ..formats.urdf import urdf_joints, urdf_links
from ..robots.so101 import so101_robot
from ..scenes import ARM_TABLETOP_ROLL
from .pose import GRIPPER_FRAME

OBJECT = "object"
TABLE = "table"
# The SO-101's gripper bodies, both jaws (the fixed one is part of the gripper link).
GRIPPER_BODIES = ("gripper_link", "moving_jaw_so101_v1_link")
# The table's friction (sliding, torsional, rolling) when friction is randomised: below any object or robot value, so
# theirs govern their contacts with the table.
LOW_TABLE_FRICTION = (0.1, 0.0, 0.0)
# The table top's extent in the scene (z = 0), metres.
TABLE_X = (-0.12, 0.40)
TABLE_Y = (-0.32, 0.32)
# Joint positions (rad) of the ready pose, in the stock arm's joint order: forearm raised, gripper over the
# table's middle, pointing down, half open.
READY_POSE = (0.0, -0.55, 0.26, 1.4, 0.0, 0.6)


def horizontal_axis_quaternion(axis: Float[Tensor, "n 3"]) -> Float[Tensor, "n 4"]:
    """Quaternions (w, x, y, z) turning the body's z axis onto horizontal unit vectors `axis`: a quarter turn
    about z × axis."""
    turn_axis = torch.stack([-axis[:, 1], axis[:, 0], torch.zeros_like(axis[:, 0])], dim=-1)
    half = math.pi / 4
    return torch.cat([torch.full_like(axis[:, :1], math.cos(half)), math.sin(half) * turn_axis], dim=-1)


def body_z_axis(quaternion: Float[Tensor, "n 4"]) -> Float[Tensor, "n 3"]:
    """The body's z axis in world from orientation quaternions (w, x, y, z)."""
    w, x, y, z = quaternion.unbind(-1)
    return torch.stack([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)], dim=-1)


def distance_to_table_edge(position: Float[Tensor, "n 2"], direction: Float[Tensor, "n 2"]) -> Float[Tensor, " n"]:
    """How far points travel along unit directions before leaving the table top."""
    lower = torch.tensor([TABLE_X[0], TABLE_Y[0]], device=position.device)
    upper = torch.tensor([TABLE_X[1], TABLE_Y[1]], device=position.device)
    bound = torch.where(direction > 0, upper, lower)
    safe_direction = torch.where(direction.abs() < 1e-6, torch.full_like(direction, 1e-6), direction)
    return ((bound - position) / safe_direction).clamp(min=0).min(dim=-1).values


def uniform_sampler(rng: torch.Generator, n: int):
    """Draws n values uniform within (low, high) bounds, or a shape's worth, from `rng`."""

    def uniform(bounds: tuple[float, float], *shape: int) -> Tensor:
        return bounds[0] + (bounds[1] - bounds[0]) * torch.rand(*shape if shape else (n,), generator=rng)

    return uniform


@dataclass(frozen=True, kw_only=True)
class SpawnConfig:
    """Cylinder dimensions, initial roll and arm pose."""

    radius_range: tuple[float, float] = (0.02, 0.04)
    half_length_range: tuple[float, float] = (0.03, 0.07)
    mass_range: tuple[float, float] = (0.03, 0.3)
    spawn_distance: tuple[float, float] = (0.15, 0.30)  # from the arm's base, metres
    spawn_bearing_deg: float = 60.0  # either side of straight ahead
    time_to_edge: tuple[float, float] = (0.7, 2.0)  # seconds an untouched roll takes to reach the edge
    max_speed: float = 0.5
    start_noise: float = 0.15  # rad, uniform, on each joint of the ready pose
    # Draw the mass log-uniformly (even odds per doubling), for ranges spanning more than a few times.
    log_mass: bool = False
    # How far the mass sits from a uniform solid toward a thin wall (0-1; a tape roll, an empty bottle).
    hollowness: tuple[float, float] = (0.0, 0.0)
    # This fraction of episodes start on the far side and roll at the arm, aimed at its base within the spread.
    toward_arm_fraction: float = 0.0
    toward_arm_distance: tuple[float, float] = (0.26, 0.36)  # m from the base
    toward_arm_bearing_deg: float = 35.0  # either side of straight ahead
    toward_arm_spread_deg: float = 15.0  # aim off the base, either side
    # Redraw starts whose cylinder (its axis segment, less its radius) comes closer than this to the base (m); 0: off.
    base_clearance: float = 0.0


@dataclass(frozen=True, kw_only=True)
class RewardConfig:
    """Reward terms and success thresholds."""

    rest_speed: float = 0.03  # m/s: slower than this counts as at rest
    # None: the rest reward is 1 below `rest_speed`, else 0. A speed (m/s): it is exp(-(speed / it)^2) instead,
    # rising smoothly as the object slows, so nearly stopping pays more than slowing a little.
    smooth_rest_speed: float | None = None
    fall_penalty: float = 5.0
    speed_penalty: float = 0.5
    proximity_reward: float = 0.1
    velocity_penalty: float = 0.001
    action_rate_penalty: float = 0.01
    # Approach shaping (see the module docstring); 0 turns it off.
    approach_reward: float = 0.0
    approach_lead: float = 0.25  # seconds ahead of the object
    approach_radius: float = 0.05  # metres; no guidance inside this
    # Per step, per 10 N of the robot's contact force with anything but the object (capped at 50 N); 0: off.
    contact_penalty: float = 0.0
    # Per step, times the sum of squared joint speeds (rad/s), times the rest term; 0: off.
    settle_penalty: float = 0.0
    # rad/s over all joints: the rest reward and success also need the arm still and free of non-object contact
    # (see the module docstring); None: the object's rest alone counts.
    still_arm_speed: float | None = None


@dataclass(frozen=True, kw_only=True)
class RandomisationConfig:
    """Per-episode variation in the rig and observations. Disabled by default."""

    action_delay: tuple[float, float] = (0.0, 0.0)  # s
    object_delay: tuple[float, float] = (0.0, 0.0)  # s, rounded to control steps
    servo_response_scale: float = 0.0  # response frequency and damping times U(1 - it, 1 + it), per joint
    joint_offset: float = 0.0  # rad, U(-it, it) per joint
    object_friction: tuple[float, float] | None = None  # sliding
    object_rolling_friction: tuple[float, float] | None = None  # m
    robot_friction: tuple[float, float] | None = None  # sliding
    gripper_timeconst: tuple[float, float] | None = None  # s; MuJoCo's default is 0.02
    # How bouncy the episode's contacts are: one contact damping ratio, drawn per episode, for the object, the table
    # and the robot (MuJoCo averages two touching geoms' values). 1 is critically damped; ~0.3 rebounds at about a
    # third of the impact speed; much lower is unstable in MuJoCo (0.1 can launch the object).
    contact_dampratio: tuple[float, float] | None = None
    # Observed radius and half-length are off by a factor U(1 - it, 1 + it) each, fixed per episode, as a detector's
    # size estimate would be.
    size_noise: float = 0.0
    # Whether the policy sees the object's mass (a real robot doesn't know it).
    observe_mass: bool = True


_Config = TypeVar("_Config", SpawnConfig, RewardConfig, RandomisationConfig)


def _config(cls: type[_Config], value: _Config | dict | None, overrides: dict) -> _Config:
    """Restore nested checkpoint dicts and apply flat CLI overrides or pre-config checkpoint settings."""
    changes = {f.name: overrides.pop(f.name) for f in fields(cls) if f.name in overrides}
    if value is None:
        return cls(**changes)
    if isinstance(value, dict):
        return cls(**(value | changes))
    return replace(value, **changes) if changes else value


class So101CatchRoll(Task):
    instruction = "stop the rolling object before it falls off the table"
    mirror_joint_signs = (-1.0, 1.0, 1.0, 1.0, -1.0, 1.0)  # shoulder_pan and wrist_roll flip
    # The scene's free bodies that domain randomisation gives the object's friction and bounce.
    object_bodies: tuple[str, ...] = (OBJECT,)

    def __init__(
        self,
        urdf: str | Path | None = None,
        actuators: str | Path | None = "actuators_robotd.toml",
        max_episode_steps: int = 150,
        *,
        self_collision: bool = True,
        spawn: SpawnConfig | dict | None = None,
        reward: RewardConfig | dict | None = None,
        randomisation: RandomisationConfig | dict | None = None,
        **overrides,
    ):
        self.spawn = _config(SpawnConfig, spawn, overrides)
        self.reward_config = _config(RewardConfig, reward, overrides)
        self.randomisation = _config(RandomisationConfig, randomisation, overrides)
        if overrides:
            raise TypeError(f"Unexpected catch-roll arguments: {', '.join(overrides)}")

        robot = so101_robot(urdf, actuators, self_collision=self_collision)
        joints = urdf_joints(robot.urdf)
        self.scene = SceneSpec(
            name=f"so101_roll:{robot.urdf.stem}",
            assets={"mjcf": ARM_TABLETOP_ROLL},
            actuated_joints=tuple(j.name for j in joints),
            frames=(GRIPPER_FRAME,),
            bodies=(OBJECT,),
            cameras=("front", "top"),
            physics_dt=0.005,
            decimation=4,  # 50 Hz control
            robot=robot,
            # The CPU backend used at most 76 rows per world over 256 randomised episodes of v4 and random actions.
            max_constraint_rows=128,
        )
        if len(joints) != len(READY_POSE):
            raise ValueError(f"the ready pose is for {len(READY_POSE)} joints; this URDF has {len(joints)}")
        lower = torch.tensor([j.lower for j in joints])
        upper = torch.tensor([j.upper for j in joints])
        self.joint_middle, self.joint_half_range = (upper + lower) / 2, (upper - lower) / 2
        self.joint_lower, self.joint_upper = lower, upper
        self.max_episode_steps = max_episode_steps
        self.spawn_bearing = math.radians(self.spawn.spawn_bearing_deg)
        control_dt = self.scene.physics_dt * self.scene.decimation
        self.object_delay_steps = tuple(round(t / control_dt) for t in self.randomisation.object_delay)
        self.robot_links = tuple(urdf_links(robot.urdf))

    @property
    def num_joints(self) -> int:
        return len(self.scene.actuated_joints)

    def bind(self, num_envs: int, device: torch.device) -> None:
        super().bind(num_envs, device)
        self.joint_middle = self.joint_middle.to(device)
        self.joint_half_range = self.joint_half_range.to(device)
        # The mirror image of the normalised joint positions: sign * position + offset.
        sign = torch.tensor(self.mirror_joint_signs, device=device)
        self.mirror_position_offset = (sign - 1) * self.joint_middle / self.joint_half_range
        self.previous_action = torch.zeros(num_envs, self.num_joints, device=device)
        # The approach potential after the previous step; NaN right after a reset (no shaping on the first step).
        self.approach_potential = torch.full((num_envs,), math.nan, device=device)
        # Each env's object: radius, half-length (m) and mass (kg).
        self.object_shape = torch.zeros(num_envs, 3, device=device)
        # What the policy is told about it: the same, unless randomisation adds size error or hides the mass.
        self.observed_shape = torch.zeros(num_envs, 3, device=device)
        # The object's state over the last control steps, newest first, and how many steps old each env observes it.
        self.object_history = torch.zeros(self.object_delay_steps[1] + 1, num_envs, 13, device=device)
        self.object_delay = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.observed_joint_offset = torch.zeros(num_envs, self.num_joints, device=device)

    def observation_spec(self) -> dict[str, TensorSpec]:
        return {"policy": TensorSpec((3 * self.num_joints + 3 + 15 + 3,))}

    # --- reset ---------------------------------------------------------------------------------------------------
    def reset(self, sim: Sim, env_ids: Int[Tensor, " num_ids"], rng: torch.Generator) -> None:
        n = len(env_ids)
        uniform = uniform_sampler(rng, n)
        sim.reset(env_ids)
        size, mass, hollowness = self._draw_object(uniform, n)
        self._set_object(sim, env_ids, size, mass, hollowness if self.spawn.hollowness != (0.0, 0.0) else None)
        sim.set_body_state(OBJECT, env_ids, self._roll_start(uniform, rng, size).to(sim.device))
        self._start_arm(sim, env_ids, rng)
        self._randomise(sim, env_ids, rng)
        self.object_history[:, env_ids] = sim.body_state(OBJECT)[env_ids].to(self.device)

    def _draw_object(self, uniform, n: int) -> tuple[Float[Tensor, "n 3"], Float[Tensor, " n"], Float[Tensor, " n"]]:
        """A cylinder's size (radius, half-length, 0), mass and hollowness, on the CPU. Draws hollowness only when
        its range is not (0, 0), so seeds keep their episodes."""
        spawn = self.spawn
        radius = uniform(spawn.radius_range)
        half_length = uniform(spawn.half_length_range)
        if spawn.log_mass:
            mass = uniform((math.log(spawn.mass_range[0]), math.log(spawn.mass_range[1]))).exp()
        else:
            mass = uniform(spawn.mass_range)
        size = torch.stack([radius, half_length, torch.zeros(n)], dim=-1)
        hollowness = uniform(spawn.hollowness) if spawn.hollowness != (0.0, 0.0) else torch.zeros(n)
        return size, mass, hollowness

    def _set_object(
        self,
        sim: Sim,
        env_ids: Int[Tensor, " num_ids"],
        size: Float[Tensor, "num_ids 3"],
        mass: Float[Tensor, " num_ids"],
        hollowness: Float[Tensor, " num_ids"] | None,
    ) -> None:
        """Give the envs' cylinders their size and mass, and remember them."""
        hollowness = None if hollowness is None else hollowness.to(sim.device)
        sim.set_body_size_and_mass(OBJECT, env_ids, size.to(sim.device), mass.to(sim.device), hollowness)
        self.object_shape[env_ids] = torch.stack([size[:, 0], size[:, 1], mass], dim=-1).to(self.device)

    def _roll_start(self, uniform, rng: torch.Generator, size: Float[Tensor, "n 3"]) -> Float[Tensor, "n 13"]:
        """Free-body states (CPU) of cylinders of `size` lying on their side and rolling (see the module docstring)."""
        spawn = self.spawn
        n = len(size)
        radius = size[:, 0]
        position, heading = self._clear_spawn(uniform, rng, size)
        direction = torch.stack([heading.cos(), heading.sin()], dim=-1)
        speed = (distance_to_table_edge(position, direction) / uniform(spawn.time_to_edge)).clamp(max=spawn.max_speed)
        velocity = torch.cat([direction * speed[:, None], torch.zeros(n, 1)], dim=-1)
        # On its side, axis across the direction of travel, rolling without slipping: omega = z x v / r.
        axis = torch.stack([-direction[:, 1], direction[:, 0], torch.zeros(n)], dim=-1)
        quaternion = horizontal_axis_quaternion(axis)
        angular_velocity = torch.stack([-velocity[:, 1], velocity[:, 0], torch.zeros(n)], dim=-1) / radius[:, None]
        centre = torch.cat([position, radius[:, None]], dim=-1)
        return torch.cat([centre, quaternion, velocity, angular_velocity], dim=-1)

    def _start_arm(self, sim: Sim, env_ids: Int[Tensor, " num_ids"], rng: torch.Generator) -> None:
        """Put the arm near the ready pose, at rest."""
        noise = (torch.rand(len(env_ids), self.num_joints, generator=rng) * 2 - 1) * self.spawn.start_noise
        start = (torch.tensor(READY_POSE) + noise).clamp(self.joint_lower, self.joint_upper).to(sim.device)
        sim.set_joint_state(env_ids, start, torch.zeros_like(start))
        # As if the previous step had held the start pose, so the first step's change isn't arbitrary.
        self.previous_action[env_ids] = sim.action_of(start)
        self.approach_potential[env_ids] = math.nan

    def _clear_spawn(
        self, uniform, rng: torch.Generator, size: Float[Tensor, "n 3"]
    ) -> tuple[Float[Tensor, "n 2"], Float[Tensor, " n"]]:
        """`_spawn_roll`'s positions and headings, redrawn where the cylinder would come within `base_clearance`."""
        radius, half_length = size[:, 0], size[:, 1]
        position, heading = self._spawn_roll(uniform, len(size))
        if self.spawn.base_clearance > 0:
            for _ in range(20):
                close = self._base_gap(position, heading, radius, half_length) < self.spawn.base_clearance
                if not close.any():
                    break
                count = int(close.sum())
                position[close], heading[close] = self._spawn_roll(uniform_sampler(rng, count), count)
        return position, heading

    def _spawn_roll(self, uniform, n: int) -> tuple[Float[Tensor, "n 2"], Float[Tensor, " n"]]:
        """Start positions and headings: anywhere in front of the arm in any direction, or with
        `toward_arm_fraction`, from the far side aimed at the base. Draws the extra numbers only when that's on."""
        spawn = self.spawn
        distance = uniform(spawn.spawn_distance)
        bearing = uniform((-self.spawn_bearing, self.spawn_bearing))
        heading = uniform((-math.pi, math.pi))
        if spawn.toward_arm_fraction > 0:
            toward = uniform((0.0, 1.0)) < spawn.toward_arm_fraction
            far_bearing = math.radians(spawn.toward_arm_bearing_deg)
            far_distance = uniform(spawn.toward_arm_distance)
            far = uniform((-far_bearing, far_bearing))
            spread = math.radians(spawn.toward_arm_spread_deg)
            aim = far + math.pi + uniform((-spread, spread))
            distance = torch.where(toward, far_distance, distance)
            bearing = torch.where(toward, far, bearing)
            heading = torch.where(toward, aim, heading)
        position = torch.stack([distance * bearing.cos(), distance * bearing.sin()], dim=-1)
        return position, heading

    @staticmethod
    def _base_gap(
        position: Float[Tensor, "n 2"], heading: Float[Tensor, " n"], radius: Float[Tensor, " n"], half_length: Tensor
    ) -> Float[Tensor, " n"]:
        """Horizontal gap between the arm's base (the origin) and a cylinder lying across its direction of travel."""
        axis = torch.stack([-heading.sin(), heading.cos()], dim=-1)
        along = (-(position * axis).sum(-1)).clamp(-half_length, half_length)
        nearest = position + axis * along[:, None]
        return nearest.norm(dim=-1) - radius

    def _randomise(self, sim: Sim, env_ids: Int[Tensor, " num_ids"], rng: torch.Generator) -> None:
        """Draw this episode's domain randomisation. Draws nothing for what is off, so seeds keep their episodes."""
        randomisation = self.randomisation
        n = len(env_ids)

        def uniform(bounds: tuple[float, float], *shape: int) -> Tensor:
            return bounds[0] + (bounds[1] - bounds[0]) * torch.rand(*shape if shape else (n,), generator=rng)

        if randomisation.action_delay != (0.0, 0.0):
            sim.set_action_delay(env_ids, uniform(randomisation.action_delay).to(sim.device))
        if self.object_delay_steps != (0, 0):
            low, high = self.object_delay_steps
            self.object_delay[env_ids] = torch.randint(low, high + 1, (n,), generator=rng).to(self.device)
        if randomisation.servo_response_scale:
            spread = (1 - randomisation.servo_response_scale, 1 + randomisation.servo_response_scale)
            frequency, damping = uniform(spread, n, self.num_joints), uniform(spread, n, self.num_joints)
            sim.set_servo_response_scale(env_ids, frequency.to(sim.device), damping.to(sim.device))
        if randomisation.joint_offset:
            offset = uniform((-randomisation.joint_offset, randomisation.joint_offset), n, self.num_joints)
            self.observed_joint_offset[env_ids] = offset.to(self.device)
        if randomisation.object_friction or randomisation.object_rolling_friction or randomisation.robot_friction:
            table = torch.tensor(LOW_TABLE_FRICTION).expand(n, 3)
            sim.set_contact_properties(TABLE, env_ids, friction=table.to(sim.device))
        if randomisation.object_friction or randomisation.object_rolling_friction:
            sliding = uniform(randomisation.object_friction) if randomisation.object_friction else torch.full((n,), 0.8)
            rolling = (
                uniform(randomisation.object_rolling_friction)
                if randomisation.object_rolling_friction
                else torch.full((n,), 3e-4)
            )
            friction = torch.stack([sliding, torch.full((n,), 0.005), rolling], dim=-1)
            for name in self.object_bodies:
                sim.set_contact_properties(name, env_ids, friction=friction.to(sim.device))
        if randomisation.robot_friction:
            # Torsional and rolling friction don't apply to the robot's 3-dimensional contacts.
            friction = torch.stack([uniform(randomisation.robot_friction), torch.zeros(n), torch.zeros(n)], dim=-1)
            for link in self.robot_links:
                sim.set_contact_properties(link, env_ids, friction=friction.to(sim.device))
        if randomisation.gripper_timeconst:
            timeconst = uniform(randomisation.gripper_timeconst).to(sim.device)
            for body in GRIPPER_BODIES:
                sim.set_contact_properties(body, env_ids, timeconst=timeconst)
        if randomisation.contact_dampratio:
            dampratio = uniform(randomisation.contact_dampratio).to(sim.device)
            for name in (*self.object_bodies, TABLE, *self.robot_links):
                sim.set_contact_properties(name, env_ids, dampratio=dampratio)
        observed = self.object_shape[env_ids].clone()
        if randomisation.size_noise:
            noise = randomisation.size_noise
            observed[:, :2] *= uniform((1 - noise, 1 + noise), n, 2).to(self.device)
        if not randomisation.observe_mass:
            observed[:, 2] = 0.0
        self.observed_shape[env_ids] = observed

    def advance(self, sim: Sim) -> None:
        if len(self.object_history) > 1:
            self.object_history = torch.cat([sim.body_state(OBJECT)[None].to(self.device), self.object_history[:-1]])

    # --- observation ---------------------------------------------------------------------------------------------
    def observe(self, sim: Sim) -> dict[str, Float[Tensor, "num_envs obs_dim"]]:
        if len(self.object_history) > 1:
            state = self.object_history[self.object_delay, torch.arange(self.num_envs, device=self.device)]
        else:
            state = sim.body_state(OBJECT)
        return self.observation(sim, state)

    def observation(
        self, sim: Sim, state: Float[Tensor, "num_envs 13"]
    ) -> dict[str, Float[Tensor, "num_envs obs_dim"]]:
        """The policy's observation with the object in `state` (position, quaternion, linear and angular velocity),
        e.g. an object tracker's estimate on the real robot; the arm's state comes from `sim`."""
        positions = (sim.joint_pos() + self.observed_joint_offset - self.joint_middle) / self.joint_half_range
        gripper = sim.frame_pos(GRIPPER_FRAME)
        object_position, quaternion, velocity, angular_velocity = (
            state[:, :3],
            state[:, 3:7],
            state[:, 7:10],
            state[:, 10:],
        )
        shape = torch.cat([10.0 * self.observed_shape[:, :2], self.observed_shape[:, 2:]], dim=-1)
        parts = [
            positions,
            0.1 * sim.joint_vel(),
            self.previous_action,
            gripper,
            object_position,
            velocity,
            0.1 * angular_velocity,
            body_z_axis(quaternion),
            shape,
            object_position - gripper,
        ]
        return {"policy": torch.cat(parts, dim=-1)}

    def mirror_observation(
        self,
        observation: dict[str, Float[Tensor, "batch obs_dim"]],
        mirror_action: Callable[[Float[Tensor, "batch num_joints"]], Float[Tensor, "batch num_joints"]],
    ) -> dict[str, Float[Tensor, "batch obs_dim"]]:
        """Reflect through the x-z plane: y flips for positions and velocities, x and z for the angular velocity
        (a pseudovector), and the base yaw and wrist roll joints flip sign."""
        x = observation["policy"]
        j = self.num_joints
        sign = torch.tensor(self.mirror_joint_signs, device=x.device)
        flip_y = torch.tensor([1.0, -1.0, 1.0], device=x.device)
        flip_xz = torch.tensor([-1.0, 1.0, -1.0], device=x.device)
        parts = [
            sign * x[:, :j] + self.mirror_position_offset.to(x.device),  # joint positions
            sign * x[:, j : 2 * j],  # joint velocities
            mirror_action(x[:, 2 * j : 3 * j]),  # previous action
            flip_y * x[:, 3 * j : 3 * j + 3],  # gripper position
            flip_y * x[:, 3 * j + 3 : 3 * j + 6],  # object position
            flip_y * x[:, 3 * j + 6 : 3 * j + 9],  # object velocity
            flip_xz * x[:, 3 * j + 9 : 3 * j + 12],  # object angular velocity
            flip_y * x[:, 3 * j + 12 : 3 * j + 15],  # object axis
            x[:, 3 * j + 15 : 3 * j + 18],  # object shape
            flip_y * x[:, 3 * j + 18 : 3 * j + 21],  # object - gripper
        ]
        return {"policy": torch.cat(parts, dim=-1)}

    # --- outcome -------------------------------------------------------------------------------------------------
    def _object(self, sim: Sim) -> tuple[Float[Tensor, "num_envs 3"], Float[Tensor, " num_envs"]]:
        """The object's position and speed."""
        state = sim.body_state(OBJECT)
        return state[:, :3], state[:, 7:10].norm(dim=-1)

    def _on_table(self, position: Float[Tensor, "num_envs 3"]) -> Bool[Tensor, " num_envs"]:
        """Whether the object hasn't dropped below the table top (it may be held above it)."""
        return position[:, 2] > -0.02

    def _approach_potential(self, sim: Sim) -> Float[Tensor, " num_envs"]:
        """Minus the gripper's distance beyond `approach_radius` from the object's lead point on the table,
        weighted by how far the object is from rest."""
        config = self.reward_config
        state = sim.body_state(OBJECT)
        position, velocity = state[:, :3], state[:, 7:10]
        lead = position + config.approach_lead * velocity
        # Scalar bounds: no small tensor to copy to the device each step.
        lead_x = lead[:, 0].clamp(*TABLE_X)
        lead_y = lead[:, 1].clamp(*TABLE_Y)
        lead = torch.stack([lead_x, lead_y, position[:, 2]], dim=-1)
        distance = (lead - sim.frame_pos(GRIPPER_FRAME)).norm(dim=-1)
        rest_speed = config.smooth_rest_speed or config.rest_speed
        needs_stopping = 1 - torch.exp(-((velocity.norm(dim=-1) / rest_speed) ** 2))
        return -needs_stopping * (distance - config.approach_radius).clamp(min=0)

    def reward(self, sim: Sim, action: Float[Tensor, "num_envs num_joints"]) -> Float[Tensor, " num_envs"]:
        config = self.reward_config
        position, speed = self._object(sim)
        on_table = self._on_table(position)
        if config.smooth_rest_speed is None:
            rest = (on_table & (speed < config.rest_speed)).float()
        else:
            rest = on_table.float() * torch.exp(-((speed / config.smooth_rest_speed) ** 2))
        gap = (position - sim.frame_pos(GRIPPER_FRAME)).norm(dim=-1)
        approach = torch.zeros_like(speed)
        contact = torch.zeros_like(speed)
        if config.contact_penalty or config.still_arm_speed is not None:
            contact_force = sim.robot_contact_force(allowed_bodies=(OBJECT,))
            contact = (contact_force / 10.0).clamp(max=5.0)
        if config.still_arm_speed is not None:
            arm_speed = sim.joint_vel().norm(dim=-1)
            rest = rest * torch.exp(-((arm_speed / config.still_arm_speed) ** 2)) * (contact_force == 0).float()
        if config.approach_reward:
            potential = self._approach_potential(sim)
            approach = (potential - self.approach_potential).nan_to_num(0.0)
            self.approach_potential = potential
        reward = (
            rest
            - config.speed_penalty * speed.clamp(max=1.0) * on_table.float()
            + config.proximity_reward * torch.exp(-gap / 0.1)
            - config.fall_penalty * (~on_table).float()
            - config.velocity_penalty * (sim.joint_vel() ** 2).sum(-1)
            - config.action_rate_penalty * ((action - self.previous_action) ** 2).sum(-1)
            + config.approach_reward * approach
            - config.contact_penalty * contact
            - config.settle_penalty * rest * (sim.joint_vel() ** 2).sum(-1)
        )
        self.previous_action = action.detach().clone()
        return reward

    def terminated(self, sim: Sim) -> Bool[Tensor, " num_envs"]:
        position, _ = self._object(sim)
        return ~self._on_table(position)

    def metrics(self, sim: Sim) -> dict[str, Float[Tensor, " num_envs"]]:
        config = self.reward_config
        position, speed = self._object(sim)
        on_table = self._on_table(position)
        object_rest = on_table & (speed < config.rest_speed)
        success = object_rest
        if config.still_arm_speed is not None:
            arm_still = sim.joint_vel().norm(dim=-1) < config.still_arm_speed
            free = sim.robot_contact_force(allowed_bodies=(OBJECT,)) == 0
            success = object_rest & arm_still & free
        return {
            "success": success.float(),
            "object_rest": object_rest.float(),
            "fell": (~on_table).float(),
            "final_speed": speed,
            "final_arm_speed": sim.joint_vel().norm(dim=-1),  # rad/s, over all joints
        }
