"""Can the SO-101 catch a tipping object between its jaws? A scripted, privileged expert and its variants.

For tipping starts of `so101_reactive` (its `tip` scenario, under a recipe's settings: rig randomisation included),
the expert:
1. predicts each object's fall from its initial state: a rigid body pivoting about the edge of its base,
   I_pivot * theta'' = m g R sin(theta - theta_tip), checked against the untouched fall in simulation;
2. plans a catch at an intercept: the point `height` of the way up the object, where it will be at tilt `tilt`.
   Two grips (the gripper frame's x axis is the jaw axis, its z axis the direction the fingers point):
   - `mouth`: the gap between the jaws in the fall plane (jaw axis across the object's axis and its motion), the
     object's axis in the middle of the gap, as deep as it fits. The palm stops it if the fingers point back along
     its motion; the 5-joint arm points the fingers within its own vertical plane, so that is exact only for falls
     straight toward or away from the base.
   - `paddle`: the moving jaw wide open and the fixed jaw's inner face across the object's path (jaw axis along its
     motion), the object stopping against it, the moving jaw closing behind it. Reachable for any fall direction.
   Weighted damped least-squares IK (five arm joints; position plus two orientation terms) gives the joints.
3. runs variants: grip x intercept tilt x height; going straight there (`direct`), waiting further down the fall path
   and moving in just before the intercept (`pre`), or streaming targets that move along with the predicted object
   (`stream`); closing the gripper when the object's axis is in the mouth (`near`), on the first gripper contact
   (`touch`), or never (`cradle`). `plan` chooses per start among all intercepts and grips, using a model of the
   servos (speed limit, second-order response, delay) to predict when the gripper arrives and whether the arm's
   path sweeps through the falling object.

It reports success per variant, the starts no variant catches, success by object height, width, shape and fall
direction relative to the arm, arrival against the intercept time, and failure modes, and renders film strips and a
video of a few successes and failures to --out. With --servo-speedup 3 the servos respond three times faster (same
speed limit). With --level fast3 or ideal the arm gets the tip-ceiling actuators (`ceiling/levels.py`) and the
servo model their speed limit and response.

usage: uv run python elbows_learn/scripts/so101_reactive/tip_expert.py [--recipe so101_reactive_ppo_v3]
           [--episodes 384] [--seed 7] [--servo-speedup 1.0 | --level stock|fast3|ideal] [--quick] [--workers 8]
           [--out runs/reactive/tip_expert]
"""

from __future__ import annotations

import argparse
import dataclasses
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np
import torch
from elbows_learn.rl.recipes import RECIPES
from elbows_sim.tasks.pose import GRIPPER_FRAME
from elbows_sim.tasks.so101_catch_roll import GRIPPER_BODIES, body_z_axis
from elbows_sim.tasks.so101_reactive import BODIES, BOX, ScenarioConfig, So101Reactive
from PIL import Image, ImageDraw

from elbows_sim import TaskEnv, make_sim

GRAVITY = 9.81
CONTROL_DT = 0.02
GRIPPER_CLOSED = -0.2  # rad: the gripper's closed end
PADDLE_OPENING = 1.9  # rad: the moving jaw swung back beside the palm
PALM_DEPTH = -0.055  # m along the gripper frame's z: the bottom of the mouth (the tip of the fixed jaw is at ~0)
PADDLE_DEPTH = -0.02  # m: where along the fixed jaw a paddle meets the object
JAW_CLEARANCE = 0.015  # m of gap beyond the object's width when the jaws straddle it
ARRIVED = 0.02  # m between the mouth point and its planned catch point
REACHABLE_POSITION = 0.015  # m: a plan further off counts as unreachable
REACHABLE_AXIS_DEG = 15.0  # jaw axis this far off its goal counts as unreachable
PRE_OFFSET = 0.06  # m down the fall path for `pre`'s waiting pose
PRE_LEAD = 0.2  # s before the predicted intercept at which `pre` moves in
STREAM_LEAD = 0.3  # s ahead of the predicted object that `stream` aims
ARM_RADIUS = 0.025  # m: the arm's links as capsules, for predicting knocks
KNOCK_MARGIN = 0.01  # m
FALL_MARKS_DEG = (30.0, 45.0, 60.0)
CLOSE_MODES = ("near", "touch", "cradle")
GRIPS = ("mouth", "paddle")
PLAN_TILTS_DEG = (10.0, 15.0, 20.0, 25.0, 30.0, 35.0, 40.0, 45.0, 50.0, 55.0)
PLAN_HEIGHTS = (0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
STREAM_TILTS_DEG = (5.0, *PLAN_TILTS_DEG)
# The servos as `actuators_robotd.toml` fits them: natural frequency (rad/s) and damping ratio per joint.
SERVO_FREQUENCY = np.array([6.73, 6.65, 8.28, 6.78, 6.69, 9.74])
SERVO_DAMPING = np.array([0.43, 0.40, 0.80, 0.43, 0.41, 0.65])
SERVO_MAX_SPEED = 4.0  # rad/s
COMMAND_DELAY = 0.02  # s, the middle of the rig's 5-30 ms
# s added to the servo model's arrival: it takes the position loop's tracking as perfect, and arrives this much
# earlier than the simulated arm (median over `plan`'s choices in a 48-start trial).
ARRIVAL_BIAS = 0.08
# A start whose object ends tilted further than this "succeeds" lying down: a squat box on its side can keep its top
# above half its height. Counted apart from catches.
LYING_TILT_DEG = 70.0


@dataclass(frozen=True)
class ServoModel:
    """What `plan` assumes about the servos: `SERVO_FREQUENCY` times `response_scale` (0: no response stage, the
    position follows the speed-limited setpoint), a setpoint speed limit, and the arrival correction."""

    response_scale: float = 1.0
    max_speed: float = SERVO_MAX_SPEED
    arrival_bias: float = ARRIVAL_BIAS


# --- environment ---------------------------------------------------------------------------------------------------
def tip_env(task_kwargs: dict, episodes: int, seed: int, servo_speedup: float) -> TaskEnv:
    kwargs = dict(task_kwargs)
    config = kwargs.pop("scenarios", None) or ScenarioConfig()
    if isinstance(config, dict):
        config = ScenarioConfig(**config)
    task = So101Reactive(**kwargs, scenarios=dataclasses.replace(config, weights={"tip": 1.0}))
    env = TaskEnv(task, make_sim("mujoco", task.scene, episodes, "cpu"), seed=seed)
    env.reset(seed=seed)
    if servo_speedup != 1.0:
        # Keep each env's randomised response, scaled: frequency times `servo_speedup`, damping as drawn.
        profile = env.sim._profile
        frequency = profile.response_frequency / profile.base_response_frequency
        damping = profile.response_damping / profile.base_response_damping
        env.sim.set_servo_response_scale(
            torch.arange(episodes),
            torch.tensor(servo_speedup * frequency, dtype=torch.float32),
            torch.tensor(damping, dtype=torch.float32),
        )
    return env


@dataclass
class Starts:
    """Each env's tipping object at the start (privileged): where it pivots, which way it falls, how far and fast."""

    pivot: np.ndarray  # [n, 2] base edge it pivots about, on the table
    heading: np.ndarray  # [n, 2] horizontal fall direction
    tilt: np.ndarray  # [n] rad from upright
    rate: np.ndarray  # [n] rad/s toward the fall
    half_depth: np.ndarray  # [n] half-width over which it tips (along its motion)
    half_side: np.ndarray  # [n] the other half-width
    half_height: np.ndarray  # [n]
    shape: np.ndarray  # [n] 0 cylinder, 1 box
    mass: np.ndarray  # [n] kg
    inertia_pivot: np.ndarray  # [n] kg m^2 about the pivot edge
    joints: np.ndarray  # [n, 6] the arm's start


def read_starts(env: TaskEnv) -> Starts:
    task, sim = env.task, env.sim
    state = task.object_state(sim).cpu().double()
    axis = body_z_axis(state[:, 3:7]).numpy()
    centre = state[:, :3].numpy()
    half = task.half_extents.cpu().double().numpy()
    heading = axis[:, :2] / np.linalg.norm(axis[:, :2], axis=1, keepdims=True).clip(1e-9)
    tilt = np.arccos(axis[:, 2].clip(-1, 1))
    down_edge = np.c_[np.cos(tilt)[:, None] * heading, -np.sin(tilt)]
    foot = centre - half[:, 2:3] * axis + half[:, 0:1] * down_edge
    turn = np.c_[-heading[:, 1], heading[:, 0], np.zeros(len(tilt))]
    rate = (state[:, 10:13].numpy() * turn).sum(1)
    shape = task.shape.cpu().numpy()
    mass = np.zeros(len(tilt))
    inertia = np.zeros(len(tilt))
    for i in range(len(tilt)):
        values = sim._bodies[BODIES[shape[i]]].values(i)
        mass[i] = values.mass
        # About the body's y axis (a box tips over its x face; a cylinder is symmetric), moved to the pivot edge.
        inertia[i] = values.inertia[1] + values.mass * (half[i, 2] ** 2 + half[i, 0] ** 2)
    joints = sim.joint_pos().numpy().astype(float)
    return Starts(foot[:, :2], heading, tilt, rate, half[:, 0], half[:, 1], half[:, 2], shape, mass, inertia, joints)


# --- fall prediction -----------------------------------------------------------------------------------------------
@dataclass
class Fall:
    """Predicted tilt over time for each env, every `dt` seconds from the start."""

    dt: float
    tilt: np.ndarray  # [n, steps] rad

    def tilt_at(self, t: np.ndarray | float) -> np.ndarray:
        index = np.clip(np.asarray(t) / self.dt, 0, self.tilt.shape[1] - 1).astype(int)
        return self.tilt[np.arange(len(self.tilt)), index]

    def time_to(self, tilt: np.ndarray | float) -> np.ndarray:
        """First time each env passes `tilt` (rad); nan if it never does."""
        passed = self.tilt >= np.broadcast_to(np.asarray(tilt, dtype=float), (len(self.tilt),))[:, None]
        return np.where(passed.any(1), passed.argmax(1) * self.dt, np.nan)


def predict_fall(starts: Starts, horizon: float = 2.0, dt: float = 0.001) -> Fall:
    """A rigid body pivoting about its base edge, integrated with RK4, until it lies on the table."""
    arm = np.hypot(starts.half_height, starts.half_depth)
    tipping = np.arctan(starts.half_depth / starts.half_height)
    gain = starts.mass * GRAVITY * arm / starts.inertia_pivot

    def acceleration(theta):
        return gain * np.sin(theta - tipping)

    theta = starts.tilt.copy()
    omega = starts.rate.copy()
    tilts = []
    for _ in range(int(horizon / dt)):
        tilts.append(theta.copy())
        k1v, k1a = omega, acceleration(theta)
        k2v, k2a = omega + 0.5 * dt * k1a, acceleration(theta + 0.5 * dt * k1v)
        k3v, k3a = omega + 0.5 * dt * k2a, acceleration(theta + 0.5 * dt * k2v)
        k4v, k4a = omega + dt * k3a, acceleration(theta + dt * k3v)
        theta = np.minimum(theta + dt / 6 * (k1v + 2 * k2v + 2 * k3v + k4v), math.pi / 2)
        omega = omega + dt / 6 * (k1a + 2 * k2a + 2 * k3a + k4a)
    return Fall(dt, np.stack(tilts, 1))


def object_frame(starts: Starts, i: int, tilt: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For env `i` tilted to `tilt`: its base centre, axis direction, and the direction its axis points move in."""
    heading = np.r_[starts.heading[i], 0.0]
    up = np.array([0.0, 0.0, 1.0])
    axis = math.sin(tilt) * heading + math.cos(tilt) * up
    motion = math.cos(tilt) * heading - math.sin(tilt) * up
    base_centre = np.r_[starts.pivot[i], 0.0] - starts.half_depth[i] * motion
    return base_centre, axis, motion


# --- the gripper's mouth -------------------------------------------------------------------------------------------
class Mouth:
    """The gap between the jaws in the gripper frame (`GRIPPER_FRAME`, the tool reference at the fixed jaw's tip),
    from the jaws' collision meshes. The jaws open along the frame's x axis (the moving jaw on -x) and point along
    +z; the palm is at z ~ -5.5 cm."""

    OPENINGS = np.round(np.arange(0.3, 1.45, 0.1), 2)
    DEPTHS = np.arange(0.0, PALM_DEPTH - 1e-9, -0.005)

    def __init__(self, sim, frame_body: int):
        model = sim.model
        data = mujoco.MjData(model)
        fixed_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, GRIPPER_BODIES[0])
        moving_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, GRIPPER_BODIES[1])
        colliding = [g for g in range(model.ngeom) if model.geom_contype[g] or model.geom_conaffinity[g]]
        self.fixed_inner = np.zeros(len(self.DEPTHS))
        self.moving_inner = np.full((len(self.OPENINGS), len(self.DEPTHS)), np.nan)
        self.moving_tip = np.zeros(len(self.OPENINGS))
        for k, opening in enumerate(self.OPENINGS):
            data.qpos[sim._qpos_adr[5]] = opening
            mujoco.mj_kinematics(model, data)
            origin = data.xpos[frame_body]
            rotation = data.xmat[frame_body].reshape(3, 3)
            vertices = {fixed_body: [], moving_body: []}
            for g in colliding:
                body = model.geom_bodyid[g]
                if body in vertices and model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
                    mesh = model.geom_dataid[g]
                    first = model.mesh_vertadr[mesh]
                    local = model.mesh_vert[first : first + model.mesh_vertnum[mesh]].astype(float)
                    with np.errstate(all="ignore"):  # spurious matmul warnings from macOS Accelerate
                        world = local @ data.geom_xmat[g].reshape(3, 3).T + data.geom_xpos[g]
                        vertices[body].append((world - origin) @ rotation)
            fixed = np.vstack(vertices[fixed_body])
            moving = np.vstack(vertices[moving_body])
            self.moving_tip[k] = moving[:, 2].max()
            for j, depth in enumerate(self.DEPTHS):
                near_fixed = fixed[np.abs(fixed[:, 2] - depth) < 0.004]
                near_moving = moving[np.abs(moving[:, 2] - depth) < 0.004]
                self.fixed_inner[j] = near_fixed[:, 0].min()
                if len(near_moving):
                    self.moving_inner[k, j] = near_moving[:, 0].max()

    def mouth_fit(self, half_side: float, half_depth: float) -> tuple[float, np.ndarray, bool]:
        """Opening and the point in the gripper frame for an object's axis in the mouth: as deep as its depth along
        the fingers allows, the smallest opening whose gap clears it with the moving jaw reaching past its axis.
        False if no opening clears it (then the widest)."""
        depth = min(PALM_DEPTH + half_depth + 0.003, -0.005)
        j = int(np.argmin(np.abs(self.DEPTHS - depth)))
        gaps = self.fixed_inner[j] - self.moving_inner[:, j]
        reaches = self.moving_tip >= depth
        fits = (gaps >= 2 * half_side + JAW_CLEARANCE) & reaches
        k = int(np.argmax(fits)) if fits.any() else int(np.nanargmax(np.where(reaches, gaps, -1.0)))
        centre = 0.5 * (self.fixed_inner[j] + self.moving_inner[k, j])
        if not np.isfinite(centre):
            centre = self.fixed_inner[j] - half_side - 0.005
        return float(self.OPENINGS[k]), np.array([centre, 0.0, self.DEPTHS[j]]), bool(fits.any())

    def paddle_point(self, half_depth: float) -> np.ndarray:
        """Where an object's axis is when its side rests on the fixed jaw's inner face (gripper frame)."""
        j = int(np.argmin(np.abs(self.DEPTHS - PADDLE_DEPTH)))
        return np.array([self.fixed_inner[j] - half_depth - 0.003, 0.0, PADDLE_DEPTH])


# --- planning ------------------------------------------------------------------------------------------------------
@dataclass
class Catch:
    """A catch pose for one env and intercept: joint targets, where the object's axis should meet the mouth point,
    the IK's errors, and the servo model's predictions."""

    grip: str
    tilt_deg: float
    height: float
    joints: np.ndarray  # [6], gripper open
    point: np.ndarray  # [3] world
    mouth: np.ndarray  # [3] the mouth point in the gripper frame
    position_error: float  # m
    axis_error_deg: float  # jaw axis away from its goal
    facing_error_deg: float  # fingers away from pointing back along the object's motion
    fits: bool  # the opening clears the object
    intercept_time: float  # s, predicted
    arrival_time: float  # s, predicted by the servo model; inf if never within ARRIVED
    knock: bool  # the arm's predicted path passes through the falling object before the intercept

    @property
    def reachable(self) -> bool:
        return self.position_error <= REACHABLE_POSITION and self.axis_error_deg <= REACHABLE_AXIS_DEG

    @property
    def margin(self) -> float:
        return self.intercept_time - self.arrival_time


def servo_paths(start: np.ndarray, goal: np.ndarray, steps: int, servo: ServoModel) -> np.ndarray:
    """Joint angles [steps, joints] every control step, commanding `goal` from rest at `start`: the speed-limited
    setpoint, the second-order response (`SERVO_FREQUENCY`, `SERVO_DAMPING`) and the command delay; tracking of
    the response by the position loop is taken as perfect."""
    dt = 0.005
    frequency = SERVO_FREQUENCY * servo.response_scale
    setpoint = start.copy()
    position = start.copy()
    velocity = np.zeros_like(start)
    out = []
    for k in range(steps * 4):
        if k * dt >= COMMAND_DELAY:
            setpoint = setpoint + np.clip(goal - setpoint, -servo.max_speed * dt, servo.max_speed * dt)
        if servo.response_scale > 0:
            acceleration = frequency**2 * (setpoint - position) - 2 * SERVO_DAMPING * frequency * velocity
            velocity = velocity + acceleration * dt
            position = position + velocity * dt
        else:
            position = setpoint.copy()
        if k % 4 == 3:
            out.append(position.copy())
    return np.array(out)


class CatchIK:
    """Weighted damped least squares over the five arm joints on a private MuJoCo copy of the scene: the mouth point
    on the target (m), and the jaw axis (gripper x) on its goal, `AXIS_WEIGHT` m per unit of dot-product error:
    across the object's axis and motion for `mouth`, along the motion for `paddle`. A weak `FACING_WEIGHT` term
    prefers fingers pointing back along the motion (`mouth`) or across the object (`paddle`). Five joints meet the
    first five terms where reachable, so the weak term only breaks ties."""

    AXIS_WEIGHT = 0.08
    FACING_WEIGHT = 0.01

    def __init__(self, task: So101Reactive):
        self.sim = make_sim("mujoco", task.scene, 1, "cpu")
        self.model = self.sim.model
        self.data = mujoco.MjData(self.model)
        self.qpos_adr = self.sim._qpos_adr
        self.dof_adr = self.sim._qvel_adr[:5]
        self.frame = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, GRIPPER_FRAME)
        chain = []
        body = self.frame
        while body > 0:
            chain.append(body)
            body = self.model.body_parentid[body]
        self.chain = chain[::-1]  # base to gripper frame
        gripper_bodies = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, b) for b in GRIPPER_BODIES]
        self.jaw_geoms = [
            g
            for g in range(self.model.ngeom)
            if self.model.geom_bodyid[g] in gripper_bodies
            and (self.model.geom_contype[g] or self.model.geom_conaffinity[g])
        ]
        limits = self.sim.joint_limits().numpy().astype(float)
        self.lower, self.upper = limits[:5, 0], limits[:5, 1]
        self.mouth = Mouth(self.sim, self.frame)
        self.jacp = np.zeros((3, self.model.nv))
        self.jacr = np.zeros((3, self.model.nv))

    def frame_pose(self, joints: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        self.data.qpos[self.qpos_adr[:5]] = joints[:5]
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)
        return self.data.xpos[self.frame].copy(), self.data.xmat[self.frame].reshape(3, 3).copy()

    def solve(self, point, jaw_goal, facing_goal, mouth, seeds, iterations=30):
        """Arm joints [5] and errors (position m, jaw axis deg, facing deg) for the mouth point on `point`, the jaw
        axis on +-`jaw_goal` and the fingers toward `facing_goal`."""
        best = None
        for seed in seeds:
            q = seed.copy()
            for _ in range(iterations):
                origin, rotation = self.frame_pose(q)
                world_mouth = origin + rotation @ mouth
                jaw = rotation[:, 0]
                facing = rotation[:, 2]
                sign = 1.0 if jaw @ jaw_goal >= 0 else -1.0
                residual = np.r_[
                    world_mouth - point,
                    self.AXIS_WEIGHT * (jaw - sign * jaw_goal),
                    self.FACING_WEIGHT * (facing - facing_goal),
                ]
                mujoco.mj_jac(self.model, self.data, self.jacp, self.jacr, world_mouth, self.frame)
                turn = self.jacr[:, self.dof_adr].T  # [5, 3] each joint's angular velocity
                jacobian = np.vstack(
                    [
                        self.jacp[:, self.dof_adr],
                        self.AXIS_WEIGHT * np.cross(turn, jaw).T,
                        self.FACING_WEIGHT * np.cross(turn, facing).T,
                    ]
                )
                step = np.linalg.solve(jacobian.T @ jacobian + 1e-4 * np.eye(5), -jacobian.T @ residual)
                q = np.clip(q + np.clip(step, -0.4, 0.4), self.lower, self.upper)
            origin, rotation = self.frame_pose(q)
            position_error = float(np.linalg.norm(origin + rotation @ mouth - point))
            axis_error = math.degrees(math.acos(min(1.0, abs(float(rotation[:, 0] @ jaw_goal)))))
            facing_error = math.degrees(math.acos(float(np.clip(rotation[:, 2] @ facing_goal, -1, 1))))
            cost = position_error + self.AXIS_WEIGHT * math.radians(axis_error)
            if best is None or cost < best[0] - 1e-4:
                best = (cost, q, position_error, axis_error, facing_error)
        return best[1:]

    def arm_points(self, joints: np.ndarray, samples: int = 4) -> np.ndarray:
        """Points along the arm's links (between consecutive body origins, shoulder onward) and the centres of the
        jaws' collision geoms, at `joints` [6]."""
        self.data.qpos[self.qpos_adr[5]] = joints[5]
        self.frame_pose(joints)
        bodies = self.data.xpos[self.chain[1:]]
        points = [
            bodies[k] + s * (bodies[k + 1] - bodies[k])
            for k in range(len(bodies) - 1)
            for s in np.linspace(0, 1, samples)
        ]
        return np.vstack([np.array(points), self.data.geom_xpos[self.jaw_geoms]])

    def plan(
        self,
        starts: Starts,
        fall_tilt: np.ndarray,
        i: int,
        grip: str,
        tilt_deg: float,
        height: float,
        seeds: list[np.ndarray],
        servo: ServoModel,
        shift: float = 0.0,
    ) -> Catch:
        """The catch pose for env `i` at the intercept (`tilt_deg`, `height`), with `grip`; `shift` m further down
        the fall path. `fall_tilt` is its predicted tilt every millisecond."""
        tilt = math.radians(tilt_deg)
        base_centre, axis, motion = object_frame(starts, i, tilt)
        point = base_centre + height * 2 * starts.half_height[i] * axis
        if grip == "mouth":
            opening, mouth, fits = self.mouth.mouth_fit(starts.half_side[i], starts.half_depth[i])
            jaw_goal = np.cross(axis, motion)
            facing_goal = -motion
        else:
            opening, fits = PADDLE_OPENING, True
            mouth = self.mouth.paddle_point(starts.half_depth[i])
            jaw_goal = motion
            facing_goal = np.cross(axis, motion)  # fingers across the object, either way
        q, position_error, axis_error, facing_error = self.solve(
            point + shift * motion, jaw_goal, facing_goal, mouth, seeds
        )
        if grip == "paddle":
            facing_error = min(facing_error, 180.0 - facing_error)
        joints = np.r_[q, opening]
        passed = np.flatnonzero(fall_tilt >= tilt)
        intercept_time = passed[0] * 0.001 if len(passed) else math.inf
        arrival_time, knock = self._predict(starts, fall_tilt, i, joints, point, mouth, intercept_time, servo)
        return Catch(
            grip,
            tilt_deg,
            height,
            joints,
            point,
            mouth,
            position_error,
            axis_error,
            facing_error,
            fits,
            intercept_time,
            arrival_time,
            knock,
        )

    def _predict(self, starts, fall_tilt, i, joints, point, mouth, intercept_time, servo) -> tuple[float, bool]:
        """When the servo model brings the mouth point within ARRIVED of `point`, and whether the arm sweeps
        through the predicted object before the intercept."""
        steps = 50
        path = servo_paths(starts.joints[i], joints, steps, servo)
        arrival = math.inf
        knock = False
        reach = max(starts.half_depth[i], starts.half_side[i]) + ARM_RADIUS + KNOCK_MARGIN
        length = 2 * starts.half_height[i]
        for k in range(steps):
            t = (k + 1) * CONTROL_DT
            origin, rotation = self.frame_pose(path[k])
            if math.isinf(arrival) and np.linalg.norm(origin + rotation @ mouth - point) < ARRIVED:
                arrival = t + servo.arrival_bias
            if not knock and t < intercept_time - 0.06:
                tilt = fall_tilt[min(int(t / 0.001), len(fall_tilt) - 1)]
                base_centre, axis, _ = object_frame(starts, i, tilt)
                points = self.arm_points(path[k])
                along = np.clip((points - base_centre) @ axis, 0.0, length)
                distance = np.linalg.norm(points - base_centre - along[:, None] * axis, axis=1)
                knock = bool((distance < reach).any())
        return arrival, knock


_worker: dict = {}


def _init_worker(task_kwargs: dict, episodes: int, seed: int, servo_speedup: float, servo: ServoModel) -> None:
    env = tip_env(task_kwargs, episodes, seed, servo_speedup)
    starts = read_starts(env)
    _worker["ik"] = CatchIK(env.task)
    env.close()
    _worker["starts"] = starts
    _worker["fall"] = predict_fall(starts)
    _worker["servo"] = servo


def _plan_start(job: tuple[int, list[tuple]]) -> tuple[int, dict]:
    """Every requested plan for one start: keys (kind, grip, tilt, height) with kind "catch" or "pre"."""
    i, keys = job
    ik: CatchIK = _worker["ik"]
    starts: Starts = _worker["starts"]
    fall_tilt = _worker["fall"].tilt[i]
    start = starts.joints[i, :5]
    flipped = start.copy()
    flipped[4] += -math.pi if flipped[4] > 0 else math.pi
    out = {}
    previous: dict[str, np.ndarray] = {}
    for key in keys:
        kind, grip, tilt, height = key
        base_centre, axis, _ = object_frame(starts, i, math.radians(tilt))
        target = base_centre + height * 2 * starts.half_height[i] * axis
        toward = start.copy()
        toward[0] = math.atan2(target[1], target[0])
        seeds = [start, flipped, toward] + ([previous[grip]] if grip in previous else [])
        shift = PRE_OFFSET if kind == "pre" else 0.0
        catch = ik.plan(starts, fall_tilt, i, grip, tilt, height, seeds, _worker["servo"], shift)
        previous[grip] = catch.joints[:5]
        out[key] = catch
    return i, out


def choose(catches: list[Catch]) -> Catch:
    """`plan`'s choice for one start: among reachable intercepts the servo model says the arm reaches before the
    object and without sweeping through it, the one with the most time to spare (up to 0.1 s), then the fingers
    best placed to stop it; else the reachable one with the most time; else the closest."""
    reachable = [c for c in catches if c.reachable]
    good = [c for c in reachable if c.margin > 0.0 and not c.knock]
    if good:
        return max(good, key=lambda c: min(c.margin, 0.1) - 0.001 * c.facing_error_deg)
    if reachable:
        return max(reachable, key=lambda c: c.margin - 0.2 * c.knock)
    return min(catches, key=lambda c: c.position_error)


def plan_all(task_kwargs, episodes, seed, servo_speedup, servo, keys, workers) -> dict:
    """Plans for every start and key: {key: [Catch per start]}, plus "plan": `choose`'s pick per start."""
    jobs = [(i, keys) for i in range(episodes)]
    results: dict[int, dict] = {}
    with ProcessPoolExecutor(
        workers, initializer=_init_worker, initargs=(task_kwargs, episodes, seed, servo_speedup, servo)
    ) as pool:
        for i, out in pool.map(_plan_start, jobs, chunksize=4):
            results[i] = out
    plans = {key: [results[i][key] for i in range(episodes)] for key in keys}
    candidates = [k for k in keys if k[0] == "catch" and k[2] in PLAN_TILTS_DEG and k[3] in PLAN_HEIGHTS]
    plans["plan"] = [choose([results[i][k] for k in candidates]) for i in range(episodes)]
    return plans


# --- running a variant ---------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Variant:
    approach: str  # "direct", "pre", "stream" or "plan"
    close: str  # "near", "touch" or "cradle"
    grip: str = "mouth"
    tilt_deg: float = math.nan
    height: float = math.nan

    @property
    def name(self) -> str:
        if self.approach == "plan":
            return f"plan/{self.close}"
        return f"{self.approach}/{self.grip}/{self.close} {self.tilt_deg:.0f}d {self.height:.1f}h"


@dataclass
class Record:
    """Each env's first episode under one variant."""

    success: np.ndarray
    object_up: np.ndarray  # object at rest and up at the end, whatever the arm did
    fell: np.ndarray
    in_mouth: np.ndarray  # the object's axis came within its half-width + 1 cm of the mouth point
    first_touch_by_gripper: np.ndarray
    arrival: np.ndarray  # s until the mouth point is within ARRIVED of its catch point; nan if never
    intercept_time: np.ndarray  # s until the object actually passes the intercept tilt; nan if never
    first_touch: np.ndarray  # s of the robot's first contact with the object
    first_touch_tilt: np.ndarray  # deg
    closed_at: np.ndarray  # s the close command went out
    tilt: np.ndarray  # [n, steps] deg after each step, nan once the first episode has ended
    plans: list[Catch] = field(default_factory=list)

    @property
    def final_tilt(self) -> np.ndarray:
        """Each env's last recorded tilt (deg), one step before its episode ended."""
        seen = ~np.isnan(self.tilt)
        last = seen.shape[1] - 1 - np.argmax(seen[:, ::-1], axis=1)
        return np.where(seen.any(1), self.tilt[np.arange(len(self.tilt)), last], np.nan)

    @property
    def caught(self) -> np.ndarray:
        """Success with the object still standing or leaning (not lying on the table)."""
        return self.success & (self.final_tilt < LYING_TILT_DEG)


class Contacts:
    """Which robot bodies touch each env's object, read from MuJoCo's contact list."""

    def __init__(self, sim, shape: np.ndarray):
        model = sim.model
        self.sim = sim
        self.robot = sim._robot_body
        self.gripper = np.zeros(model.nbody, bool)
        self.gripper[[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, b) for b in GRIPPER_BODIES]] = True
        self.geom_body = model.geom_bodyid
        bodies = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, b) for b in BODIES]
        self.object_body = np.array([bodies[s] for s in shape])

    def read(self, i: int) -> tuple[bool, bool]:
        """(the robot touches the object, the gripper does) in env `i`."""
        data = self.sim.datas[i]
        n = data.ncon
        if n == 0:
            return False, False
        first = self.geom_body[data.contact.geom1[:n]]
        second = self.geom_body[data.contact.geom2[:n]]
        target = self.object_body[i]
        other = np.where(first == target, second, np.where(second == target, first, -1))
        other = other[other >= 0]
        return bool(self.robot[other].any()), bool(self.gripper[other].any())


def variant_plans(variant: Variant, plans: dict) -> list[Catch]:
    if variant.approach == "plan":
        return plans["plan"]
    return plans[("catch", variant.grip, variant.tilt_deg, variant.height)]


def run_variant(
    task_kwargs: dict,
    episodes: int,
    seed: int,
    servo_speedup: float,
    variant: Variant | None,
    plans: dict,
    render_ids: list[int] | None = None,
) -> tuple[Record, dict[int, list[np.ndarray]]]:
    """Step every env through its first episode under `variant` (None: the arm held at its start)."""
    env = tip_env(task_kwargs, episodes, seed, servo_speedup)
    task, sim = env.task, env.sim
    starts = read_starts(env)
    fall = predict_fall(starts)
    n = episodes
    steps = task.max_episode_steps
    catch_plans = variant_plans(variant, plans) if variant else []
    hold = starts.joints.copy()
    catch_joints = np.stack([c.joints for c in catch_plans]) if catch_plans else hold
    wait_joints = catch_joints
    switch_time = np.zeros(n)
    intercept = np.radians([c.tilt_deg for c in catch_plans]) if catch_plans else np.full(n, math.pi)
    stream_tilts = np.array([])
    stream_joints: list[np.ndarray] = []
    if variant is not None and variant.approach == "pre":
        wait_joints = np.stack([c.joints for c in plans[("pre", variant.grip, variant.tilt_deg, variant.height)]])
        switch_time = np.nan_to_num(fall.time_to(intercept), nan=0.5) - PRE_LEAD
    if variant is not None and variant.approach == "stream":
        tilts = [t for t in STREAM_TILTS_DEG if t < variant.tilt_deg]
        stream_joints = [
            np.stack([c.joints for c in plans[("catch", variant.grip, t, variant.height)]]) for t in tilts
        ] + [catch_joints]
        stream_tilts = np.radians([*tilts, variant.tilt_deg])
    catch_points = np.stack([c.point for c in catch_plans]) if catch_plans else np.zeros((n, 3))
    mouths = np.stack([c.mouth for c in catch_plans]) if catch_plans else np.zeros((n, 3))
    contacts = Contacts(sim, starts.shape)
    reach = np.maximum(starts.half_depth, starts.half_side) + 0.01

    record = Record(
        *(np.zeros(n, bool) for _ in range(5)),
        *(np.full(n, np.nan) for _ in range(5)),
        np.full((n, steps), np.nan),
        plans=catch_plans,
    )
    done = np.zeros(n, bool)
    closing = np.zeros(n, bool)
    frames: dict[int, list[np.ndarray]] = {i: [] for i in render_ids or []}
    for step in range(steps):
        t = step * CONTROL_DT
        if variant is not None and variant.approach == "stream":
            aim = fall.tilt_at(t + STREAM_LEAD)
            index = np.searchsorted(stream_tilts, aim).clip(max=len(stream_tilts) - 1)
            joints = np.stack([stream_joints[index[i]][i] for i in range(n)])
        else:
            joints = np.where((t >= switch_time)[:, None], catch_joints, wait_joints)
        joints = joints.copy()
        joints[closing, 5] = GRIPPER_CLOSED
        live = [i for i in frames if not done[i]]
        if live:
            for i, image in zip(live, env.render("front", torch.tensor(live), width=320, height=240).numpy()):
                frames[i].append(image)
        result = env.step(sim.action_of(torch.tensor(joints, dtype=torch.float32)))
        t_after = (step + 1) * CONTROL_DT
        episode = result.info.get("episode")
        ended = set()
        for k, i in enumerate((result.terminated | result.truncated).nonzero().squeeze(-1).tolist()):
            if not done[i]:
                record.success[i] = bool(episode["success"][k])
                record.object_up[i] = bool(episode["object_rest"][k])
                record.fell[i] = bool(episode["fell"][k])
                done[i] = True
                ended.add(i)
        state = task.object_state(sim).numpy().astype(float)
        axis = body_z_axis(torch.tensor(state[:, 3:7])).numpy()
        tilt = np.arccos(axis[:, 2].clip(-1, 1))
        origin = sim.frame_pos(GRIPPER_FRAME).numpy().astype(float)
        rotation = sim.frame_rot(GRIPPER_FRAME).numpy().astype(float)
        mouth_world = origin + np.einsum("nij,nj->ni", rotation, mouths)
        for i in range(n):
            if done[i] and i not in ended:
                continue
            # The step that ended an episode has already reset its env: its state is the next episode's.
            if i in ended:
                continue
            record.tilt[i, step] = math.degrees(tilt[i])
            if np.isnan(record.intercept_time[i]) and tilt[i] >= intercept[i]:
                record.intercept_time[i] = t_after
            robot_touch, gripper_touch = contacts.read(i)
            if robot_touch and np.isnan(record.first_touch[i]):
                record.first_touch[i] = t_after
                record.first_touch_by_gripper[i] = gripper_touch
                record.first_touch_tilt[i] = math.degrees(tilt[i])
            if variant is None:
                continue
            if np.isnan(record.arrival[i]) and np.linalg.norm(mouth_world[i] - catch_points[i]) < ARRIVED:
                record.arrival[i] = t_after
            offset = mouth_world[i] - state[i, :3]
            off_axis = np.linalg.norm(offset - (offset @ axis[i]) * axis[i])
            near = off_axis < reach[i] and abs(offset @ axis[i]) < starts.half_height[i]
            record.in_mouth[i] |= near
            if not closing[i] and ((variant.close == "near" and near) or (variant.close == "touch" and gripper_touch)):
                closing[i] = True
                record.closed_at[i] = t_after
        if done.all():
            break
    env.close()
    return record, frames


# --- reporting -----------------------------------------------------------------------------------------------------
def failure_mode(record: Record, i: int) -> str:
    if record.success[i]:
        return "caught" if record.caught[i] else "success lying down"
    if record.object_up[i]:
        return "caught, arm not still or touching more"
    if not record.fell[i]:
        return "up, not at rest"
    plan = record.plans[i]
    if not plan.reachable:
        return "IK unreachable"
    arrived = record.arrival[i]
    touched = record.first_touch[i]
    reached = record.intercept_time[i]
    if not np.isnan(touched) and (np.isnan(arrived) or touched < arrived) and not record.in_mouth[i]:
        return "knocked on the way"
    if np.isnan(arrived) or (not np.isnan(reached) and arrived > reached):
        return "arrived late"
    if np.isnan(touched):
        return "missed (never touched)"
    if record.in_mouth[i]:
        return "in the jaws, slipped out"
    return "touched, not held"


def direction_class(starts: Starts) -> np.ndarray:
    """Fall direction relative to the arm: toward its base, away, or sideways (within 45 deg)."""
    to_base = -starts.pivot / np.linalg.norm(starts.pivot, axis=1, keepdims=True)
    cosine = (starts.heading * to_base).sum(1)
    limit = math.cos(math.radians(45))
    return np.where(cosine > limit, "toward", np.where(cosine < -limit, "away", "sideways"))


def save_strip(frames: list[np.ndarray], title: str, path: Path, times: tuple[float, ...]) -> None:
    picks = sorted({min(round(t / CONTROL_DT), len(frames) - 1) for t in times} | {len(frames) - 1})
    tiles = []
    for index in picks:
        image = Image.fromarray(frames[index])
        draw = ImageDraw.Draw(image)
        draw.text((4, 4), title, fill=(255, 255, 255))
        draw.text((4, 16), f"t={index * CONTROL_DT:.2f}s", fill=(255, 255, 255))
        tiles.append(np.asarray(image))
    Image.fromarray(np.concatenate(tiles, 1)).save(path)


def table(title: str, groups: dict[str, np.ndarray], columns: dict[str, np.ndarray]) -> None:
    print(f"\n{title:20s} {'starts':>7s}" + "".join(f" {name:>14s}" for name in columns))
    for name, mask in groups.items():
        if mask.any():
            print(
                f"  {name:18s} {int(mask.sum()):7d}"
                + "".join(f" {values[mask].mean():14.0%}" for values in columns.values())
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--recipe", default="so101_reactive_ppo_v3")
    parser.add_argument("--episodes", type=int, default=384)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--servo-speedup", type=float, default=1.0)
    parser.add_argument(
        "--level", choices=("stock", "fast3", "ideal"), help="tip-ceiling actuators (ceiling/levels.py)"
    )
    parser.add_argument("--arrival-bias", type=float, help="s added to the servo model's arrival (default per level)")
    parser.add_argument("--quick", action="store_true", help="only `plan` and direct intercepts at 30 and 45 deg")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--out", type=Path, default=Path("runs/reactive/tip_expert"))
    parser.add_argument("--render", type=int, default=4, help="successes and failures each to render (0: none)")
    args = parser.parse_args()
    task_kwargs = dict(RECIPES[args.recipe].task_kwargs)
    began = time.time()
    n = args.episodes
    speedup = args.servo_speedup
    servo = ServoModel(response_scale=speedup)
    if args.level:
        if speedup != 1.0:
            parser.error("--level sets the actuators; leave --servo-speedup at 1")
        sys.path.insert(0, str(Path(__file__).resolve().parent / "ceiling"))
        from levels import ARRIVAL_BIAS as LEVEL_ARRIVAL_BIAS
        from levels import SERVO_MODEL, task_kwargs_for

        task_kwargs = task_kwargs_for(args.level, task_kwargs)
        servo = ServoModel(
            response_scale=SERVO_MODEL[args.level]["response_scale"],
            max_speed=SERVO_MODEL[args.level]["max_speed"],
            arrival_bias=LEVEL_ARRIVAL_BIAS[args.level],
        )
    if args.arrival_bias is not None:
        servo = dataclasses.replace(servo, arrival_bias=args.arrival_bias)
    print(
        f"{n} tipping starts, seed {args.seed}, {args.recipe}'s settings, servo response x{speedup:g},"
        f" actuators {task_kwargs.get('actuators', 'recipe')}; servo model {servo}"
    )

    # 1. The untouched fall against the prediction (the arm held at its start; starts it touches are left out).
    held, _ = run_variant(task_kwargs, n, args.seed, speedup, None, {})
    env = tip_env(task_kwargs, n, args.seed, speedup)
    starts = read_starts(env)
    env.close()
    fall = predict_fall(starts)
    untouched = np.isnan(held.first_touch)
    print(
        f"held arm: {held.success.mean():.1%} success ({held.caught.mean():.1%} standing or leaning, the rest lying),"
        f" {held.fell.mean():.1%} fall, touches {1 - untouched.mean():.0%}"
    )
    print("\nfall prediction (pivot model) against the simulated fall, untouched starts:")
    print(f"  {'tilt':>5s} {'sim median (s)':>15s} {'model median (s)':>17s}   model - sim median [10-90%] (s)")
    for mark in FALL_MARKS_DEG:
        passed = np.nan_to_num(held.tilt, nan=-1.0) >= mark
        sim_time = np.where(passed.any(1) & untouched, (passed.argmax(1) + 1) * CONTROL_DT, np.nan)
        model_time = fall.time_to(math.radians(mark))
        ok = ~np.isnan(sim_time) & ~np.isnan(model_time)
        error = model_time[ok] - sim_time[ok]
        print(
            f"  {mark:4.0f}d {np.median(sim_time[ok]):15.2f} {np.median(model_time[ok]):17.2f}"
            f"   {np.median(error):+.3f} [{np.quantile(error, 0.1):+.3f}, {np.quantile(error, 0.9):+.3f}] (n={int(ok.sum())})"
        )

    # 2. Plans.
    grid_tilts = (30.0, 45.0) if args.quick else (20.0, 30.0, 40.0, 50.0)
    grid_heights = (0.6,) if args.quick else (0.4, 0.6, 0.8)
    keys = [("catch", g, t, h) for g in GRIPS for t in PLAN_TILTS_DEG for h in PLAN_HEIGHTS]
    if not args.quick:
        keys += [("pre", g, t, h) for g in GRIPS for t in grid_tilts for h in grid_heights]
        keys += [("catch", g, t, h) for g in GRIPS for t in STREAM_TILTS_DEG for h in grid_heights]
    keys += [("catch", g, t, h) for g in GRIPS for t in grid_tilts for h in grid_heights]
    keys = list(dict.fromkeys(keys))
    plans = plan_all(task_kwargs, n, args.seed, speedup, servo, keys, args.workers)
    print(f"\nIK and servo-model predictions, {len(keys)} plans per start ({time.time() - began:.0f} s):")
    print(
        f"  {'grip':6s} {'tilt':>5s} {'height':>6s} {'pos err med/90% (cm)':>21s} {'jaw err med/90% (deg)':>22s}"
        f" {'facing med':>10s} {'reachable':>9s} {'+ in time':>9s} {'+ no knock':>10s}"
    )
    for grip in GRIPS:
        for tilt in grid_tilts:
            for height in grid_heights:
                group = plans[("catch", grip, tilt, height)]
                position = np.array([c.position_error for c in group]) * 100
                axis = np.array([c.axis_error_deg for c in group])
                facing = np.array([c.facing_error_deg for c in group])
                reachable = np.array([c.reachable for c in group])
                in_time = reachable & np.array([c.margin > 0 for c in group])
                clear = in_time & ~np.array([c.knock for c in group])
                print(
                    f"  {grip:6s} {tilt:4.0f}d {height:6.1f} {np.median(position):10.1f} / {np.quantile(position, 0.9):4.1f}"
                    f" {np.median(axis):12.0f} / {np.quantile(axis, 0.9):3.0f} {np.median(facing):10.0f}"
                    f" {reachable.mean():9.0%} {in_time.mean():9.0%} {clear.mean():10.0%}"
                )
    fits = np.array([c.fits for c in plans[("catch", "mouth", grid_tilts[0], grid_heights[0])]])
    print(f"  mouth: the jaws' opening clears the object in {fits.mean():.0%} of starts")
    chosen = plans["plan"]
    good = np.array([c.reachable and c.margin > 0 and not c.knock for c in chosen])
    print(
        f"  plan: a reachable, in-time, clear intercept exists for {good.mean():.0%} of starts; chosen grips"
        f" {sum(c.grip == 'mouth' for c in chosen)} mouth / {sum(c.grip == 'paddle' for c in chosen)} paddle,"
        f" tilt median {np.median([c.tilt_deg for c in chosen]):.0f} deg, height median"
        f" {np.median([c.height for c in chosen]):.1f}"
    )

    # 3. Variants.
    variants = [Variant("plan", close) for close in CLOSE_MODES]
    variants += [
        Variant("direct", close, grip, tilt, height)
        for grip in GRIPS
        for tilt in grid_tilts
        for height in grid_heights
        for close in CLOSE_MODES
    ]
    if not args.quick:
        variants += [
            Variant(approach, "near", grip, tilt, height)
            for approach in ("pre", "stream")
            for grip in GRIPS
            for tilt in grid_tilts
            for height in grid_heights
        ]
    records: dict[Variant, Record] = {}
    print(
        f"\n{'variant':34s} {'caught':>7s} {'success':>8s} {'up':>6s} {'arrived in time':>16s} {'in jaws':>8s}"
        f" {'touched':>8s}"
    )
    for variant in variants:
        record, _ = run_variant(task_kwargs, n, args.seed, speedup, variant, plans)
        records[variant] = record
        reached = np.where(np.isnan(record.intercept_time), np.inf, record.intercept_time)
        in_time = record.arrival <= reached
        print(
            f"{variant.name:34s} {record.caught.mean():7.1%} {record.success.mean():8.1%} {record.object_up.mean():6.1%} {in_time.mean():16.0%}"
            f" {record.in_mouth.mean():8.0%} {(~np.isnan(record.first_touch)).mean():8.0%}  [{time.time() - began:.0f} s]",
            flush=True,
        )

    # 4. Summaries.
    caught = np.zeros(n, bool)
    families: dict[str, np.ndarray] = {}
    for variant, record in records.items():
        caught |= record.caught
        family = "plan" if variant.approach == "plan" else f"{variant.approach}/{variant.grip}"
        families.setdefault(family, np.zeros(n, bool))
        families[family] |= record.caught
        closes = f"close: {variant.close}"
        families.setdefault(closes, np.zeros(n, bool))
        families[closes] |= record.caught
    best_variant = max(records, key=lambda v: records[v].caught.mean())
    best = records[best_variant]
    plan_best = max((v for v in records if v.approach == "plan"), key=lambda v: records[v].caught.mean())
    print(f"\nany variant catches {caught.mean():.1%}; no variant {1 - caught.mean():.1%}")
    print(f"best single variant: {best_variant.name} at {best.caught.mean():.1%}")
    print("(caught: task success with the object standing or leaning, final tilt < 70 deg)")
    for family, success in families.items():
        print(f"  any {family:22s} {success.mean():6.1%}")

    height = 2 * starts.half_height
    width = 2 * np.maximum(starts.half_depth, starts.half_side)
    direction = direction_class(starts)
    columns = {
        "held arm": held.caught,
        plan_best.name: records[plan_best].caught,
        "best variant": best.caught,
        "any variant": caught,
    }
    bands = ((0.12, 0.24), (0.24, 0.36), (0.36, 0.48), (0.48, 0.61))
    table(
        "object height",
        {f"{lo * 100:.0f}-{hi * 100:.0f} cm": (height >= lo) & (height < hi) for lo, hi in bands},
        columns,
    )
    widths = ((0.02, 0.04), (0.04, 0.06), (0.06, 0.081))
    table(
        "object width",
        {f"{lo * 100:.0f}-{hi * 100:.0f} cm": (width >= lo) & (width < hi) for lo, hi in widths},
        columns,
    )
    table("shape", {"cylinder": starts.shape != BOX, "box": starts.shape == BOX}, columns)
    table("fall direction", {name: direction == name for name in ("toward", "sideways", "away")}, columns)

    print("\narrival (measured) against the object reaching the intercept tilt (measured), direct mouth catches:")
    for tilt in grid_tilts:
        record = records[Variant("direct", "near", "mouth", tilt, grid_heights[len(grid_heights) // 2])]
        arrived = ~np.isnan(record.arrival)
        reached = ~np.isnan(record.intercept_time)
        both = arrived & reached
        slack = record.intercept_time[both] - record.arrival[both]
        print(
            f"  {tilt:.0f} deg: arrives in {arrived.mean():.0%} (median {np.nanmedian(record.arrival):.2f} s); object"
            f" reaches it at median {np.nanmedian(record.intercept_time):.2f} s; arrival before it in"
            f" {(slack >= 0).sum() / n:.0%} of starts"
        )
    chosen_record = records[plan_best]
    predicted = np.array([c.arrival_time for c in chosen])
    measured = chosen_record.arrival
    ok = np.isfinite(predicted) & ~np.isnan(measured)
    if ok.any():
        print(
            f"  plan: servo-model arrival minus measured, median {np.median(predicted[ok] - measured[ok]):+.2f} s"
            f" [10-90%: {np.quantile(predicted[ok] - measured[ok], 0.1):+.2f}, {np.quantile(predicted[ok] - measured[ok], 0.9):+.2f}]"
        )

    good_plan = np.array([c.reachable and c.margin > 0 and not c.knock for c in chosen])
    in_time_plan = np.array([c.reachable and c.margin > 0 for c in chosen])
    for label, mask in (
        ("reachable, in time and clear", good_plan),
        ("reachable and in time, path through the object", in_time_plan & ~good_plan),
        ("reachable, late", np.array([c.reachable for c in chosen]) & ~in_time_plan),
        ("unreachable", ~np.array([c.reachable for c in chosen])),
    ):
        if mask.any():
            modes = [failure_mode(records[plan_best], i) for i in np.flatnonzero(mask)]
            counts = sorted(((modes.count(m) / len(modes), m) for m in set(modes)), reverse=True)
            print(
                f"  {plan_best.name}, plan predicted {label} ({mask.mean():.0%} of starts): caught"
                f" {records[plan_best].caught[mask].mean():.0%}; "
                + ", ".join(f"{m} {share:.0%}" for share, m in counts)
            )

    # Why the starts no variant catches fail: the best any planned intercept (every grip, tilt and height) offers.
    candidates = [k for k in keys if k[0] == "catch" and k[2] in PLAN_TILTS_DEG and k[3] in PLAN_HEIGHTS]
    any_reachable = np.array([any(plans[k][i].reachable for k in candidates) for i in range(n)])
    any_in_time = np.array(
        [any(plans[k][i].reachable and plans[k][i].margin > 0 for k in candidates) for i in range(n)]
    )
    any_clear = np.array(
        [
            any(plans[k][i].reachable and plans[k][i].margin > 0 and not plans[k][i].knock for k in candidates)
            for i in range(n)
        ]
    )
    missed = ~caught
    classes = {
        "no reachable intercept": ~any_reachable,
        "reachable, none in time": any_reachable & ~any_in_time,
        "in time, every path sweeps through the object": any_in_time & ~any_clear,
        "a clear, in-time intercept exists": any_clear,
    }
    print(f"\nstarts no variant catches ({missed.mean():.0%}), by the best of {len(candidates)} planned intercepts:")
    for label, mask in classes.items():
        by_direction = ", ".join(
            f"{name} {(mask & missed & (direction == name)).sum()}/{(direction == name).sum()}"
            for name in ("toward", "sideways", "away")
            if (direction == name).any()
        )
        print(f"  {label:48s} {(mask & missed).mean():6.1%} of starts ({by_direction})")
    for label, mask in classes.items():
        print(
            f"  {label:48s} {mask.mean():6.1%} of all starts, caught by some variant {caught[mask].mean() if mask.any() else 0:.0%}"
        )
    clear_missed = np.flatnonzero(any_clear & missed)
    if len(clear_missed):
        modes = [failure_mode(records[plan_best], i) for i in clear_missed]
        counts = sorted(((modes.count(m) / len(modes), m) for m in set(modes)), reverse=True)
        print(
            "  of those with a clear intercept, "
            + plan_best.name
            + ": "
            + ", ".join(f"{m} {share:.0%}" for share, m in counts)
        )

    print("\nfailure modes (share of starts):")
    shown = [plan_best, best_variant]
    shown += [
        v
        for v in variants
        if v.approach == "direct" and v.close == "near" and v.height == grid_heights[len(grid_heights) // 2]
    ]
    for variant in dict.fromkeys(shown):
        modes = [failure_mode(records[variant], i) for i in range(n)]
        counts = sorted(((modes.count(m) / n, m) for m in set(modes)), reverse=True)
        print(f"  {variant.name}: " + ", ".join(f"{m} {share:.0%}" for share, m in counts))

    # 5. Pictures: `plan`'s best close mode, some successes and failures.
    if args.render:
        args.out.mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(0)
        record = records[plan_best]
        wins = rng.permutation(np.flatnonzero(record.caught))[: args.render]
        losses = rng.permutation(np.flatnonzero(~record.caught))[: args.render]
        picks = [int(i) for i in [*wins, *losses]]
        _, frames = run_variant(task_kwargs, n, args.seed, speedup, plan_best, plans, picks)
        suffix = f"_{args.level}" if args.level else "" if speedup == 1.0 else f"_servo{speedup:g}x"
        video = []
        for i in picks:
            catch = record.plans[i]
            shape = "box" if starts.shape[i] == BOX else "cylinder"
            title = (
                f"#{i} {failure_mode(record, i)}; {shape} {height[i] * 100:.0f}x{width[i] * 100:.0f} cm, falls"
                f" {direction[i]}; {catch.grip} at {catch.tilt_deg:.0f} deg, {catch.height:.1f}h"
            )
            slug = "success" if record.caught[i] else "failure"
            save_strip(
                frames[i], title, args.out / f"{slug}_env{i}{suffix}.png", (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.2)
            )
            for image in frames[i][:100]:
                tile = Image.fromarray(image)
                ImageDraw.Draw(tile).text((4, 4), title, fill=(255, 255, 255))
                video.append(np.asarray(tile))
        imageio.mimsave(args.out / f"tip_expert{suffix}.mp4", video, fps=25, macro_block_size=1)
        print(f"\nwrote film strips and tip_expert{suffix}.mp4 (half speed, first 2 s of each) to {args.out}")
    print(f"done in {time.time() - began:.0f} s")


if __name__ == "__main__":
    main()
