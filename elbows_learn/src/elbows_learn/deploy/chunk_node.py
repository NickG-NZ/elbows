"""Run a joint-position action-chunk policy on the robot's host, through robotd.

A model module describes itself with a `ChunkPolicy` (joints, cameras, request format, client) and
calls `main`. Run with --setup and --task; default is observation/inference only. --execute requires
a verified joint mapping and explicit confirmation. Never enables robotd. GPU inference runs
separately; this process exclusively uses elbows_rt for I/O.
"""

from __future__ import annotations

import argparse
import logging
import time
import tomllib
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from itertools import pairwise
from pathlib import Path
from typing import Any, TypeVar, cast

import numpy as np
from elbows_sim.core.actuators import PositionServo
from elbows_sim.core.setpoint import SetpointProfile
from elbows_sim.formats.actuators import load_actuators

from elbows_learn.deploy.diagnostics import policy_diagnostics
from elbows_learn.deploy.joints import JointOrder
from elbows_rt import MAX_WAYPOINTS, ImageFrame, ImageSubscriber, JointState, Node, Plan

T = TypeVar("T")


def clock_ns() -> int:
    """Read the monotonic clock shared with robotd."""
    return time.clock_gettime_ns(time.CLOCK_MONOTONIC)


@dataclass
class JointMapping:
    """model = radians * scale + offset, per joint in model order, so each joint (a gripper too) has its own units."""

    scale: np.ndarray
    offset: np.ndarray
    robot_joints: list[str]
    model_joints: list[str]
    # Model-space (low, high) to clip measured state to, by joint name: a hand-moved gripper, say,
    # can travel beyond the range the model was trained on.
    state_bounds: dict[str, tuple[float, float]] = field(default_factory=dict)
    order: JointOrder = field(init=False, repr=False)

    def __post_init__(self) -> None:
        """Validate coordinates and resolve model joint names into robotd order."""
        self.order = JointOrder(self.model_joints, self.robot_joints)
        self.scale = np.asarray(self.scale, dtype=np.float64)
        self.offset = np.asarray(self.offset, dtype=np.float64)
        count = len(self.model_joints)
        if (
            self.scale.shape != (count,)
            or self.offset.shape != (count,)
            or not np.isfinite(self.scale).all()
            or not np.isfinite(self.offset).all()
            or np.any(self.scale == 0)
        ):
            raise ValueError(f"joint mapping needs {count} finite nonzero scales and {count} finite offsets")

    def to_model(self, radians: np.ndarray) -> np.ndarray:
        """Select robot state in model joint order and convert its coordinates."""
        if radians.shape != (len(self.robot_joints),) or not np.isfinite(radians).all():
            raise ValueError("expected finite measured positions in robotd joint order")
        state = (self.order.to_policy(radians) * self.scale + self.offset).astype(np.float32)
        for joint, (low, high) in self.state_bounds.items():
            index = self.model_joints.index(joint)
            state[index] = np.clip(state[index], low, high)
        return state

    def to_robot(self, actions: np.ndarray, commanded: np.ndarray) -> np.ndarray:
        """Convert a model chunk to robotd order; copy commands for unmapped joints."""
        if actions.ndim != 2 or actions.shape[1] != len(self.model_joints) or not np.isfinite(actions).all():
            raise ValueError("invalid model action chunk")
        if commanded.shape != (len(self.robot_joints),) or not np.isfinite(commanded).all():
            raise ValueError("expected finite commanded positions in robotd joint order")
        return self.order.to_robot((actions - self.offset) / self.scale, commanded).astype(np.float32)


@dataclass(frozen=True)
class ChunkPolicy:
    """What the node needs to know about one model: its joints, cameras, wire request and client."""

    # Its table in the rig's setup, [policies.<name>]; also names the node "<name>-policy".
    name: str
    # Prefixes terminal messages.
    label: str
    # The model's joints, in its state/action order (not necessarily robotd's).
    joints: list[str]
    # The camera slots it takes; [policies.<name>.cameras] maps each to a robotd camera.
    cameras: frozenset[str]
    # Default control rate (Hz) its actions are spaced at; [policies.<name>] frequency overrides it.
    frequency: float
    # Connect to its server: (url, timeout) -> client with steps, infer, request, close.
    connect: Callable[[str, float], Any]
    # One wire request: (state, frames by slot, model-space state, policy config, task, frequency).
    request: Callable[[JointState, dict[str, ImageFrame], np.ndarray, dict, str, float], dict]
    # Model-space clip ranges for measured state, by joint name (see JointMapping).
    state_bounds: dict[str, tuple[float, float]] = field(default_factory=dict)

    observations_type: type[HistoryObservations] | None = None

    def mapping(self, scale: Any, offset: Any, robot_joints: list[str]) -> JointMapping:
        return JointMapping(scale, offset, robot_joints, self.joints, self.state_bounds)


def require_fresh(stamps: list[int], now: int, max_age_ns: int, max_skew_ns: int) -> None:
    """Reject stale, future or excessively skewed observation timestamps."""
    if not stamps or any(stamp <= 0 or stamp > now or now - stamp > max_age_ns for stamp in stamps):
        raise ValueError("missing, future, or stale observation; no plan published")
    if max(stamps) - min(stamps) > max_skew_ns:
        raise ValueError("camera/state timestamp skew exceeds configured limit")


def require_stationary(observed: JointState, current: JointState, *, require_hold: bool) -> None:
    """Reject stop-start predictions if the arm moved over two degrees during inference."""
    if require_hold and current.mode != "hold":
        raise ValueError("robot left Hold during stop-start inference")
    drift = np.abs(np.asarray(current.q_meas) - np.asarray(observed.q_meas))
    if not np.isfinite(drift).all() or np.any(drift > np.deg2rad(2)):
        raise ValueError("robot moved during stop-start inference; discard prediction")


def remaining_actions(actions: np.ndarray, obs_stamp_ns: int, t0_ns: int, dt_ns: int) -> np.ndarray:
    """Drop the actions whose time passed during inference.

    Action k is meant for obs_stamp + (k + 1) * dt. A plan starting at t0 puts the current command at
    waypoint 0, then continues with the action meant for about t0 + dt.
    """
    if t0_ns < obs_stamp_ns:
        raise ValueError("plan cannot start before its observation")
    elapsed_steps = round((t0_ns - obs_stamp_ns) / dt_ns)
    return actions[elapsed_steps:]


def plan_position(t0_ns: int, dt_ns: int, waypoints: np.ndarray, t_ns: int) -> np.ndarray:
    """Where a plan commands the joints at time t: linear between waypoints, held past its ends."""
    index = float(np.clip((t_ns - t0_ns) / dt_ns, 0, len(waypoints) - 1))
    low = int(np.floor(index))
    high = min(low + 1, len(waypoints) - 1)
    return waypoints[low] + (index - low) * (waypoints[high] - waypoints[low])


def crossfade(
    previous: tuple[int, int, np.ndarray] | None, t0_ns: int, dt_ns: int, targets: np.ndarray, steps: int
) -> np.ndarray:
    """Ease from the previous plan onto new targets over their first `steps` waypoints.

    `targets[k]` is for t0 + (k + 1) * dt. Each blended target mixes where the previous plan
    (t0, dt, waypoints) commands the joints at that time with the new target, shifting linearly
    to the new one, so a replan continues the old motion before following the new chunk.
    """
    if previous is None or steps <= 0:
        return targets
    blended = targets.copy()
    for k in range(min(steps, len(targets))):
        weight = (k + 1) / (steps + 1)
        old = plan_position(*previous, t0_ns + (k + 1) * dt_ns)
        blended[k] = (1 - weight) * old + weight * targets[k]
    return blended


def constrain_actions(
    actions: np.ndarray,
    commanded: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    max_step: float,
    ramp_steps: int = 1,
) -> np.ndarray:
    """Start at the bounded current command and limit each subsequent step toward its bounded target."""
    if actions.ndim != 2 or actions.shape[1:] != commanded.shape or not len(actions) or not np.isfinite(actions).all():
        raise ValueError("invalid action chunk")
    if not np.isfinite(commanded).all():
        raise ValueError("nonfinite commanded position")
    waypoints = np.empty((len(actions) + 1, len(commanded)), dtype=np.float32)
    waypoints[0] = np.clip(commanded, lower, upper)
    for k, target in enumerate(np.clip(actions, lower, upper), 1):
        previous = waypoints[k - 1]
        step = max_step * min(k, len(actions) + 1 - k, ramp_steps) / ramp_steps
        waypoints[k] = np.clip(target, previous - step, previous + step)
    return waypoints


def load_response_filter(path: Path, joints: list[str]) -> SetpointProfile:
    servos = load_actuators(path, joints)
    frequencies, damping = [], []
    for joint in joints:
        servo = servos[joint]
        if not isinstance(servo, PositionServo):
            raise TypeError(f"{joint} requires a position servo for command filtering")
        frequencies.append(servo.response_frequency)
        damping.append(servo.response_damping)
    parameters = np.array([frequencies, damping])
    if not np.isfinite(parameters).all() or np.any(parameters <= 0):
        raise ValueError("command filtering requires positive finite servo frequencies and damping ratios")
    zeros = np.zeros(len(joints))
    return SetpointProfile(1, zeros, zeros, parameters[0], parameters[1])


def filter_chunk(profile: SetpointProfile, waypoints: np.ndarray, dt: float) -> np.ndarray:
    """Start at rest in Hold, tracking the bounded plan with the fitted servo response."""
    profile.reset([0], waypoints[:1])
    filtered = np.empty_like(waypoints[1:])
    # Follow robotd's linear interpolation with integration steps of at most 5 ms.
    steps = int(np.ceil(dt / 0.005))
    for i, (start, end) in enumerate(pairwise(waypoints)):
        for tick in range(1, steps + 1):
            position = profile.step_response(start + (end - start) * (tick / steps), dt / steps)
        filtered[i] = position[0]
    return filtered


class Observations:
    def __init__(self, node: Node, cameras: dict[str, str]) -> None:
        """Subscribe to robot state and cameras, caching updates for inference."""
        self.states = node.subscriber("state")
        self.cameras = {
            slot: cast(ImageSubscriber, node.subscriber(f"camera/{device}")) for slot, device in cameras.items()
        }
        self.frames: dict[str, ImageFrame] = {}
        self.state: JointState | None = None

    def poll(self) -> None:
        """Read available updates without waiting."""
        state = self.states.latest()
        if state is not None:
            self.state = state
        for slot, camera in self.cameras.items():
            frame = camera.latest()
            if frame is not None:
                self.frames[slot] = frame

    def current_state(self) -> JointState:
        """Return the cached robot state or fail if none has arrived."""
        if self.state is None:
            raise ValueError("waiting for robot state")
        return self.state

    def snapshot(self, max_age_ns: int, max_skew_ns: int) -> tuple[JointState, dict[str, ImageFrame], int]:
        """Return a complete, fresh observation and its oldest timestamp."""
        self.poll()
        if self.state is None or self.frames.keys() != self.cameras.keys():
            raise ValueError("waiting for robot state and both camera topics")
        stamps = [self.state.stamp_ns, *(f.stamp_ns for f in self.frames.values())]
        require_fresh(stamps, clock_ns(), max_age_ns, max_skew_ns)
        return self.state, dict(self.frames), min(stamps)


class HistoryObservations(Observations):
    """A chunk policy that uses earlier samples can build a request from its observation buffer."""

    def make_request(self, mapping: JointMapping, frames: dict[str, ImageFrame], task: str, frequency: float) -> dict:
        raise NotImplementedError

    def executed_request(
        self, seq: int, mapping: JointMapping, task: str, frequency: float, max_skew_ns: int
    ) -> tuple[dict, JointState, dict[str, ImageFrame], int]:
        """Build conditioning from telemetry for a completed stop-start plan."""
        raise NotImplementedError


def wait_without_motion(future: Future[T], observations: Observations, logger: logging.Logger, phase: str) -> T:
    """Wait for startup work with progress reports and no plan publisher."""
    started = time.monotonic()
    next_report = started + 5
    while not future.done():
        observations.poll()
        now = time.monotonic()
        if now >= next_report:
            logger.info(
                "%s: %.0f s elapsed; no motion commands",
                phase,
                now - started,
                extra={"fields": {"event": "startup_progress", "phase": phase, "elapsed_s": now - started}},
            )
            next_report = now + 5
        time.sleep(0.005)
    return future.result()


# Continuous mode needs the actions_per_chunk cap to outlast inference with room to spare, or chunks
# arrive with nothing left to play.
HORIZON_MARGIN = 1.5
# Consecutive fully elapsed chunks before a run stops instead of idling in Hold.
MAX_ELAPSED_CHUNKS = 3


def require_chunk_horizon(actions_per_chunk: int | None, frequency: float, inference_age_s: float) -> None:
    """Refuse a continuous-mode cap that measured inference would leave (nearly) empty."""
    if actions_per_chunk is None:
        return
    horizon_s = actions_per_chunk / frequency
    if horizon_s < HORIZON_MARGIN * inference_age_s:
        needed = int(np.ceil(round(HORIZON_MARGIN * inference_age_s * frequency, 6)))
        raise ValueError(
            f"actions_per_chunk = {actions_per_chunk} covers {horizon_s:.2f} s at {frequency:g} Hz, but warm "
            f"inference took {inference_age_s:.2f} s, so chunks would arrive (nearly) used up; "
            f"set actions_per_chunk to at least {needed} or use stop_start"
        )


def warm_up(
    client: Any,
    worker: ThreadPoolExecutor,
    observations: Observations,
    make_request: Callable[[JointState, dict[str, ImageFrame]], dict],
    max_age: float,
    max_skew: float,
    age_limit: float,
    logger: logging.Logger,
) -> float:
    """Discard a compilation inference, verify a second inference's latency, then reset history.

    Returns the warm inference's observation age on arrival, in seconds.
    """
    for attempt in (1, 2):
        state, frames, stamp = observations.snapshot(int(max_age * 1e9), int(max_skew * 1e9))
        request = make_request(state, frames)
        logger.info(
            "Warm-up %d/2: %s; output will be discarded, no motion commands",
            attempt,
            "loading/compiling" if attempt == 1 else "checking warm latency",
            extra={"fields": {"event": "warmup_started", "attempt": attempt}},
        )
        started = time.monotonic()
        wait_without_motion(worker.submit(client.infer, request), observations, logger, f"Warm-up {attempt}/2")
        elapsed = time.monotonic() - started
        logger.info(
            "Warm-up %d/2 completed in %.2f s; output discarded",
            attempt,
            elapsed,
            extra={"fields": {"event": "warmup_completed", "attempt": attempt, "elapsed_s": elapsed}},
        )
        warm_age_s = (clock_ns() - stamp) / 1e9
        if attempt == 2 and warm_age_s > age_limit:
            raise ValueError("warm inference exceeds prediction-age limit; execution is not ready")
    response = wait_without_motion(
        worker.submit(client.request, {"__reset__": True}), observations, logger, "Resetting warm-up history"
    )
    if response.get("__reset__") is not True:
        raise ValueError("server did not acknowledge warm-up history reset")
    logger.info(
        "WARM-UP COMPLETE: last inference %.2f s. No motion commands have been sent.",
        elapsed,
        extra={"fields": {"event": "warmup_ready", "warm_inference_s": elapsed}},
    )
    return warm_age_s


def load_setup(path: Path, policy: ChunkPolicy) -> tuple[dict, dict]:
    """Read policy settings and robotd limits from the same physical rig setup."""
    file = path / "setup.toml" if path.is_dir() else path
    setup = tomllib.loads(file.read_text())
    robot = setup["robotd"]
    config = setup.get("policies", {}).get(policy.name)
    if config is None:
        raise ValueError(
            f"{file} is missing [policies.{policy.name}]; see hardware/setups/example/setup.toml "
            "for camera and joint-mapping settings"
        )
    order = [robot["joints"].index(joint) for joint in policy.joints]
    plan = robot.get("plan", {})
    bounds = {}
    for source, destination, default in (("q_min", "lower", -np.pi), ("q_max", "upper", np.pi)):
        values = np.asarray(plan.get(source, [default] * len(robot["joints"])), dtype=float)
        if values.shape != (len(robot["joints"]),):
            raise ValueError(f"robotd.plan.{source} must match robotd.joints")
        bounds[destination] = values[order]
    limits = {
        **bounds,
        "max_speed": robot.get("safety", {}).get("max_speed_rad_s", 1.0),
        "max_observation_age": min(0.45, plan.get("max_obs_age_ms", 500) / 1000 * 0.9),
        "max_prediction_age": plan.get("max_obs_age_ms", 500) / 1000 * 0.9,
        "max_observation_skew": config.get("max_observation_skew", 0.1),
    }
    return config, limits


def setup_robot_name(path: Path) -> str | None:
    """The robot's name from the setup's [robotd] table, if it gives one."""
    file = path / "setup.toml" if path.is_dir() else path
    return tomllib.loads(file.read_text()).get("robotd", {}).get("name")


def run(args: argparse.Namespace, policy: ChunkPolicy) -> None:
    """Run the policy node, recording predictions and optionally publishing plans."""
    node = Node(args.robot, f"{policy.name}-policy")
    with policy_diagnostics(node, f"{__name__}.{policy.name}", policy.label) as logger:
        logger.info(
            "Policy starting in %s mode",
            "execute" if args.execute else "dry-run",
            extra={"fields": {"event": "policy_starting", "execute": args.execute}},
        )
        reason = "completed"
        try:
            _run(args, policy, node, logger)
        except KeyboardInterrupt:
            reason = "interrupted"
            logger.info("Policy interrupted", extra={"fields": {"event": "policy_interrupted"}})
            raise
        except Exception as error:
            reason = "error"
            # Transport exceptions can include URLs or server-provided text. Do not copy those
            # into diagnostics; the operation-specific events identify the failing stage.
            logger.error(
                "Policy failed (%s)",
                type(error).__name__,
                extra={"fields": {"event": "policy_failed", "error_type": type(error).__name__}},
            )
            raise
        finally:
            logger.info("Policy stopped (%s)", reason, extra={"fields": {"event": "policy_stopped", "reason": reason}})


def _run(args: argparse.Namespace, policy: ChunkPolicy, node: Node, logger: logging.Logger) -> None:
    """Run data collection and inference; diagnostics remain on the node's creating thread."""
    config, limits = load_setup(args.setup, policy)
    if args.execute and config["mapping"].get("verified") is not True:
        raise ValueError("verify the joint/gripper mapping on this rig before setting mapping.verified = true")
    cameras = config["cameras"]
    if set(cameras) != policy.cameras or len(set(cameras.values())) != len(policy.cameras):
        raise ValueError(f"configure distinct camera devices for exactly {sorted(policy.cameras)}")
    joint_count = len(policy.joints)
    lower, upper = (np.asarray(limits[key], dtype=float) for key in ("lower", "upper"))
    if (
        lower.shape != (joint_count,)
        or upper.shape != (joint_count,)
        or not np.isfinite([lower, upper]).all()
        or np.any(lower >= upper)
    ):
        raise ValueError(f"configure {joint_count} finite joint bounds with lower < upper")
    frequency = float(config.get("frequency", policy.frequency))
    max_speed = float(limits.get("max_speed", 0.5))
    speed_scale = float(config.get("speed_scale", 1.0))
    if not 0 < speed_scale <= 1:
        raise ValueError("speed_scale must be in (0, 1]")
    target_speed = float(config.get("target_speed_rad_s", max_speed * speed_scale))
    if not np.isfinite(target_speed) or target_speed <= 0:
        raise ValueError("target_speed_rad_s must be positive and finite")
    max_speed = min(max_speed * speed_scale, target_speed)
    max_age = float(limits.get("max_observation_age", 0.45))
    max_skew = float(limits.get("max_observation_skew", 0.1))
    stop_start = config.get("execution_mode", "continuous") == "stop_start"
    if config.get("execution_mode", "continuous") not in ("continuous", "stop_start"):
        raise ValueError("execution_mode must be continuous or stop_start")
    ramp_steps = config.get("ramp_steps", 1)
    if type(ramp_steps) is not int or ramp_steps < 1 or (ramp_steps > 1 and not stop_start):
        raise ValueError("ramp_steps must be a positive integer and requires stop_start when greater than one")
    if args.chunks is not None and (args.chunks < 1 or not stop_start):
        raise ValueError("--chunks requires stop_start mode and a positive count")
    # A prediction may be as old as robotd's plan-age limit allows. In continuous mode the actions
    # whose time passed during inference are skipped, so an old prediction plays only its remainder.
    prediction_age_limit = float(limits.get("max_prediction_age", max_age))
    settle_seconds = float(config.get("settle_seconds", 0.5))
    if not np.isfinite(settle_seconds) or settle_seconds < 0:
        raise ValueError("settle_seconds must be finite and nonnegative")
    # Play at most the chunk's first N actions (counted from its start, so in continuous mode the
    # actions that elapsed during inference count too); None plays the whole chunk.
    actions_per_chunk = config.get("actions_per_chunk")
    if actions_per_chunk is not None and (not isinstance(actions_per_chunk, int) or actions_per_chunk < 1):
        raise ValueError("actions_per_chunk must be a positive integer")
    # Continuous mode: ease each new plan off the previous one over this many waypoints (0: switch at once).
    blend_steps = config.get("blend_steps", 0)
    if not isinstance(blend_steps, int) or blend_steps < 0 or (blend_steps and stop_start):
        raise ValueError("blend_steps must be a nonnegative integer, and applies to continuous mode only")
    if not all(np.isfinite(v) and v > 0 for v in (frequency, max_speed, max_age, max_skew, args.duration)):
        raise ValueError("rates, time limits, and duration must be finite and positive")
    dt_ns = round(1e9 / frequency)
    if not 1 <= dt_ns <= 2**32 - 1:
        raise ValueError("frequency exceeds plan timing range")
    logger.info("Reading robot description", extra={"fields": {"event": "robot_describe"}})
    description = node.call("describe")
    mapping = policy.mapping(config["mapping"]["scale"], config["mapping"]["offset"], description["joints"])

    response_filter = None
    if filter_path := config.get("actuator_response_filter"):
        if not stop_start:
            raise ValueError("actuator_response_filter requires stop_start execution")
        setup_dir = args.setup if args.setup.is_dir() else args.setup.parent
        response_filter = load_response_filter(setup_dir / filter_path, description["joints"])

    def make_request(state: JointState, frames: dict[str, ImageFrame]) -> dict:
        """Pack one observation, using the same input shapes for warm-up and execution."""
        if isinstance(observations, HistoryObservations):
            return observations.make_request(mapping, frames, args.task, frequency)
        return policy.request(state, frames, mapping.to_model(state.q_meas), config, args.task, frequency)

    # Limits are configured for the policy joints; untouched joints retain their commands.
    lower_by_name, upper_by_name = dict(zip(policy.joints, lower)), dict(zip(policy.joints, upper))
    lower = np.array([lower_by_name.get(name, -np.inf) for name in description["joints"]])
    upper = np.array([upper_by_name.get(name, np.inf) for name in description["joints"]])
    missing = set(cameras.values()) - set(description["cameras"])
    if missing:
        raise ValueError(f"robotd is not publishing cameras {sorted(missing)}; add them to robotd.devices")
    prediction_run_id = time.time_ns()
    predictions = node.publisher("policy_prediction")
    logger.info(
        "Configured %.3g Hz plans with a %.3g s observation-age limit",
        frequency,
        max_age,
        extra={
            "fields": {
                "event": "policy_configured",
                "prediction_run_id": prediction_run_id,
                "model_joints": policy.joints,
                "robot_joints": description["joints"],
                "camera_slots": sorted(cameras),
                "mapping_scale": mapping.scale.tolist(),
                "mapping_offset": mapping.offset.tolist(),
                "task": args.task,
                "frequency_hz": frequency,
                "max_observation_age_s": max_age,
                "max_observation_skew_s": max_skew,
                "cameras": cameras,
                "execute": args.execute,
            }
        },
    )
    # One worker owns the WebSocket; all rt-node ports stay on this main thread.
    with ThreadPoolExecutor(max_workers=1) as worker:
        observations = (policy.observations_type or Observations)(node, cameras)
        logger.info("Waiting for fresh state and camera frames", extra={"fields": {"event": "observations_waiting"}})
        deadline = time.monotonic() + 5
        while True:
            try:
                observations.snapshot(int(max_age * 1e9), int(max_skew * 1e9))
                break
            except ValueError:
                if time.monotonic() > deadline:
                    logger.error(
                        "Fresh state/camera startup timed out", extra={"fields": {"event": "observations_timeout"}}
                    )
                    raise
                time.sleep(0.01)
        logger.info(
            "Connecting to policy server (timeout %.0f s; cold startup may take several minutes)",
            args.server_timeout,
            extra={"fields": {"event": "server_connecting"}},
        )
        client = wait_without_motion(
            worker.submit(policy.connect, args.server, args.server_timeout),
            observations,
            logger,
            "Connecting to server",
        )
        publisher = None
        try:
            if client.steps + 1 > MAX_WAYPOINTS:
                raise ValueError("server chunk exceeds runtime plan capacity")
            logger.info(
                "Policy server connected: %d steps (inference not yet warmed)",
                client.steps,
                extra={"fields": {"event": "server_ready", "action_steps": client.steps}},
            )
            if args.execute:
                warm_age_s = warm_up(
                    client,
                    worker,
                    observations,
                    make_request,
                    max_age,
                    max_skew,
                    prediction_age_limit,
                    logger,
                )
                if not stop_start:
                    require_chunk_horizon(actions_per_chunk, frequency, warm_age_s)
                observations.poll()
                if observations.current_state().mode != "hold":
                    raise ValueError("robotd must already be enabled and holding before execution")
                logger.info("Waiting for execution confirmation", extra={"fields": {"event": "execution_confirmation"}})
                input(
                    "Warm-up complete. Press Enter to take NEW observations and execute "
                    "(motion follows inference; Ctrl-C cancels): "
                )
                state, _, _ = observations.snapshot(int(max_age * 1e9), int(max_skew * 1e9))
                if state.mode != "hold":
                    raise ValueError("robotd must still be in Hold after confirmation")
                publisher = node.publisher("plan")
            end = time.monotonic() + args.duration
            seq = time.time_ns()
            used_frame_stamps: dict[str, int] = {}
            prediction_seq = 0
            known_rejections = observations.current_state().plans_rejected
            pending_plan: tuple[int, int] | None = None
            prior_plan_seq = observations.current_state().plan_seq
            settling_reported = False
            completed_chunks = 0
            completed_plan_seq: int | None = None
            elapsed_chunks = 0  # consecutive predictions with nothing left to play
            previous_plan: tuple[int, int, np.ndarray] | None = None  # (t0, dt, waypoints) for blending
            while time.monotonic() < end:
                try:
                    state, frames, obs_stamp = observations.snapshot(int(max_age * 1e9), int(max_skew * 1e9))
                except ValueError:
                    logger.error(
                        "Observation freshness check failed", extra={"fields": {"event": "observations_invalid"}}
                    )
                    raise
                if publisher and state.plans_rejected != known_rejections:
                    if (
                        pending_plan is None
                        or state.mode != "hold"
                        or state.plan_seq != prior_plan_seq
                        or state.plans_rejected != known_rejections + 1
                    ):
                        raise ValueError(f"unexpected plan rejection while robotd is {state.mode}; stopping")
                    logger.warning(
                        "Robotd rejected plan %d and stayed in Hold; requesting a new prediction",
                        pending_plan[0],
                        extra={"fields": {"event": "plan_rejected", "plan_seq": pending_plan[0]}},
                    )
                    known_rejections = state.plans_rejected
                    pending_plan = None
                    completed_plan_seq = None
                    completed_chunks -= 1
                    # Both camera frames for the retry must postdate this rejection.
                    used_frame_stamps = dict.fromkeys(frames, state.stamp_ns)
                    continue
                if publisher and state.mode not in ("hold", "running"):
                    logger.error(
                        "Robotd stopped accepting plans",
                        extra={"fields": {"event": "robot_stopped", "mode": state.mode}},
                    )
                    raise ValueError(f"robotd is {state.mode}; stopping")

                if stop_start:
                    if pending_plan is not None:
                        pending_seq, finished_ns = pending_plan
                        if clock_ns() < finished_ns or state.stamp_ns < finished_ns:
                            time.sleep(0.005)
                            continue
                        if publisher and (state.plan_seq != pending_seq or state.mode != "hold"):
                            raise ValueError("stop-start plan did not finish in Hold")
                        if args.chunks is not None and completed_chunks >= args.chunks:
                            logger.info(
                                "Completed %d chunk(s); stopping in Hold",
                                completed_chunks,
                                extra={"fields": {"event": "chunk_limit_reached", "chunks": completed_chunks}},
                            )
                            return
                        settled_ns = finished_ns + round(settle_seconds * 1e9)
                        if not settling_reported:
                            logger.info(
                                "Chunk finished; allowing %.2f s to settle before the next observation",
                                settle_seconds,
                                extra={"fields": {"event": "settling", "settle_seconds": settle_seconds}},
                            )
                            settling_reported = True
                        # Use state and camera samples taken after the settling pause.
                        if state.stamp_ns < settled_ns or any(
                            frame.stamp_ns <= settled_ns for frame in frames.values()
                        ):
                            time.sleep(0.005)
                            continue
                        if publisher:
                            completed_plan_seq = pending_seq
                        pending_plan = None
                    if publisher and state.mode != "hold":
                        raise ValueError("stop-start inference requires robotd in Hold")

                # Replan as fast as inference allows, but never resend a camera frame already used.
                if any(frame.stamp_ns <= used_frame_stamps.get(slot, 0) for slot, frame in frames.items()):
                    time.sleep(0.002)
                    continue
                input_state = state
                if completed_plan_seq is not None and isinstance(observations, HistoryObservations):
                    request, input_state, frames, obs_stamp = observations.executed_request(
                        completed_plan_seq, mapping, args.task, frequency, int(max_skew * 1e9)
                    )
                    if (clock_ns() - obs_stamp) / 1e9 > prediction_age_limit:
                        raise ValueError("executed history already exceeds the prediction age limit")
                else:
                    request = make_request(state, frames)
                used_frame_stamps = {slot: frame.stamp_ns for slot, frame in frames.items()}
                prediction_seq += 1
                if publisher:
                    logger.info(
                        "Computing chunk %d from fresh observations; motion may follow within %.1f s",
                        prediction_seq,
                        prediction_age_limit,
                        extra={"fields": {"event": "inference_started", "prediction_seq": prediction_seq}},
                    )
                inference_started_ns = clock_ns()
                future = worker.submit(client.infer, request)
                while not future.done():
                    if publisher and (clock_ns() - obs_stamp) / 1e9 > prediction_age_limit:
                        logger.error(
                            "Motion cancelled: inference exceeded %.1f s; no automatic retry",
                            prediction_age_limit,
                            extra={"fields": {"event": "execution_timeout", "prediction_seq": prediction_seq}},
                        )
                        raise ValueError("inference exceeded execution deadline; restart and confirm again")
                    observations.poll()
                    latest = observations.current_state()
                    if stop_start:
                        require_stationary(state, latest, require_hold=publisher is not None)
                    if publisher and (
                        latest.mode not in ("hold", "running") or clock_ns() - latest.stamp_ns > int(max_age * 1e9)
                    ):
                        logger.error(
                            "Robot state became unavailable or stopped during inference",
                            extra={
                                "fields": {
                                    "event": "robot_unavailable",
                                    "prediction_seq": prediction_seq,
                                    "mode": latest.mode,
                                }
                            },
                        )
                        raise ValueError("robot state became unavailable or stopped during inference")
                    if time.monotonic() >= end:
                        logger.info(
                            "Duration reached while inference was pending",
                            extra={
                                "fields": {
                                    "event": "inference_abandoned",
                                    "prediction_seq": prediction_seq,
                                    "reason": "duration",
                                }
                            },
                        )
                        return
                    time.sleep(0.005)
                observations.poll()
                current = observations.current_state()
                try:
                    raw_actions = future.result()
                except Exception as error:
                    logger.error(
                        "Inference failed (%s)",
                        type(error).__name__,
                        extra={
                            "fields": {
                                "event": "inference_failed",
                                "prediction_seq": prediction_seq,
                                "error_type": type(error).__name__,
                            }
                        },
                    )
                    raise

                prediction = {
                    "run_id": prediction_run_id,
                    "prediction_seq": prediction_seq,
                    "obs_stamp_ns": obs_stamp,
                    "received_ns": clock_ns(),
                    "dt_ns": dt_ns,
                    "actions": raw_actions.tolist(),
                    "context": {
                        "state_stamp_ns": input_state.stamp_ns,
                        "q_meas": input_state.q_meas.tolist(),
                        "q_cmd": input_state.q_cmd.tolist(),
                        "camera_stamps": used_frame_stamps.copy(),
                        "outcome": "invalid",
                    },
                }
                try:
                    actions = mapping.to_robot(raw_actions, current.q_cmd)
                    prediction["context"]["robot_targets"] = actions.tolist()

                    # validate that inference wasn't too slow
                    now = clock_ns()
                    age = (now - obs_stamp) / 1e9
                    prediction_fields = {
                        "prediction_seq": prediction_seq,
                        "obs_stamp_ns": obs_stamp,
                        "state_stamp_ns": input_state.stamp_ns,
                        "camera_stamps": used_frame_stamps.copy(),
                        "inference_ms": (now - inference_started_ns) / 1e6,
                        "observation_age_s": age,
                        "max_observation_age_s": prediction_age_limit,
                        "action_steps": len(actions),
                    }
                    server_seconds = getattr(client, "server_seconds", None)
                    if isinstance(server_seconds, (int, float)) and np.isfinite(server_seconds):
                        prediction_fields["server_seconds"] = server_seconds
                    server_timing_ms = getattr(client, "server_timing_ms", None)
                    if server_timing_ms:
                        prediction_fields["server_timing_ms"] = server_timing_ms
                    cot_text = getattr(client, "cot_text", None)
                    if cot_text:
                        prediction["context"]["cot_text"] = cot_text
                    logger.info(
                        "Inference completed in %.1f ms; observation age %.3f s",
                        prediction_fields["inference_ms"],
                        age,
                        extra={"fields": {"event": "inference_completed", **prediction_fields}},
                    )
                    if age > prediction_age_limit:
                        prediction["context"]["outcome"] = "stale"
                        if publisher:
                            raise ValueError("prediction arrived too late; restart and confirm again")
                        logger.warning(
                            "Dropped stale prediction (%.3f s)",
                            age,
                            extra={"fields": {"event": "prediction_dropped", "reason": "stale", **prediction_fields}},
                        )
                        continue
                    require_fresh([current.stamp_ns], now, int(max_age * 1e9), int(max_skew * 1e9))
                    if stop_start:
                        require_stationary(state, current, require_hold=publisher is not None)

                    if publisher and current.mode not in ("hold", "running"):
                        logger.error(
                            "Robotd stopped accepting plans",
                            extra={"fields": {"event": "robot_stopped", "mode": current.mode}},
                        )
                        raise ValueError(f"robotd is {current.mode}; stopping")
                    # The robot kept moving during inference, so start the chunk at its current time.
                    if actions_per_chunk is not None:
                        actions = actions[:actions_per_chunk]
                    if not stop_start:
                        actions = remaining_actions(actions, obs_stamp, current.stamp_ns, dt_ns)
                    if not len(actions):
                        elapsed_chunks += 1
                        prediction["context"]["outcome"] = "chunk_elapsed"
                        logger.warning(
                            "Dropped prediction: whole chunk elapsed (%.3f s)",
                            age,
                            extra={
                                "fields": {
                                    "event": "prediction_dropped",
                                    "reason": "chunk_elapsed",
                                    **prediction_fields,
                                }
                            },
                        )
                        if elapsed_chunks >= MAX_ELAPSED_CHUNKS:
                            raise ValueError(
                                f"{elapsed_chunks} chunks in a row arrived with no actions left to play: inference "
                                f"({age:.2f} s) outlasts actions_per_chunk or the chunk; increase "
                                "actions_per_chunk or use stop_start"
                            )
                        continue
                    try:
                        actions = crossfade(previous_plan, current.stamp_ns, dt_ns, actions, blend_steps)
                        waypoints = constrain_actions(
                            actions,
                            current.q_cmd,
                            lower,
                            upper,
                            max_speed / frequency,
                            ramp_steps,
                        )
                        if response_filter is not None:
                            waypoints[1:] = filter_chunk(response_filter, waypoints, dt_ns * 1e-9)
                    except ValueError as error:
                        logger.error(
                            "Prediction rejected: %s",
                            error,
                            extra={"fields": {"event": "prediction_invalid", "prediction_seq": prediction_seq}},
                        )
                        raise
                    elapsed_chunks = 0
                    seq += 1
                    # Start from the latest command, but never relabel the inference observation as fresh.
                    plan = Plan(seq, t0_ns=current.stamp_ns, obs_stamp_ns=obs_stamp, dt_ns=dt_ns, waypoints=waypoints)
                    if publisher:
                        publisher.publish(plan)
                    if not stop_start:
                        previous_plan = (plan.t0_ns, dt_ns, np.asarray(waypoints, dtype=np.float64))
                    if stop_start:
                        prior_plan_seq = current.plan_seq
                        pending_plan = (seq, plan.t0_ns + (len(waypoints) - 1) * dt_ns)
                        settling_reported = False
                        completed_chunks += 1
                    prediction["context"].update(
                        outcome="published" if publisher else "dry_run",
                        plan={
                            "seq": seq,
                            "t0_ns": plan.t0_ns,
                            "obs_stamp_ns": obs_stamp,
                            "dt_ns": dt_ns,
                            "waypoints": waypoints.tolist(),
                        },
                    )
                    logger.info(
                        "%s plan %d; observation age %.3f s",
                        "Published" if publisher else "Dry-run",
                        seq,
                        age,
                        extra={
                            "fields": {
                                "event": "plan_published" if publisher else "plan_dry_run",
                                "plan_seq": seq,
                                "prediction_seq": prediction_seq,
                                "obs_stamp_ns": obs_stamp,
                                "t0_ns": plan.t0_ns,
                                "waypoints": len(waypoints),
                                "observation_age_s": age,
                            }
                        },
                    )
                finally:
                    # Separate data stream: records discarded/dry-run outputs without commanding hardware.
                    predictions.publish(prediction)
        finally:
            try:
                if publisher is not None:
                    logger.info("Requesting hold on exit", extra={"fields": {"event": "hold_requested"}})
                    try:
                        reply = node.call("hold")
                    except Exception as error:
                        logger.error(
                            "Hold request failed (%s)",
                            type(error).__name__,
                            extra={"fields": {"event": "hold_failed", "error_type": type(error).__name__}},
                        )
                        raise
                    logger.log(
                        logging.INFO if reply["ok"] else logging.ERROR,
                        "Hold request %s",
                        "accepted" if reply["ok"] else "refused",
                        extra={"fields": {"event": "hold_result", "ok": reply["ok"]}},
                    )
            finally:
                try:
                    worker.submit(client.close).result()
                except Exception as error:
                    logger.error(
                        "Policy connection cleanup failed (%s)",
                        type(error).__name__,
                        extra={"fields": {"event": "server_close_failed", "error_type": type(error).__name__}},
                    )
                    raise


def main(policy: ChunkPolicy, description: str) -> None:
    """Parse command-line options and run the policy node."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--setup", type=Path, required=True, help="rig directory or its setup.toml")
    parser.add_argument("--server", required=True, help=f"{policy.label} ws:// or wss:// GPU server URL")
    parser.add_argument(
        "--server-timeout",
        type=float,
        default=600,
        help="connection and response timeout in seconds, including cold model load and compilation",
    )
    parser.add_argument("--robot", help="robot name; default: [robotd] name in the setup")
    parser.add_argument("--task", required=True)
    parser.add_argument("--execute", action="store_true", help="publish plans; default is dry-run")
    parser.add_argument("--duration", type=float, default=30)
    parser.add_argument("--chunks", type=int, help="stop after this many played chunks (stop_start mode only)")
    args = parser.parse_args()
    if not np.isfinite(args.server_timeout) or args.server_timeout <= 0:
        parser.error("--server-timeout must be finite and positive")
    if args.chunks is not None and args.chunks < 1:
        parser.error("--chunks must be positive")
    if args.robot is None:
        args.robot = setup_robot_name(args.setup)
        if args.robot is None:
            parser.error("set [robotd] name in the setup, or pass --robot")
    try:
        run(args, policy)
    except KeyboardInterrupt:
        pass  # run() has already emitted the interruption and shutdown diagnostics.
