"""G0.5 camera/state subscriber and plan publisher on the robot's host.

Run with --setup and --task; default is observation/inference only. --execute
requires a verified joint mapping and explicit confirmation. Never enables robotd.
GPU inference runs separately; this process exclusively uses elbows_rt for I/O.
"""

from __future__ import annotations

import argparse
import json
import time
import tomllib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import TextIO, cast

import numpy as np

from elbows_learn.deploy.g05_protocol import PolicyClient
from elbows_rt import MAX_WAYPOINTS, ImageFrame, ImageSubscriber, JointState, Node, Plan

# Joint ordering expected by the G0.5 SO-101 policy (not necessarily robotd order).
# Upstream _MOTOR_NAMES and state/action packing:
# https://github.com/OpenGalaxea/GalaxeaVLA/blob/89f2322b4ad016e192437adc1a2c253b05bab246/experiments/so100/so100_policy_client.py#L182-L186
JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]


def clock_ns() -> int:
    """Read the monotonic clock shared with robotd."""
    return time.clock_gettime_ns(time.CLOCK_MONOTONIC)


@dataclass
class JointMapping:
    """model = radians * scale + offset; includes gripper's independent units."""

    scale: np.ndarray
    offset: np.ndarray
    robot_joints: list[str]
    indices: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        """Validate coordinates and resolve model joint names into robotd order."""
        if len(set(self.robot_joints)) != len(self.robot_joints) or not set(JOINTS) <= set(self.robot_joints):
            raise ValueError("robot joints must be unique and contain every model joint")
        self.indices = np.array([self.robot_joints.index(name) for name in JOINTS])
        self.scale = np.asarray(self.scale, dtype=np.float64)
        self.offset = np.asarray(self.offset, dtype=np.float64)
        if (
            self.scale.shape != (6,)
            or self.offset.shape != (6,)
            or not np.isfinite(self.scale).all()
            or not np.isfinite(self.offset).all()
            or np.any(self.scale == 0)
        ):
            raise ValueError("joint mapping needs six finite nonzero scales and six finite offsets")

    def to_model(self, radians: np.ndarray) -> np.ndarray:
        """Select robot state in model joint order and convert its coordinates."""
        if radians.shape != (len(self.robot_joints),) or not np.isfinite(radians).all():
            raise ValueError("expected finite measured positions in robotd joint order")
        return (radians[self.indices] * self.scale + self.offset).astype(np.float32)

    def to_robot(self, actions: np.ndarray, commanded: np.ndarray) -> np.ndarray:
        """Convert a model chunk to robotd order; copy commands for unmapped joints."""
        if actions.ndim != 2 or actions.shape[1] != len(JOINTS) or not np.isfinite(actions).all():
            raise ValueError("invalid model action chunk")
        if commanded.shape != (len(self.robot_joints),) or not np.isfinite(commanded).all():
            raise ValueError("expected finite commanded positions in robotd joint order")
        targets = np.tile(commanded, (len(actions), 1)).astype(np.float32)
        targets[:, self.indices] = (actions - self.offset) / self.scale
        return targets


def require_fresh(stamps: list[int], now: int, max_age_ns: int, max_skew_ns: int) -> None:
    """Reject stale, future or excessively skewed observation timestamps."""
    if not stamps or any(stamp <= 0 or stamp > now or now - stamp > max_age_ns for stamp in stamps):
        raise ValueError("missing, future, or stale observation; no plan published")
    if max(stamps) - min(stamps) > max_skew_ns:
        raise ValueError("camera/state timestamp skew exceeds configured limit")


def remaining_actions(actions: np.ndarray, obs_stamp_ns: int, t0_ns: int, dt_ns: int) -> np.ndarray:
    """Drop the actions whose time passed during inference.

    Action k is meant for obs_stamp + (k + 1) * dt. A plan starting at t0 puts the current command at
    waypoint 0, then continues with the action meant for about t0 + dt.
    """
    if t0_ns < obs_stamp_ns:
        raise ValueError("plan cannot start before its observation")
    elapsed_steps = round((t0_ns - obs_stamp_ns) / dt_ns)
    return actions[elapsed_steps:]


def constrain_actions(
    actions: np.ndarray,
    commanded: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    max_step: float,
) -> np.ndarray:
    """Validate robot-order targets, limit step deltas, and prepend the current command."""
    if actions.ndim != 2 or actions.shape[1:] != commanded.shape or not len(actions) or not np.isfinite(actions).all():
        raise ValueError("invalid action chunk")
    if np.any(actions < lower) or np.any(actions > upper):
        raise ValueError("predicted action outside configured joint limits; check mapping")
    if not np.isfinite(commanded).all():
        raise ValueError("nonfinite commanded position")
    waypoints = np.tile(commanded, (len(actions) + 1, 1)).astype(np.float32)
    for k, target in enumerate(actions, 1):
        previous = waypoints[k - 1]
        waypoints[k] = np.clip(target, previous - max_step, previous + max_step)
    return waypoints


class Observations:
    def __init__(self, node: Node, cameras: dict[str, str], log: TextIO) -> None:
        """Subscribe to robot state and cameras, caching updates for inference."""
        self.states = node.subscriber("state")
        self.cameras = {
            slot: cast(ImageSubscriber, node.subscriber(f"camera/{device}")) for slot, device in cameras.items()
        }
        self.frames: dict[str, ImageFrame] = {}
        self.state: JointState | None = None
        self.log = log

    def poll(self) -> None:
        """Read available updates without waiting and log received joint state."""
        state = self.states.latest()
        if state is not None:
            self.state = state
            self.log.write(
                json.dumps(
                    {
                        "kind": "state",
                        "stamp_ns": state.stamp_ns,
                        "q_cmd": state.q_cmd.tolist(),
                        "q_meas": state.q_meas.tolist(),
                        "plan_seq": state.plan_seq,
                        "mode": state.mode,
                        "plans_rejected": state.plans_rejected,
                    }
                )
                + "\n"
            )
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


def load_setup(path: Path) -> tuple[dict, dict]:
    """Read policy settings and robotd limits from the same physical rig setup."""
    file = path / "setup.toml" if path.is_dir() else path
    setup = tomllib.loads(file.read_text())
    robot = setup["robotd"]
    config = setup["policies"]["g05"]
    order = [robot["joints"].index(joint) for joint in JOINTS]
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
        "max_observation_age": plan.get("max_obs_age_ms", 500) / 1000 * 0.9,
        "max_observation_skew": config.get("max_observation_skew", 0.1),
    }
    return config, limits


def run(args: argparse.Namespace) -> None:
    """Run the G0.5/SO-101 node, recording predictions and optionally publishing plans."""
    config, limits = load_setup(args.setup)
    if args.execute and config["mapping"].get("verified") is not True:
        raise ValueError("verify the joint/gripper mapping on this rig before setting mapping.verified = true")
    cameras = config["cameras"]
    if set(cameras) != {"exterior", "wrist_right"} or len(set(cameras.values())) != 2:
        raise ValueError("configure distinct exterior and wrist_right camera devices")
    lower, upper = (np.asarray(limits[key], dtype=float) for key in ("lower", "upper"))
    if lower.shape != (6,) or upper.shape != (6,) or not np.isfinite([lower, upper]).all() or np.any(lower >= upper):
        raise ValueError("configure six finite joint bounds with lower < upper")
    frequency = float(config.get("frequency", 15))
    max_speed = float(limits.get("max_speed", 0.5))
    max_age = float(limits.get("max_observation_age", 0.45))
    max_skew = float(limits.get("max_observation_skew", 0.1))
    if not all(np.isfinite(v) and v > 0 for v in (frequency, max_speed, max_age, max_skew, args.duration)):
        raise ValueError("rates, time limits, and duration must be finite and positive")
    dt_ns = round(1e9 / frequency)
    if not 1 <= dt_ns <= 2**32 - 1:
        raise ValueError("frequency exceeds plan timing range")
    node = Node(args.robot, "g05-policy")
    description = node.call("describe")
    mapping = JointMapping(
        **{key: config["mapping"][key] for key in ("scale", "offset")}, robot_joints=description["joints"]
    )
    # Limits are configured for the policy joints; untouched joints retain their commands.
    lower_by_name, upper_by_name = dict(zip(JOINTS, lower)), dict(zip(JOINTS, upper))
    lower = np.array([lower_by_name.get(name, -np.inf) for name in description["joints"]])
    upper = np.array([upper_by_name.get(name, np.inf) for name in description["joints"]])
    missing = set(cameras.values()) - set(description["cameras"])
    if missing:
        raise ValueError(f"robotd is not publishing cameras {sorted(missing)}; add them to robotd.devices")
    # One worker owns the WebSocket; all rt-node ports stay on this main thread.
    args.log.parent.mkdir(parents=True, exist_ok=True)
    with args.log.open("x") as log, ThreadPoolExecutor(max_workers=1) as worker:
        log.write(
            json.dumps(
                {
                    "kind": "configuration",
                    "task": args.task,
                    "robot": args.robot,
                    "execute": args.execute,
                    "config": config,
                }
            )
            + "\n"
        )
        observations = Observations(node, cameras, log)
        deadline = time.monotonic() + 5
        while True:
            try:
                observations.snapshot(int(max_age * 1e9), int(max_skew * 1e9))
                break
            except ValueError:
                if time.monotonic() > deadline:
                    raise
                time.sleep(0.01)
        client = worker.submit(PolicyClient, args.server).result()
        publisher = None
        try:
            if client.steps + 1 > MAX_WAYPOINTS:
                raise ValueError("server chunk exceeds runtime plan capacity")
            print(f"G0.5: {client.steps} steps at {frequency:g} Hz; cameras {cameras}; log {args.log}")
            if args.execute:
                if observations.current_state().mode != "hold":
                    raise ValueError("robotd must already be enabled and holding before execution")
                input("Press Enter to publish G0.5 plans to the robot (Ctrl-C cancels): ")
                publisher = node.publisher("plan")
            end = time.monotonic() + args.duration
            seq = time.time_ns()
            used_frame_stamps: dict[str, int] = {}
            initial_rejections = observations.current_state().plans_rejected
            while time.monotonic() < end:
                state, frames, obs_stamp = observations.snapshot(int(max_age * 1e9), int(max_skew * 1e9))
                if publisher and state.plans_rejected != initial_rejections:
                    raise ValueError("robotd rejected a plan; inspect status before retrying")
                if publisher and state.mode not in ("hold", "running"):
                    raise ValueError(f"robotd is {state.mode}; stopping")
                
                # Replan as fast as inference allows, but never resend a camera frame already used.
                if any(frame.stamp_ns <= used_frame_stamps.get(slot, 0) for slot, frame in frames.items()):
                    time.sleep(0.002)
                    continue
                used_frame_stamps = {slot: frame.stamp_ns for slot, frame in frames.items()}
                images = {slot: np.ascontiguousarray(frame.rgb.transpose(2, 0, 1)) for slot, frame in frames.items()}
                for slot in config.get("zero_camera_slots", ["wrist_left"]):
                    if slot in images:
                        raise ValueError("cannot zero-pad a physical camera")
                    images[slot] = np.zeros((3, 480, 640), dtype=np.uint8)
                request = {
                    "images": images,
                    "state": {"right_arm": mapping.to_model(state.q_meas)},
                    "task": args.task,
                    "embodiment_type": "so100",
                    "frequency": frequency,
                }
                future = worker.submit(client.infer, request)
                while not future.done():
                    observations.poll()
                    latest = observations.current_state()
                    if publisher and (
                        latest.mode not in ("hold", "running") or clock_ns() - latest.stamp_ns > int(max_age * 1e9)
                    ):
                        raise ValueError("robot state became unavailable or stopped during inference")
                    if time.monotonic() >= end:
                        return
                    time.sleep(0.005)
                observations.poll()
                current = observations.current_state()
                actions = mapping.to_robot(future.result(), current.q_cmd)

                # validate that inference wasn't too slow
                now = clock_ns()
                age = (now - obs_stamp) / 1e9
                log.write(
                    json.dumps(
                        {
                            "kind": "prediction",
                            "obs_stamp_ns": obs_stamp,
                            "received_ns": now,
                            "age_s": age,
                            "targets": actions.tolist(),
                            "camera_stamps": {k: v.stamp_ns for k, v in frames.items()},
                        }
                    )
                    + "\n"
                )
                if age > max_age:
                    print(f"dropped stale prediction ({age:.3f}s); warming up or inference too slow")
                    continue
                require_fresh([current.stamp_ns], now, int(max_age * 1e9), int(max_skew * 1e9))

                if publisher and current.mode not in ("hold", "running"):
                    raise ValueError(f"robotd is {current.mode}; stopping")
                # The robot kept moving during inference, so start the chunk at its current time.
                actions = remaining_actions(actions, obs_stamp, current.stamp_ns, dt_ns)
                if not len(actions):
                    print(f"dropped prediction: whole chunk elapsed during inference ({age:.3f}s)")
                    continue
                waypoints = constrain_actions(actions, current.q_cmd, lower, upper, max_speed / frequency)
                seq += 1
                # Start from the latest command, but never relabel the inference observation as fresh.
                plan = Plan(seq, t0_ns=current.stamp_ns, obs_stamp_ns=obs_stamp, dt_ns=dt_ns, waypoints=waypoints)
                if publisher:
                    publisher.publish(plan)
                log.write(
                    json.dumps(
                        {
                            "kind": "plan",
                            "published": publisher is not None,
                            "seq": seq,
                            "t0_ns": plan.t0_ns,
                            "obs_stamp_ns": obs_stamp,
                            "dt_ns": dt_ns,
                            "waypoints": waypoints.tolist(),
                        }
                    )
                    + "\n"
                )
                log.flush()
                print(f"{'published' if publisher else 'dry-run'} {seq}: observation age {age:.3f}s")
        finally:
            try:
                if publisher is not None:
                    reply = node.call("hold")
                    print(f"hold: {reply['message']}")
            finally:
                worker.submit(client.close).result()


def main() -> None:
    """Parse command-line options and run the policy node."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--setup", type=Path, required=True, help="rig directory or its setup.toml")
    parser.add_argument("--server", required=True, help="G0.5 ws:// or wss:// GPU server URL")
    parser.add_argument("--robot", default="so101")
    parser.add_argument("--task", required=True)
    parser.add_argument("--execute", action="store_true", help="publish plans; default is dry-run")
    parser.add_argument("--duration", type=float, default=30)
    parser.add_argument("--log", type=Path, default=Path(f"runs/g05/{time.time_ns()}.jsonl"))
    args = parser.parse_args()
    try:
        run(args)
    except KeyboardInterrupt:
        print("stopped")


if __name__ == "__main__":
    main()
