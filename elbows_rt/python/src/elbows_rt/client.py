"""A robotd client over Zenoh, the same protocol as the Rust `rt-node` with `Link::Remote`.

    from elbows_rt import Robot, make_plan

    with Robot("so101") as robot:              # robotd at tcp/127.0.0.1:7447 (or Robot(name, endpoint))
        robot.describe()                       # {"joints": [...], "devices": [...], ...}
        robot.enable()                         # Disabled -> Hold
        state = robot.wait_state()             # latest JointState (numpy record): q_meas, q_cmd, mode, ...
        commanded = state["q_cmd"][: state["n_joints"]]
        waypoints = np.stack([commanded, target, target])
        stamp = state["stamp_ns"]
        robot.publish_plan(make_plan(seq, t0_ns=stamp, obs_stamp_ns=stamp, dt_ns=20_000_000, waypoints=waypoints))
        robot.hold()

Plan times are on the robot's `CLOCK_MONOTONIC`, which this machine doesn't share. Anchor a plan at the state
it was computed from (t0 = stamp, waypoint 0 = that state's q_cmd): robotd samples it at its own now, so
latency only skips the start. A plan whose t0 lies in the future holds waypoint 0 until then, and plans that
keep replacing it never get past it. `robot_now_ns` (last stamp plus time since it arrived) estimates the
robot's clock when one is needed.

Services (`status`, `enable`, `hold`, `stop`, `describe`) are JSON queries on `elbows/<robot>/srv/<name>`;
topics are Raw-encoded on `elbows/<robot>/topic/<name>`. The client announces itself as a node (`robotctl
status` lists it). robotd bridges `plan` in and `state`/`status` out by default (`[robotd.net]`).
"""

from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass
from typing import Self

import numpy as np
import zenoh

from .msgs import JOINT_STATE, PLAN, STATUS, Mode, decode, encode

DEFAULT_ENDPOINT = "tcp/127.0.0.1:7447"
CALL_TIMEOUT_S = 2.0
ROOT = "elbows"


class RobotError(RuntimeError):
    pass


@dataclass(frozen=True)
class ReceivedState:
    state: np.void
    # The local time.monotonic() it arrived at.
    received_at: float

    def age(self) -> float:
        return time.monotonic() - self.received_at


def open_session(endpoint: str) -> zenoh.Session:
    """A peer connected to `endpoint`, multicast discovery off (as rt-net's `NetConfig::client`)."""
    config = zenoh.Config()
    config.insert_json5("mode", '"peer"')
    config.insert_json5("scouting/multicast/enabled", "false")
    config.insert_json5("listen/endpoints", "[]")
    config.insert_json5("connect/endpoints", json.dumps([endpoint]))
    return zenoh.open(config)


class Robot:
    def __init__(self, robot: str, endpoint: str = DEFAULT_ENDPOINT, node: str = "py-client"):
        self.robot = robot
        self.endpoint = endpoint
        self.session = open_session(endpoint)
        self._lock = threading.Lock()
        self._latest_state: ReceivedState | None = None
        self._latest_status: np.void | None = None
        self._decode_errors = 0
        token_key = f"{ROOT}/{robot}/node/{node}/{self.session.zid()}"
        self._token = self.session.liveliness().declare_token(token_key)
        self._subscribers = [
            self.session.declare_subscriber(self._topic("state"), self._on_state),
            self.session.declare_subscriber(self._topic("status"), self._on_status),
        ]
        self._plan_publisher: zenoh.Publisher | None = None

    def _topic(self, name: str) -> str:
        return f"{ROOT}/{self.robot}/topic/{name}"

    def _on_state(self, sample: zenoh.Sample) -> None:
        try:
            state = decode(sample.payload.to_bytes(), JOINT_STATE)
        except ValueError:
            self._decode_errors += 1
            return
        with self._lock:
            self._latest_state = ReceivedState(state, time.monotonic())

    def _on_status(self, sample: zenoh.Sample) -> None:
        try:
            status = decode(sample.payload.to_bytes(), STATUS)
        except ValueError:
            self._decode_errors += 1
            return
        with self._lock:
            self._latest_status = status

    # --- topics ----------------------------------------------------------------------------------

    def state(self) -> ReceivedState | None:
        """The latest JointState and when it arrived, or None."""
        with self._lock:
            return self._latest_state

    def wait_state(self, timeout: float = 2.0, max_age: float = 0.2) -> np.void:
        """The latest JointState, waiting up to `timeout` for one at most `max_age` s old."""
        deadline = time.monotonic() + timeout
        while True:
            latest = self.state()
            if latest is not None and latest.age() < max_age:
                return latest.state
            if time.monotonic() > deadline:
                raise RobotError(
                    f"no state from {self.robot} at {self.endpoint}{self._decode_hint()}; is robotd running?"
                )
            time.sleep(0.005)

    def _decode_hint(self) -> str:
        if not self._decode_errors:
            return ""
        return f" ({self._decode_errors} undecodable: message layouts differ)"

    def robot_now_ns(self) -> int:
        """The robot's clock now: the last state's stamp plus the time since it arrived."""
        latest = self.state()
        if latest is None:
            raise RobotError("no state yet")
        return int(latest.state["stamp_ns"]) + int(latest.age() * 1e9)

    def mode(self) -> Mode | None:
        latest = self.state()
        if latest is None:
            return None
        return Mode(int(latest.state["mode"]))

    def publish_plan(self, plan: np.void) -> None:
        """Send a Plan (see `msgs.make_plan`). robotd validates it; rejections show in state.plans_rejected."""
        if self._plan_publisher is None:
            self._plan_publisher = self.session.declare_publisher(
                self._topic("plan"),
                congestion_control=zenoh.CongestionControl.BLOCK,
                priority=zenoh.Priority.REAL_TIME,
            )
        self._plan_publisher.put(encode(plan, PLAN))

    # --- services --------------------------------------------------------------------------------

    def call(self, service: str, request: object = None) -> dict:
        """Call one of robotd's services; its JSON response. RobotError if nothing (or an error) replies."""
        key = f"{ROOT}/{self.robot}/srv/{service}"
        payload = json.dumps(request).encode()
        for reply in self.session.get(key, payload=payload, timeout=CALL_TIMEOUT_S):
            if reply.ok is None:
                raise RobotError(f"{key}: {reply.err.payload.to_string()}")
            return json.loads(reply.ok.payload.to_bytes() or b"null")
        raise RobotError(f"{key}: no reply from {self.endpoint}; is robotd running?")

    def _command(self, service: str) -> dict:
        response = self.call(service)
        if not response.get("ok"):
            raise RobotError(f"{service} refused: {response.get('message')}")
        return response

    def status(self) -> dict:
        return self.call("status")

    def describe(self) -> dict:
        return self.call("describe")

    def enable(self) -> dict:
        return self._command("enable")

    def hold(self) -> dict:
        return self._command("hold")

    def stop(self) -> dict:
        return self._command("stop")

    def close(self) -> None:
        for subscriber in self._subscribers:
            subscriber.undeclare()
        if self._plan_publisher is not None:
            self._plan_publisher.undeclare()
        self._token.undeclare()
        self.session.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()
