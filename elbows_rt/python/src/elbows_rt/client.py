"""A robotd client over Zenoh, the same protocol as the Rust `rt-node` with `Link::Remote`.

    from elbows_rt import Robot

    with Robot("so101") as robot:              # robotd at tcp/127.0.0.1:7447 (or Robot(name, endpoint))
        robot.describe()                       # {"joints": [...], "devices": [...], ...}
        robot.enable()                         # Disabled -> Hold
        s = robot.wait_state()                 # latest JointState (numpy record): q_meas, q_cmd, mode, ...
        q = s["q_cmd"][: s["n_joints"]]
        robot.publish_plan(make_plan(seq, s["stamp_ns"], s["stamp_ns"], 20_000_000, np.stack([q, target, target])))
        robot.hold()

Plan times are on the robot's `CLOCK_MONOTONIC`, which this machine doesn't share. Anchor a plan at the state
it was computed from (t0 = stamp, waypoint 0 = that state's q_cmd): robotd samples it at its own now, so
latency only skips the start. A plan whose t0 lies in the future holds waypoint 0 until then, and plans that
keep replacing it never get past it. `robot_now_ns` (last stamp plus time since it arrived) estimates the
robot's clock when one is needed. Services (`status`, `enable`, `hold`, `stop`,
`describe`) are JSON queries on `elbows/<robot>/srv/<name>`; topics are Raw-encoded on
`elbows/<robot>/topic/<name>`. The client announces itself as a node (`robotctl status` lists it).
robotd bridges `plan` in and `state`/`status` out by default (`[robotd.net]`).
"""

from __future__ import annotations

import json
import threading
import time
from typing import Self

import numpy as np
import zenoh

from .msgs import JOINT_STATE, PLAN, STATUS, Mode, decode, encode

DEFAULT_ENDPOINT = "tcp/127.0.0.1:7447"
CALL_TIMEOUT_S = 2.0
ROOT = "elbows"


class RobotError(RuntimeError):
    pass


def open_session(endpoint: str) -> zenoh.Session:
    """A peer connected to `endpoint`, multicast discovery off (as rt-net's `NetConfig::client`)."""
    conf = zenoh.Config()
    for key, value in [
        ("mode", '"peer"'),
        ("scouting/multicast/enabled", "false"),
        ("listen/endpoints", "[]"),
        ("connect/endpoints", json.dumps([endpoint])),
    ]:
        conf.insert_json5(key, value)
    return zenoh.open(conf)


class Robot:
    def __init__(self, robot: str, endpoint: str = DEFAULT_ENDPOINT, node: str = "py-client"):
        self.robot, self.endpoint = robot, endpoint
        self.session = open_session(endpoint)
        self._lock = threading.Lock()
        self._state: np.void | None = None
        self._state_at = 0.0  # time.monotonic() when it arrived
        self._status: np.void | None = None
        self._decode_errors = 0
        self._token = self.session.liveliness().declare_token(f"{ROOT}/{robot}/node/{node}/{self.session.zid()}")
        self._subs = [
            self.session.declare_subscriber(self._topic("state"), self._on_state),
            self.session.declare_subscriber(self._topic("status"), self._on_status),
        ]
        self._plan_pub: zenoh.Publisher | None = None

    def _topic(self, name: str) -> str:
        return f"{ROOT}/{self.robot}/topic/{name}"

    def _on_state(self, sample: zenoh.Sample) -> None:
        try:
            s = decode(sample.payload.to_bytes(), JOINT_STATE)
        except ValueError:
            self._decode_errors += 1
            return
        with self._lock:
            self._state, self._state_at = s, time.monotonic()

    def _on_status(self, sample: zenoh.Sample) -> None:
        try:
            s = decode(sample.payload.to_bytes(), STATUS)
        except ValueError:
            self._decode_errors += 1
            return
        with self._lock:
            self._status = s

    # --- topics ----------------------------------------------------------------------------------
    def state(self) -> tuple[np.void, float] | None:
        """The latest JointState and the local `time.monotonic()` it arrived at, or None."""
        with self._lock:
            return None if self._state is None else (self._state, self._state_at)

    def wait_state(self, timeout: float = 2.0, max_age: float = 0.2) -> np.void:
        """The latest JointState, waiting up to `timeout` for one at most `max_age` s old."""
        deadline = time.monotonic() + timeout
        while True:
            got = self.state()
            if got and time.monotonic() - got[1] < max_age:
                return got[0]
            if time.monotonic() > deadline:
                hint = f" ({self._decode_errors} undecodable: message layouts differ)" if self._decode_errors else ""
                raise RobotError(f"no state from {self.robot} at {self.endpoint}{hint}; is robotd running?")
            time.sleep(0.005)

    def robot_now_ns(self) -> int:
        """The robot's clock now: the last state's stamp plus the time since it arrived."""
        got = self.state()
        if got is None:
            raise RobotError("no state yet")
        s, at = got
        return int(s["stamp_ns"]) + int((time.monotonic() - at) * 1e9)

    def mode(self) -> Mode | None:
        got = self.state()
        return None if got is None else Mode(int(got[0]["mode"]))

    def publish_plan(self, plan: np.void) -> None:
        """Send a Plan (see `msgs.make_plan`). robotd validates it; rejections show in state.plans_rejected."""
        if self._plan_pub is None:
            self._plan_pub = self.session.declare_publisher(
                self._topic("plan"), congestion_control=zenoh.CongestionControl.BLOCK, priority=zenoh.Priority.REAL_TIME
            )
        self._plan_pub.put(encode(plan, PLAN))

    # --- services --------------------------------------------------------------------------------
    def call(self, service: str, request: object = None) -> dict:
        """Call one of robotd's services; its JSON response. RobotError if nothing (or an error) replies."""
        key = f"{ROOT}/{self.robot}/srv/{service}"
        payload = json.dumps(request).encode()
        for reply in self.session.get(key, payload=payload, timeout=CALL_TIMEOUT_S):
            if reply.ok is not None:
                return json.loads(reply.ok.payload.to_bytes() or b"null")
            raise RobotError(f"{key}: {reply.err.payload.to_string()}")
        raise RobotError(f"{key}: no reply from {self.endpoint}; is robotd running?")

    def _command(self, service: str) -> dict:
        r = self.call(service)
        if not r.get("ok"):
            raise RobotError(f"{service} refused: {r.get('message')}")
        return r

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
        for s in self._subs:
            s.undeclare()
        if self._plan_pub is not None:
            self._plan_pub.undeclare()
        self._token.undeclare()
        self.session.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc) -> None:
        self.close()
