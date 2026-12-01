"""robotd's messages as numpy structured dtypes, and the `Raw` wire codec of `rt-net`.

Mirrors `elbows_rt/crates/rt-core/src/msgs.rs` and `stats.rs`: each message is its `#[repr(C)]`
little-endian bytes, prefixed by its versioned type name and a NUL (`elbows.Plan/3\\0…`). A peer built
from another layout is refused, not misread. When a Rust message changes (and its version is bumped),
change it here too; `tests/test_rt_msgs.py` checks sizes and offsets against Rust's `wire_layouts` test.
"""

from __future__ import annotations

from enum import IntEnum

import numpy as np

MAX_JOINTS = 64
MAX_WAYPOINTS = 64
BUCKETS = 24


class Mode(IntEnum):
    DISABLED = 0
    HOLD = 1
    RUNNING = 2
    FAULT = 3


PLAN = np.dtype(
    [
        ("seq", "<u8"),
        ("t0_ns", "<u8"),
        ("obs_stamp_ns", "<u8"),
        ("dt_ns", "<u4"),
        ("n", "<u4"),
        ("n_joints", "<u4"),
        ("_reserved", "<u4"),
        ("q", "<f4", (MAX_WAYPOINTS, MAX_JOINTS)),
    ]
)

JOINT_STATE = np.dtype(
    [
        ("stamp_ns", "<u8"),
        ("cycle", "<u8"),
        ("plan_seq", "<u8"),
        ("mode", "<u4"),
        ("plans_rejected", "<u4"),
        ("n_joints", "<u4"),
        ("_reserved", "<u4"),
        ("q_cmd", "<f4", (MAX_JOINTS,)),
        ("q_meas", "<f4", (MAX_JOINTS,)),
    ]
)

HISTOGRAM = np.dtype([("counts", "<u8", (BUCKETS,)), ("max_ns", "<u8")])
CYCLE_STATS = np.dtype([("cycles", "<u8"), ("missed", "<u8"), ("latency", HISTOGRAM), ("exec", HISTOGRAM)])
STATUS = np.dtype([("stats", CYCLE_STATS), ("last", JOINT_STATE)])

TYPE_NAMES: dict[np.dtype, str] = {
    PLAN: "elbows.Plan/3",
    JOINT_STATE: "elbows.JointState/2",
    STATUS: "elbows.Status/3",
}


def encode(value: np.void | np.ndarray, dtype: np.dtype) -> bytes:
    """`value` (a scalar record of `dtype`) as Raw-codec bytes."""
    return TYPE_NAMES[dtype].encode() + b"\0" + np.asarray(value, dtype=dtype).tobytes()


def decode(payload: bytes, dtype: np.dtype) -> np.void:
    """A record of `dtype` from Raw-codec bytes; ValueError if the name or size doesn't match."""
    name, sep, body = bytes(payload).partition(b"\0")
    want = TYPE_NAMES[dtype]
    if not sep or name.decode(errors="replace") != want or len(body) != dtype.itemsize:
        raise ValueError(
            f"got {name.decode(errors='replace')!r} ({len(body)} bytes), expected {want!r} ({dtype.itemsize} bytes)"
        )
    return np.frombuffer(body, dtype=dtype)[0].copy()


def make_plan(
    seq: int, t0_ns: int, obs_stamp_ns: int, dt_ns: int, waypoints: np.ndarray, n_joints: int | None = None
) -> np.void:
    """A Plan: `waypoints` is [n, joints] positions (rad) in the robot's joint order; waypoint k applies at
    t0_ns + k * dt_ns on the robot's clock. `n_joints` defaults to the waypoints' width."""
    waypoints = np.asarray(waypoints, dtype=np.float32)
    if waypoints.ndim != 2 or not 1 <= len(waypoints) <= MAX_WAYPOINTS or waypoints.shape[1] > MAX_JOINTS:
        raise ValueError(f"waypoints must be [1..{MAX_WAYPOINTS}, <= {MAX_JOINTS}], got {waypoints.shape}")
    num_waypoints = waypoints.shape[0]
    width = waypoints.shape[1]
    plan = np.zeros((), dtype=PLAN)
    plan["seq"] = seq
    plan["t0_ns"] = t0_ns
    plan["obs_stamp_ns"] = obs_stamp_ns
    plan["dt_ns"] = dt_ns
    plan["n"] = num_waypoints
    plan["n_joints"] = width if n_joints is None else n_joints
    plan["q"][:num_waypoints, :width] = waypoints
    return plan[()]
