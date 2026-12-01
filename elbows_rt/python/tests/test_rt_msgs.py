"""The Python messages match Rust's wire layouts (rt-core `msgs::tests::wire_layouts`)."""

import numpy as np
import pytest
from elbows_rt.msgs import CYCLE_STATS, HISTOGRAM, JOINT_STATE, PLAN, STATUS, TYPE_NAMES, decode, encode, make_plan


def test_layouts_match_rust():
    assert (TYPE_NAMES[PLAN], PLAN.itemsize) == ("elbows.Plan/3", 16424)
    assert [PLAN.fields[f][1] for f in ("t0_ns", "obs_stamp_ns", "dt_ns", "n", "n_joints", "q")] == [
        8,
        16,
        24,
        28,
        32,
        40,
    ]
    assert (TYPE_NAMES[JOINT_STATE], JOINT_STATE.itemsize) == ("elbows.JointState/2", 552)
    assert [JOINT_STATE.fields[f][1] for f in ("mode", "plans_rejected", "n_joints", "q_cmd", "q_meas")] == [
        24,
        28,
        32,
        40,
        296,
    ]
    assert (TYPE_NAMES[STATUS], STATUS.itemsize, STATUS.fields["last"][1]) == ("elbows.Status/3", 968, 416)
    assert (CYCLE_STATS.itemsize, CYCLE_STATS.fields["exec"][1]) == (416, 216)
    assert (HISTOGRAM.itemsize, HISTOGRAM.fields["max_ns"][1]) == (200, 192)


def test_plan_round_trips():
    waypoints = np.arange(12, dtype=np.float32).reshape(2, 6) / 10
    plan = make_plan(7, t0_ns=1_000, obs_stamp_ns=900, dt_ns=20_000_000, waypoints=waypoints)
    raw = encode(plan, PLAN)
    assert raw.startswith(b"elbows.Plan/3\0")
    assert len(raw) == len("elbows.Plan/3") + 1 + PLAN.itemsize
    decoded = decode(raw, PLAN)
    assert decoded["seq"] == 7
    assert decoded["n"] == 2
    assert decoded["n_joints"] == 6
    assert decoded["dt_ns"] == 20_000_000
    np.testing.assert_array_equal(decoded["q"][:2, :6], waypoints)
    assert not decoded["q"][2:].any()
    assert not decoded["q"][:, 6:].any()


def test_refuses_other_layouts():
    state = np.zeros((), dtype=JOINT_STATE)[()]
    raw = encode(state, JOINT_STATE)
    with pytest.raises(ValueError):
        decode(raw, PLAN)
    with pytest.raises(ValueError):
        decode(raw[:-1], JOINT_STATE)
    with pytest.raises(ValueError):
        decode(raw.replace(b"/2", b"/9"), JOINT_STATE)


def test_plan_shape_checked():
    with pytest.raises(ValueError):
        make_plan(1, 0, 0, 1, np.zeros((0, 6)))
    with pytest.raises(ValueError):
        make_plan(1, 0, 0, 1, np.zeros((65, 6)))
