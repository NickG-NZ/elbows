"""Execution modes against a fake robotd and server: stop-start settling, chunk length, continuous."""

import time
from types import SimpleNamespace

import numpy as np
import pytest
from elbows_learn.deploy import chunk_node
from elbows_learn.deploy.g05 import robotd as g05


def run_policy(
    monkeypatch,
    chunk_length: int = 2,
    *,
    actions: np.ndarray | None = None,
    infer_seconds: float = 0.0,
    limits: dict | None = None,
    chunks: int | None = 2,
    duration: float = 2,
    warm_age_s: float = 0.0,
    reject_first: bool = False,
    **config_overrides,
):
    """Run the policy against fake robotd and server (stop-start by default).

    Returns plans, predictions and request times. `actions` replaces the server's all-zero chunk;
    `infer_seconds` delays each response; `warm_age_s` is what warm-up reports.
    """
    plans, predictions, request_times = [], [], []

    class Node:
        def __init__(self, *args):
            pass

        def log(self, *args, **kwargs):
            pass

        def call(self, service):
            if service == "describe":
                return {"joints": g05.JOINTS, "cameras": ["scene", "wrist"]}
            return {"ok": True}

        def subscriber(self, topic):
            def latest():
                stamp = chunk_node.clock_ns()
                if topic.startswith("camera/"):
                    return SimpleNamespace(stamp_ns=stamp, rgb=np.zeros((4, 5, 3), dtype=np.uint8))
                return SimpleNamespace(
                    stamp_ns=stamp,
                    q_meas=np.zeros(6),
                    q_cmd=np.zeros(6),
                    mode="hold",
                    plan_seq=plans[-1].seq if len(plans) > int(reject_first) else 0,
                    plans_rejected=int(reject_first and bool(plans)),
                )

            return SimpleNamespace(latest=latest)

        def publisher(self, topic):
            return SimpleNamespace(publish=(plans if topic == "plan" else predictions).append)

    class Client:
        steps = 2

        def __init__(self, *args, **kwargs):
            pass

        def infer(self, request):
            request_times.append(chunk_node.clock_ns())
            time.sleep(infer_seconds)
            return np.zeros((chunk_length, 6)) if actions is None else actions

        def close(self):
            pass

    config = {
        "frequency": 100,
        "execution_mode": "stop_start",
        "settle_seconds": 0.5,
        "cameras": {"exterior": "scene", "wrist_right": "wrist"},
        "zero_camera_slots": [],
        "mapping": {"verified": True, "scale": [1] * 6, "offset": [0] * 6},
        **config_overrides,
    }
    setup_limits = {"lower": [-2] * 6, "upper": [2] * 6, **(limits or {})}
    monkeypatch.setattr(chunk_node, "load_setup", lambda *_: (config, setup_limits))
    monkeypatch.setattr(chunk_node, "Node", Node)
    monkeypatch.setattr(g05, "PolicyClient", Client)
    monkeypatch.setattr(chunk_node, "warm_up", lambda *args: warm_age_s)
    monkeypatch.setattr("builtins.input", lambda _: "")
    args = SimpleNamespace(
        robot="test",
        setup=None,
        execute=True,
        server="ws://test",
        server_timeout=600,
        task="test",
        duration=duration,
        chunks=chunks,
    )
    chunk_node.run(args, g05.G05)
    return plans, predictions, request_times


def test_next_inference_waits_for_post_settle_observations(monkeypatch):
    plans, predictions, request_times = run_policy(monkeypatch)
    assert len(plans) == len(request_times) == len(predictions) == 2
    settled_ns = plans[0].t0_ns + 2 * plans[0].dt_ns + 500_000_000
    assert request_times[1] >= settled_ns
    assert predictions[1]["context"]["state_stamp_ns"] >= settled_ns
    assert all(stamp > settled_ns for stamp in predictions[1]["context"]["camera_stamps"].values())


def test_actions_per_chunk_plays_leading_actions(monkeypatch):
    plans = run_policy(monkeypatch, chunk_length=4, actions_per_chunk=2)[0]
    assert len(plans) == 2
    # The current command plus the first two of four predicted actions.
    assert all(len(plan.waypoints) == 3 for plan in plans)


def test_continuous_plays_late_predictions_from_their_unelapsed_actions(monkeypatch):
    # Inference (50 ms) outlasts the observation-age limit (30 ms) but not the prediction budget.
    actions = np.repeat(np.arange(32)[:, None] * 0.01, 6, axis=1)
    plans = run_policy(
        monkeypatch,
        actions=actions,
        infer_seconds=0.05,
        limits={"max_observation_age": 0.03, "max_prediction_age": 1.0, "max_speed": 100.0},
        execution_mode="continuous",
        actions_per_chunk=12,
        chunks=None,
        duration=0.3,
    )[0]
    assert plans, "late predictions must still be published"
    for plan in plans:
        played = np.asarray(plan.waypoints)[1:, 0]  # waypoint 0 is the current command
        first = round(played[0] / 0.01)
        assert first >= 4  # ~5 actions at 100 Hz elapsed during inference and are skipped
        # Then the chunk continues in order, up to the cap counted from the chunk's start.
        np.testing.assert_allclose(played, np.arange(first, 12) * 0.01, atol=1e-6)


def test_continuous_refuses_a_cap_that_warm_inference_would_use_up(monkeypatch):
    # 12 actions at 100 Hz last 0.12 s; a 0.1 s inference needs at least 15.
    with pytest.raises(ValueError, match="at least 15"):
        run_policy(
            monkeypatch,
            chunk_length=32,
            warm_age_s=0.1,
            execution_mode="continuous",
            actions_per_chunk=12,
            chunks=None,
        )


def test_continuous_stops_when_chunks_keep_arriving_used_up(monkeypatch):
    # Warm-up looked fine, but each inference now takes 80 ms: 8 actions elapse, the cap is 6.
    with pytest.raises(ValueError, match="3 chunks in a row"):
        run_policy(
            monkeypatch,
            chunk_length=32,
            infer_seconds=0.08,
            limits={"max_prediction_age": 1.0},
            execution_mode="continuous",
            actions_per_chunk=6,
            chunks=None,
            duration=5,
        )


def test_crossfade_eases_from_the_previous_plan_onto_new_targets():
    dt = 100
    # The previous plan moves joint 0 at 1 rad per waypoint from t0 = 0; the new targets hold at 10.
    previous = (0, dt, np.repeat(np.arange(6.0)[:, None], 6, axis=1))
    targets = np.full((6, 6), 10.0)
    np.testing.assert_array_equal(chunk_node.crossfade(None, 200, dt, targets, 3), targets)
    np.testing.assert_array_equal(chunk_node.crossfade(previous, 200, dt, targets, 0), targets)
    blended = chunk_node.crossfade(previous, 200, dt, targets, 3)[:, 0]
    # Targets are for 300, 400, ...: the old plan is at 3, 4, 5, then held at its last waypoint.
    np.testing.assert_allclose(blended[:3], [0.75 * 3 + 0.25 * 10, 0.5 * 4 + 0.5 * 10, 0.25 * 5 + 0.75 * 10])
    np.testing.assert_array_equal(blended[3:], 10.0)
    assert np.all(np.diff(blended[:4]) > 0)  # rising smoothly onto the new targets


def test_plan_position_interpolates_and_holds_past_the_ends():
    waypoints = np.array([[0.0] * 6, [2.0] * 6])
    np.testing.assert_allclose(chunk_node.plan_position(1000, 100, waypoints, 1050), 1.0)
    np.testing.assert_allclose(chunk_node.plan_position(1000, 100, waypoints, 900), 0.0)
    np.testing.assert_allclose(chunk_node.plan_position(1000, 100, waypoints, 5000), 2.0)


def test_continuous_blending_starts_each_plan_on_the_previous_one(monkeypatch):
    # Every chunk asks for 1.0 rad at once; the fake robot's command stays at 0.
    plans = run_policy(
        monkeypatch,
        actions=np.ones((32, 6)),
        limits={"max_prediction_age": 1.0, "max_speed": 100.0},
        execution_mode="continuous",
        blend_steps=4,
        chunks=None,
        duration=0.2,
    )[0]
    assert len(plans) >= 2
    first = np.asarray(plans[0].waypoints)[:, 0]
    second = np.asarray(plans[1].waypoints)[:, 0]
    np.testing.assert_allclose(first[1:], 1.0)  # nothing to blend from: straight to the target
    # The second plan's first targets mix the first plan (at 1.0, past its start) with the new
    # targets (1.0): no jump back toward the fake robot's stale command of 0.
    assert np.all(second[1:] > 0.5)


def test_blend_steps_is_continuous_only(monkeypatch):
    with pytest.raises(ValueError, match="continuous mode only"):
        run_policy(monkeypatch, blend_steps=2)


def test_rejected_stop_start_plan_replans_without_consuming_chunk(monkeypatch):
    plans, predictions, requests = run_policy(monkeypatch, reject_first=True, chunks=1)
    assert len(requests) == len(plans) == len(predictions) == 2
    assert plans[1].seq > plans[0].seq
    assert min(predictions[1]["context"]["camera_stamps"].values()) > plans[0].t0_ns
