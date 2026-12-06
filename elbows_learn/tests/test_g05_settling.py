"""Execution modes against a fake robotd and server: stop-start settling, chunk length, continuous."""

import time
from types import SimpleNamespace

import numpy as np
import pytest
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
                stamp = g05.clock_ns()
                if topic.startswith("camera/"):
                    return SimpleNamespace(stamp_ns=stamp, rgb=np.zeros((4, 5, 3), dtype=np.uint8))
                return SimpleNamespace(
                    stamp_ns=stamp,
                    q_meas=np.zeros(6),
                    q_cmd=np.zeros(6),
                    mode="hold",
                    plan_seq=plans[-1].seq if plans else 0,
                    plans_rejected=0,
                )

            return SimpleNamespace(latest=latest)

        def publisher(self, topic):
            return SimpleNamespace(publish=(plans if topic == "plan" else predictions).append)

    class Client:
        steps = 2

        def __init__(self, *args, **kwargs):
            pass

        def infer(self, request):
            request_times.append(g05.clock_ns())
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
    monkeypatch.setattr(g05, "load_setup", lambda _: (config, setup_limits))
    monkeypatch.setattr(g05, "Node", Node)
    monkeypatch.setattr(g05, "PolicyClient", Client)
    monkeypatch.setattr(g05, "warm_up", lambda *args: warm_age_s)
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
    g05.run(args)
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
