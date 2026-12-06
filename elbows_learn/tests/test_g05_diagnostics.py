"""Diagnostic lifecycle and cleanup use fake nodes/clients, never hardware or a GPU server."""

import logging
from threading import get_ident
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("elbows_rt")
pytest.importorskip("msgpack")

from elbows_learn.deploy import chunk_node
from elbows_learn.deploy.diagnostics import policy_diagnostics
from elbows_learn.deploy.g05 import robotd as g05


def test_handlers_are_scoped_to_one_run():
    logger = logging.getLogger(g05.__name__)
    before = (logger.handlers[:], logger.level, logger.propagate)
    events = []
    node = SimpleNamespace(log=lambda *args, **kwargs: events.append((args, kwargs)))
    for _ in range(2):
        with policy_diagnostics(node, g05.__name__, "G0.5") as run_logger:
            run_logger.warning("test", extra={"fields": {"event": "test"}})
        assert (logger.handlers, logger.level, logger.propagate) == before
    assert len(events) == 2
    with pytest.raises(ValueError), policy_diagnostics(node, g05.__name__, "G0.5"):
        raise ValueError("test")
    assert (logger.handlers, logger.level, logger.propagate) == before


@pytest.mark.parametrize(
    "failure", ["inference", "hold", "close", "hold_refused", "interrupt", "joint_limits", "warmup", "confirmation"]
)
def test_run_records_failures_and_attempts_cleanup(tmp_path, monkeypatch, capsys, failure):
    events, calls, predictions = [], [], []
    main_thread = get_ident()
    private_error = "ws://user:private-password@server/?token=private-token"

    class Node:
        def __init__(self, *args):
            pass

        def log(self, severity, message, *, target, fields):
            assert get_ident() == main_thread
            events.append({"severity": severity, "message": message, "target": target, **fields})

        def call(self, service):
            calls.append(service)
            if service == "describe":
                return {"joints": g05.JOINTS, "cameras": ["scene", "wrist"]}
            assert service == "hold"
            if failure == "hold":
                raise RuntimeError(private_error)
            return {"ok": failure != "hold_refused", "message": "hold result"}

        def publisher(self, topic):
            if topic == "policy_prediction":
                return SimpleNamespace(publish=predictions.append)
            assert topic == "plan"
            assert failure not in ("warmup", "confirmation"), (
                "no plan publisher before successful warm-up and confirmation"
            )
            return SimpleNamespace(publish=lambda plan: None)

    class Observations:
        def __init__(self, *args):
            pass

        def current_state(self):
            return SimpleNamespace(
                stamp_ns=chunk_node.clock_ns(), mode="hold", plans_rejected=0, q_meas=np.zeros(6), q_cmd=np.zeros(6)
            )

        def poll(self):
            pass

        def snapshot(self, *args):
            state = self.current_state()
            frames = {
                slot: SimpleNamespace(stamp_ns=state.stamp_ns, rgb=np.zeros((4, 5, 3), dtype=np.uint8))
                for slot in ("exterior", "wrist_right")
            }
            return state, frames, state.stamp_ns

    class Client:
        steps = 2
        server_seconds = 0.001

        def __init__(self, *args, timeout):
            assert timeout == 600

        def infer(self, request):
            if failure == "inference":
                raise RuntimeError(private_error)
            if failure == "interrupt":
                raise KeyboardInterrupt
            return np.full((2, 6), 3.0) if failure == "joint_limits" else np.zeros((2, 6))

        def close(self):
            calls.append("close")
            if failure == "close":
                raise RuntimeError(private_error)

    config = {
        "cameras": {"exterior": "scene", "wrist_right": "wrist"},
        "mapping": {"verified": True, "scale": [1] * 6, "offset": [0] * 6},
        "zero_camera_slots": [],
    }
    monkeypatch.setattr(chunk_node, "load_setup", lambda *_: (config, {"lower": [-2] * 6, "upper": [2] * 6}))
    monkeypatch.setattr(chunk_node, "Node", Node)
    monkeypatch.setattr(chunk_node, "Observations", Observations)
    monkeypatch.setattr(g05, "PolicyClient", Client)

    def warm_up(*args):
        if failure == "warmup":
            raise RuntimeError("warm-up failed")
        return 0.0

    def confirm(prompt):
        if failure == "confirmation":
            raise KeyboardInterrupt
        return ""

    monkeypatch.setattr(chunk_node, "warm_up", warm_up)
    monkeypatch.setattr("builtins.input", confirm)
    args = SimpleNamespace(
        robot="test",
        setup=tmp_path,
        execute=True,
        duration=0.02,
        server=private_error,
        server_timeout=600,
        chunks=None,
        task="test",
    )
    if failure in ("warmup", "confirmation"):
        with pytest.raises(RuntimeError if failure == "warmup" else KeyboardInterrupt):
            chunk_node.run(args, g05.G05)
        assert not predictions
        assert "hold" not in calls and "enable" not in calls
        assert calls[-1] == "close"
        return
    if failure == "hold_refused":
        chunk_node.run(args, g05.G05)
        hold = next(event for event in events if event["event"] == "hold_result")
        assert hold["severity"] == "error" and hold["ok"] is False
    elif failure == "joint_limits":
        chunk_node.run(args, g05.G05)
        assert predictions[0]["context"]["outcome"] == "published"
        np.testing.assert_array_equal(predictions[0]["actions"], np.full((2, 6), 3.0))
        assert np.max(predictions[0]["context"]["plan"]["waypoints"]) <= 2
    elif failure == "interrupt":
        with pytest.raises(KeyboardInterrupt):
            chunk_node.run(args, g05.G05)
        assert any(event["event"] == "policy_interrupted" for event in events)
        assert events[-1]["reason"] == "interrupted"
    else:
        with pytest.raises(RuntimeError, match="private-password"):
            chunk_node.run(args, g05.G05)
        expected_event = {"inference": "inference_failed", "hold": "hold_failed", "close": "server_close_failed"}[
            failure
        ]
        assert any(event["event"] == expected_event and event["severity"] == "error" for event in events)
        assert any(event["event"] == "policy_failed" for event in events)
        assert events[-1]["reason"] == "error"
    assert calls[-2:] == ["hold", "close"]
    assert "enable" not in calls
    assert events[-1]["event"] == "policy_stopped"
    assert "private-password" not in str(events)
    assert "private-token" not in capsys.readouterr().err
