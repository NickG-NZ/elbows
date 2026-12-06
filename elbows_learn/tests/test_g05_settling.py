"""Stop-start inference uses observations from after mechanical settling."""

from types import SimpleNamespace

import numpy as np
from elbows_learn.deploy.g05 import robotd as g05


def run_stop_start(monkeypatch, chunk_length: int = 2, **config_overrides):
    """Run two stop-start chunks against fake robotd and server; return plans, predictions, request times."""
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
            return np.zeros((chunk_length, 6))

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
    monkeypatch.setattr(g05, "load_setup", lambda _: (config, {"lower": [-2] * 6, "upper": [2] * 6}))
    monkeypatch.setattr(g05, "Node", Node)
    monkeypatch.setattr(g05, "PolicyClient", Client)
    monkeypatch.setattr(g05, "warm_up", lambda *args: None)
    monkeypatch.setattr("builtins.input", lambda _: "")
    args = SimpleNamespace(
        robot="test",
        setup=None,
        execute=True,
        server="ws://test",
        server_timeout=600,
        task="test",
        duration=2,
        chunks=2,
    )
    g05.run(args)
    return plans, predictions, request_times


def test_next_inference_waits_for_post_settle_observations(monkeypatch):
    plans, predictions, request_times = run_stop_start(monkeypatch)
    assert len(plans) == len(request_times) == len(predictions) == 2
    settled_ns = plans[0].t0_ns + 2 * plans[0].dt_ns + 500_000_000
    assert request_times[1] >= settled_ns
    assert predictions[1]["context"]["state_stamp_ns"] >= settled_ns
    assert all(stamp > settled_ns for stamp in predictions[1]["context"]["camera_stamps"].values())


def test_actions_per_chunk_plays_leading_actions(monkeypatch):
    plans = run_stop_start(monkeypatch, chunk_length=4, actions_per_chunk=2)[0]
    assert len(plans) == 2
    # The current command plus the first two of four predicted actions.
    assert all(len(plan.waypoints) == 3 for plan in plans)
