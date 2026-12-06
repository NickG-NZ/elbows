"""Warm-up must finish before execution can be offered."""

import logging
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import pytest
from elbows_learn.deploy import chunk_node
from elbows_learn.deploy.g05 import robotd as g05


@pytest.mark.parametrize("failure", [None, "slow", "infer", "reset", "interrupt"])
def test_warmup_discards_outputs_checks_second_latency_and_resets(monkeypatch, failure):
    now = [1_000_000_000]
    monkeypatch.setattr(chunk_node, "clock_ns", lambda: now[0])
    requests = []
    resets = []

    class Observations:
        def poll(self):
            pass

        def snapshot(self, *args):
            state = SimpleNamespace(q_meas=np.zeros(6))
            frames = {"exterior": SimpleNamespace(rgb=np.ones((4, 5, 3), dtype=np.uint8))}
            return state, frames, now[0]

    class Client:
        def infer(self, request):
            requests.append(request)
            if failure == "infer":
                raise RuntimeError("inference failed")
            if failure == "interrupt":
                raise KeyboardInterrupt
            now[0] += 60_000_000_000 if len(requests) == 1 else (10_000_000_000 if failure == "slow" else 2_000_000_000)
            return np.full((32, 6), 999.0)  # deliberately unusable; never used as a plan

        def request(self, request):
            resets.append(request)
            return {} if failure == "reset" else {"__reset__": True}

    mapping = g05.G05.mapping(np.ones(6), np.zeros(6), g05.JOINTS)
    config = {"zero_camera_slots": ["wrist_left"]}

    def make_request(state, frames):
        return g05.inference_request(state, frames, mapping.to_model(state.q_meas), config, "white block", 15)

    with ThreadPoolExecutor(1) as worker:

        def run():
            return chunk_node.warm_up(
                Client(),
                worker,
                Observations(),
                make_request,
                0.45,
                0.1,
                4.5,
                logging.getLogger("warmup-test"),
            )

        if failure:
            expected = (
                KeyboardInterrupt if failure == "interrupt" else RuntimeError if failure == "infer" else ValueError
            )
            with pytest.raises(expected):
                run()
        else:
            assert run() == 2.0  # the warm inference's observation age: its 2 s on the fake clock
            assert len(requests) == 2
            assert resets == [{"__reset__": True}]
            assert requests[1]["images"]["exterior"].shape == (3, 4, 5)
            assert requests[1]["task"] == "white block"
        if failure in ("slow", "infer", "interrupt"):
            assert not resets
