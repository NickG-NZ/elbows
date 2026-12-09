from collections import deque
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("websockets")
pytest.importorskip("msgpack")

from elbows_learn.deploy.flux.client import CAMERAS, HISTORY, METADATA, visual_pair
from elbows_learn.deploy.flux.policy_server import connection, model_batch
from elbows_learn.deploy.protocol import pack, unpack
from elbows_learn.deploy.transport import compress_request


def request():
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    return {
        "images": {k: visual_pair(frame, frame + 255) for k in CAMERAS},
        "state": np.zeros((HISTORY, 6), dtype=np.float32),
        "command_history": np.arange(HISTORY * 6, dtype=np.float32).reshape(HISTORY, 6),
        "task": "pick up the cube",
    }


def test_wire_history_and_snapshot_indices():
    import asyncio

    import torch

    observation = request()

    class Policy:
        device = "cpu"

        def predict_action_chunk(self, batch):
            np.testing.assert_array_equal(batch["command_history"][0], observation["command_history"])
            assert batch["state"].shape == (1, HISTORY, 6)
            for camera in CAMERAS:
                frames = batch[f"images.{camera}"]
                assert frames.shape == (1, HISTORY, 3, 240, 320)
                assert (frames[:, 0] == 0).all() and (frames[:, -1] == 255).all()
            return torch.ones((1, 42, 6))

    class Socket:
        def __init__(self):
            self.replies = []

        async def send(self, payload):
            self.replies.append(unpack(payload))

        async def __aiter__(self):
            yield compress_request(pack(observation))
            yield pack({"__reset__": True})

    socket = Socket()
    asyncio.run(connection(socket, Policy(), asyncio.Lock()))
    handshake, response, reset = socket.replies
    assert handshake == {**METADATA, "request_encoding": "zlib-v1"}
    assert response["action"]["joints"].shape == (42, 6)
    assert response["need_obs"] and reset == {"__reset__": True}


def test_reject_partial_commands():
    observation = request()
    observation["command_history"] = observation["state"][:1]
    with pytest.raises(ValueError, match="command_history"):
        model_batch(observation, "cpu")


def test_window_does_not_bridge_missing_ticks():
    pytest.importorskip("elbows_rt")
    from elbows_learn.deploy.flux.robotd import TICK_NS, FluxObservations

    observations = object.__new__(FluxObservations)
    observations.samples = deque((SimpleNamespace(stamp_ns=i * TICK_NS), {}) for i in range(HISTORY))
    assert observations.window() == list(observations.samples)
    del observations.samples[3]
    assert observations.window() == []


def test_rig_request_keeps_measured_and_commanded_history_separate():
    pytest.importorskip("elbows_rt")
    from elbows_learn.deploy.flux.robotd import FLUX, TICK_NS, FluxObservations

    mapping = FLUX.mapping(np.ones(6), np.zeros(6), FLUX.joints)
    observations = object.__new__(FluxObservations)
    observations.samples = deque()
    for i in range(HISTORY):
        state = SimpleNamespace(stamp_ns=i * TICK_NS, q_meas=np.full(6, i), q_cmd=np.full(6, i + 1))
        frames = {k: SimpleNamespace(rgb=np.full((20, 20, 3), i, dtype=np.uint8)) for k in CAMERAS}
        observations.samples.append((state, frames))
    request = observations.make_request(mapping, frames, "reach", 30)
    np.testing.assert_array_equal(request["state"][:, 0], np.arange(HISTORY))
    np.testing.assert_array_equal(request["command_history"][:, 0], np.arange(HISTORY) + 1)
    batch = model_batch(request, "cpu")
    for camera in CAMERAS:
        pixels = batch[f"images.{camera}"][0, :, 0, 0, 0]
        np.testing.assert_array_equal(pixels[[0, -1]], [0, HISTORY - 1])


def test_executed_history_survives_settling_and_is_scoped_to_plan(monkeypatch):
    pytest.importorskip("elbows_rt")
    from elbows_learn.deploy.chunk_node import Observations
    from elbows_learn.deploy.flux.robotd import FLUX, TICK_NS, FluxObservations

    observations = object.__new__(FluxObservations)
    observations.samples = deque()
    observations.running_samples = deque()
    observations.cameras = dict.fromkeys(CAMERAS)
    monkeypatch.setattr(Observations, "poll", lambda self: None)
    mapping = FLUX.mapping(np.ones(6), np.zeros(6), FLUX.joints)

    def sample(tick, seq, mode):
        stamp = tick * TICK_NS
        observations.state = SimpleNamespace(
            stamp_ns=stamp, plan_seq=seq, mode=mode, q_meas=np.full(6, tick), q_cmd=np.full(6, tick + 1)
        )
        observations.frames = {
            k: SimpleNamespace(stamp_ns=stamp - 1, rgb=np.full((20, 20, 3), tick, dtype=np.uint8)) for k in CAMERAS
        }
        observations.poll()

    for tick in range(16):
        sample(tick, 7, "running")
    for tick in range(16, 40):
        sample(tick, 7, "hold")
    request, state, frames, stamp = observations.executed_request(7, mapping, "reach", 30, TICK_NS)
    np.testing.assert_array_equal(request["state"][:, 0], np.arange(8, 16))
    np.testing.assert_array_equal(request["command_history"][:, 0], np.arange(9, 17))
    assert state.stamp_ns == 15 * TICK_NS and stamp == frames["scene"].stamp_ns == state.stamp_ns - 1
    for camera in CAMERAS:
        pixels = model_batch(request, "cpu")[f"images.{camera}"][0, :, 0, 0, 0]
        np.testing.assert_array_equal(pixels[[0, -1]], [8, 15])
    sample(40, 8, "running")
    with pytest.raises(ValueError, match="missing running telemetry"):
        observations.executed_request(7, mapping, "reach", 30, TICK_NS)
    with pytest.raises(ValueError, match="lacks eight"):
        observations.executed_request(8, mapping, "reach", 30, TICK_NS)
