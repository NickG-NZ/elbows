"""Whole-chunk transport exercises the server adapter and real client together."""

import asyncio
import importlib
import logging
from pathlib import Path
from threading import Thread
from types import SimpleNamespace

import numpy as np
import pytest
from elbows_learn.deploy import protocol as shared_protocol
from elbows_learn.deploy.g05 import protocol as g05_protocol
from elbows_learn.deploy.g05.protocol import PolicyClient, pack, unpack
from elbows_learn.deploy.transport import ENCODING, decompress_request
from websockets.sync.server import serve


def test_one_request_per_chunk_uses_one_upstream_inference(monkeypatch):
    # The Modal image puts upstream.py and transport.py side by side in /opt/elbows.
    monkeypatch.syspath_prepend(str(Path(shared_protocol.__file__).parent))
    monkeypatch.syspath_prepend(str(Path(g05_protocol.__file__).parent))
    chunk_handler = importlib.import_module("upstream").chunk_handler
    observations = []

    class Inferencer:
        def infer_with_timing(self, obs_dicts):
            return [{}], {"prefill_ms": 1.5, "cot_generate_text_ms": 20.0}

    class Policy:
        def __init__(self, inferencer, processor, action_steps):
            self.inferencer = inferencer
            self.steps = action_steps
            self.step = 0

        @property
        def need_obs(self):
            return self.step % self.steps == 0

        async def get_action(self, observation):
            if self.need_obs:
                assert observation
                observations.append(observation)
                self.inferencer.infer([observation])
            else:
                assert observation == {}
            result = {"right_arm": np.full(6, self.step, dtype=np.float32)}
            self.step += 1
            return result, "Subtask: pick up the cube"

        def reset(self):
            self.step = 0

    upstream = SimpleNamespace(
        ChunkedPolicyWrapper=Policy,
        packb=lambda data: pack({**data, "request_encoding": ENCODING}) if "action_steps" in data else pack(data),
        unpackb=lambda data: unpack(decompress_request(data)),
        logger=logging.getLogger(__name__),
    )
    requests = []

    def handler(socket):
        class AsyncSocket:
            async def send(self, data):
                socket.send(data)

            def __aiter__(self):
                return self

            async def __anext__(self):
                try:
                    data = next(messages)
                except StopIteration:
                    raise StopAsyncIteration from None
                requests.append(data)
                return data

        messages = iter(socket)
        asyncio.run(chunk_handler(AsyncSocket(), Inferencer(), None, action_steps=3, upstream=upstream))

    with serve(handler, "127.0.0.1", 0) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        client = PolicyClient(f"ws://127.0.0.1:{server.socket.getsockname()[1]}")
        try:
            for chunk in range(2):
                actions = client.infer({"task": f"task {chunk}"})
                np.testing.assert_array_equal(actions[:, 0], np.arange(chunk * 3, chunk * 3 + 3))
                assert client.server_seconds >= 0
                assert client.server_timing_ms == {"prefill_ms": 1.5, "cot_generate_text_ms": 20.0}
                assert client.cot_text == "Subtask: pick up the cube"
        finally:
            client.close()
            server.shutdown()
            thread.join(timeout=2)
    assert len(requests) == 2
    assert observations == [{"task": "task 0"}, {"task": "task 1"}]


@pytest.mark.parametrize("actions", [np.zeros((2, 6)), np.zeros((3, 5)), np.full((3, 6), np.nan)])
def test_rejects_incomplete_or_invalid_chunks(actions):
    client = object.__new__(PolicyClient)
    client.steps = 3
    client.action_key = "right_arm"
    client.joint_count = 6
    client.metadata = {"action_format": "chunk-v1"}
    client.request = lambda _: {"action": {"right_arm": actions}, "need_obs": True}
    with pytest.raises(ValueError, match="complete finite"):
        client.infer({"task": "pick up cube"})
