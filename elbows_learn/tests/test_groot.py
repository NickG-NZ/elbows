"""Hardware-free contract tests for the GR00T server wrapper, client and robotd node."""

import asyncio
import importlib
import io
import time
from pathlib import Path
from threading import Event, Thread
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("msgpack")
pytest.importorskip("websockets")

from elbows_learn.deploy import chunk_node
from elbows_learn.deploy import protocol as shared_protocol
from elbows_learn.deploy.groot import robotd as groot

STEPS = 16


@pytest.fixture
def policy_server(monkeypatch):
    """The Modal-side wrapper, imported the way its image lays files out (beside transport.py)."""
    monkeypatch.syspath_prepend(str(Path(shared_protocol.__file__).parent))
    monkeypatch.syspath_prepend(str(Path(groot.__file__).parent))
    return importlib.import_module("policy_server")


class FakePolicy:
    """Upstream Gr00tPolicy's interface: batched (B, T, ...) inputs, absolute (B, T, D) actions."""

    def __init__(self):
        self.observations = []
        self.resets = 0

    def get_action(self, observation):
        self.observations.append(observation)
        state = np.concatenate([observation["state"]["single_arm"], observation["state"]["gripper"]], axis=-1)
        chunk = np.repeat(state[:, :1], STEPS, axis=1) + np.arange(STEPS, dtype=np.float32)[None, :, None]
        return {"single_arm": chunk[..., :5], "gripper": chunk[..., 5:]}, {}

    def reset(self):
        self.resets += 1
        return {}


def observation(height=48, width=64):
    return {
        "images": {camera: np.full((height, width, 3), 7, dtype=np.uint8) for camera in ("front", "wrist")},
        "state": np.arange(6, dtype=np.float32),
        "task": "stack the cubes",
    }


def test_server_batches_inputs_the_way_upstream_checks_them(policy_server):
    model_input = policy_server.model_observation(observation())
    assert model_input["video"]["front"].shape == (1, 1, 48, 64, 3)
    assert model_input["video"]["front"].dtype == np.uint8
    assert model_input["state"]["single_arm"].shape == (1, 1, 5)
    assert model_input["state"]["gripper"].shape == (1, 1, 1)
    assert model_input["state"]["single_arm"].dtype == np.float32
    assert model_input["language"] == {"annotation.human.task_description": [["stack the cubes"]]}


@pytest.mark.parametrize(
    "change",
    [
        {"images": {"front": np.zeros((4, 4, 3), dtype=np.uint8)}},
        {"images": {"front": np.zeros((4, 4, 3), dtype=np.float32), "wrist": np.zeros((4, 4, 3), dtype=np.uint8)}},
        {"images": {"front": np.zeros((3, 4, 4), dtype=np.uint8), "wrist": np.zeros((4, 4, 3), dtype=np.uint8)}},
        {"state": np.zeros(5, dtype=np.float32)},
        {"state": np.full(6, np.nan, dtype=np.float32)},
        {"task": " "},
    ],
)
def test_server_rejects_malformed_observations(policy_server, change):
    with pytest.raises(ValueError):
        policy_server.model_observation({**observation(), **change})


def test_server_decodes_jpeg_images(policy_server):
    rgb = np.zeros((48, 64, 3), dtype=np.uint8)
    rgb[:, 32:] = (200, 30, 30)
    model_input = policy_server.model_observation({**observation(), "images": {"front": groot.jpeg(rgb), "wrist": rgb}})
    front = model_input["video"]["front"][0, 0]
    assert front.shape == (48, 64, 3) and front.dtype == np.uint8
    assert np.abs(front.astype(int) - rgb).mean() < 3  # quality 90 stays close to the original
    with pytest.raises(ValueError, match="JPEG"):
        policy_server.model_observation({**observation(), "images": {"front": b"not an image", "wrist": rgb}})


def test_server_joins_arm_and_gripper_actions(policy_server):
    arm = np.arange(STEPS * 5, dtype=np.float32).reshape(1, STEPS, 5)
    gripper = np.full((1, STEPS, 1), 50, dtype=np.float32)
    chunk = policy_server.chunk_from({"single_arm": arm, "gripper": gripper})
    assert chunk.shape == (STEPS, 6)
    np.testing.assert_array_equal(chunk[:, :5], arm[0])
    np.testing.assert_array_equal(chunk[:, 5], 50)
    with pytest.raises(ValueError):
        policy_server.chunk_from({"single_arm": arm, "gripper": np.full((1, STEPS, 1), np.inf, dtype=np.float32)})


@pytest.fixture
def running_server(policy_server):
    """Serve FakePolicy through the real connection handler on a local port."""
    import websockets

    policy = FakePolicy()
    ready, stop = Event(), Event()
    address = {}

    async def main():
        lock = asyncio.Lock()

        async def handler(websocket):
            await policy_server.serve_connection(websocket, policy, STEPS, lock)

        async with websockets.serve(handler, "127.0.0.1", 0, max_size=policy_server.MAX_MESSAGE_BYTES) as server:
            address["url"] = f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}"
            ready.set()
            while not stop.is_set():
                await asyncio.sleep(0.01)

    thread = Thread(target=asyncio.run, args=(main(),), daemon=True)
    thread.start()
    assert ready.wait(5)
    yield address["url"], policy
    stop.set()
    thread.join(5)


def test_client_gets_one_absolute_chunk_per_compressed_observation(running_server):
    url, policy = running_server
    client = groot.GrootClient(url, timeout=5)
    try:
        assert client.steps == STEPS
        assert client.metadata["request_encoding"] == "zlib-v1"
        actions = client.infer(observation())
        jpeg_request = {**observation(), "images": {k: groot.jpeg(v) for k, v in observation()["images"].items()}}
        assert client.infer(jpeg_request).shape == (STEPS, 6)
        assert actions.shape == (STEPS, 6)
        np.testing.assert_allclose(actions[:, 0], np.arange(STEPS))  # state[0] = 0 plus the step
        assert client.server_seconds is not None and client.server_seconds >= 0
        assert client.request({"__reset__": True}) == {"__reset__": True}
        assert policy.resets == 1
        with pytest.raises(RuntimeError, match="images must contain"):
            client.infer({**observation(), "images": {}})
        # The connection survives a rejected request.
        assert client.infer(observation()).shape == (STEPS, 6)
    finally:
        client.close()
    assert len(policy.observations) == 3


def test_client_refuses_a_server_for_another_model(monkeypatch):
    class Socket:
        closed = False

        def recv(self, **kwargs):
            return shared_protocol.pack(
                {"action_steps": STEPS, "action_format": "chunk-v1", "joints": ["a"], "cameras": ["front", "wrist"]}
            )

        def close(self):
            Socket.closed = True

    monkeypatch.setattr(shared_protocol, "connect", lambda url, **kwargs: Socket())
    with pytest.raises(ValueError, match="different model"):
        groot.GrootClient("ws://test")
    assert Socket.closed


def test_node_sends_hwc_frames_and_mapped_state_in_dry_run(tmp_path, monkeypatch):
    (tmp_path / "setup.toml").write_text("""[robotd]
joints = ["gripper", "shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
[robotd.plan]
q_min = [-2, -2, -2, -2, -2, -2]
q_max = [2, 2, 2, 2, 2, 2]
[policies.groot.cameras]
front = "scene"
wrist = "wrist"
[policies.groot.mapping]
verified = false
scale = [10, 10, 10, 10, 10, 10]
offset = [0, 90, 90, 0, 0, 0]
""")
    robot_joints = ["gripper", *groot.JOINTS[:-1]]
    requests, predictions, calls = [], [], []

    class Node:
        def __init__(self, robot, name):
            assert name == "groot-policy"

        def log(self, *args, **kwargs):
            pass

        def call(self, service):
            calls.append(service)
            return {"joints": robot_joints, "cameras": ["scene", "wrist"]}

        def subscriber(self, topic):
            def latest():
                stamp = chunk_node.clock_ns()
                if topic.startswith("camera/"):
                    return SimpleNamespace(stamp_ns=stamp, rgb=np.zeros((4, 5, 3), dtype=np.uint8))
                q = np.array([0.5, 0.1, 0.2, 0.3, 0.4, 0.0])  # robotd order: gripper first
                return SimpleNamespace(stamp_ns=stamp, q_meas=q, q_cmd=q, mode="disabled", plan_seq=0, plans_rejected=0)

            return SimpleNamespace(latest=latest)

        def publisher(self, topic):
            assert topic == "policy_prediction", "dry run must not publish plans"
            return SimpleNamespace(publish=predictions.append)

    class Client:
        steps = STEPS

        def infer(self, request):
            requests.append(request)
            time.sleep(0.01)
            return np.tile(request["state"], (STEPS, 1))

        def close(self):
            pass

    monkeypatch.setattr(chunk_node, "Node", Node)
    monkeypatch.setattr(groot, "GrootClient", lambda url, timeout: Client())
    args = SimpleNamespace(
        setup=tmp_path,
        execute=False,
        duration=0.1,
        robot="test",
        server="ws://test",
        server_timeout=600,
        chunks=None,
        task="stack the cubes",
    )
    chunk_node.run(args, groot.GROOT)
    assert calls == ["describe"]  # never enables or holds in a dry run
    assert requests and predictions
    request = requests[0]
    assert set(request) == {"images", "state", "task"}
    assert isinstance(request["images"]["front"], bytes) and request["images"]["front"][:2] == b"\xff\xd8"  # JPEG
    np.testing.assert_allclose(request["state"], [1, 92, 93, 4, 0, 5])  # model order, scale 10, offsets
    assert predictions[0]["dt_ns"] == round(1e9 / 30)  # GR00T's default control rate
    # Holding the measured pose maps back to it, gripper included.
    np.testing.assert_allclose(predictions[0]["context"]["robot_targets"][0], [0.5, 0.1, 0.2, 0.3, 0.4, 0.0])


def test_execution_requires_a_verified_mapping(tmp_path, monkeypatch):
    (tmp_path / "setup.toml").write_text("""[robotd]
joints = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
[policies.groot.cameras]
front = "scene"
wrist = "wrist"
[policies.groot.mapping]
verified = false
scale = [1, 1, 1, 1, 1, 1]
offset = [0, 0, 0, 0, 0, 0]
""")
    monkeypatch.setattr(chunk_node, "Node", lambda *args: SimpleNamespace(log=lambda *a, **k: None))
    args = SimpleNamespace(setup=tmp_path, execute=True, robot="test", task="t", duration=1, chunks=None)
    with pytest.raises(ValueError, match="verified"):
        chunk_node.run(args, groot.GROOT)


def test_sim_plays_chunks_through_the_rig_mapping(tmp_path, monkeypatch):
    pytest.importorskip("mujoco")
    from elbows_learn.deploy import chunk_sim

    (tmp_path / "setup.toml").write_text("""[robotd]
joints = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
[robotd.plan]
q_min = [-2, -1.76, -1.74, -1.71, -2.8, -0.2]
q_max = [2, 1.7, 1.54, 1.71, 2.9, 1.9]
[policies.groot]
settle_seconds = 0.1
[policies.groot.cameras]
front = "scene_camera"
wrist = "wrist_camera"
[policies.groot.mapping]
verified = false
scale = [57.3, -57.3, 57.3, 57.3, 57.3, 57.3]
offset = [0, 90, 90, 0, 0, 0]
""")
    requests = []

    class Client:
        server_seconds = 0.0

        def infer(self, request):
            requests.append(request)
            target = request["state"].copy()
            target[0] += 10  # pan 10 degrees
            return np.tile(target, (STEPS, 1)).astype(np.float32)

        def close(self):
            pass

    monkeypatch.setattr(chunk_sim, "IMAGE_SIZE", (64, 48))
    monkeypatch.setattr(groot, "GrootClient", lambda url, timeout: Client())
    arguments = SimpleNamespace(
        policy="groot", setup=tmp_path, server="ws://test", server_timeout=1, task="t", chunks=2,
        start=chunk_sim.REST_POSE, out=tmp_path / "run",
    )  # fmt: skip
    summary = chunk_sim.run(arguments)
    assert len(requests) == 2
    from PIL import Image

    assert Image.open(io.BytesIO(requests[0]["images"]["front"])).size == (64, 48)
    # Model-space state: rest pose through the mapping (shoulder lift negated, +90 offsets).
    np.testing.assert_allclose(
        requests[0]["state"][:3], [0, -1.7 * -57.3 + 90, 1.5 * 57.3 + 90], atol=3
    )  # servos sag slightly under gravity
    assert requests[1]["state"][0] > 5  # the arm panned toward the first chunk's target
    assert summary["chunks"] == 2
    assert (tmp_path / "run" / "video.mp4").is_file()
    assert len((tmp_path / "run" / "chunks.jsonl").read_text().splitlines()) == 2
