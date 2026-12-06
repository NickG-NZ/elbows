"""Hardware-free contract tests for the G0.5 adapter."""

from threading import Thread

import numpy as np
import pytest

try:
    import msgpack
    from elbows_learn.deploy.chunk_node import (
        constrain_actions,
        remaining_actions,
        require_fresh,
        setup_robot_name,
    )
    from elbows_learn.deploy.g05.protocol import PolicyClient, pack, unpack
    from elbows_learn.deploy.g05.robotd import G05, JOINTS
    from websockets.sync.server import serve
except ImportError:
    pytest.skip("requires the g05 extra", allow_module_level=True)


def test_upstream_numpy_wire_format():
    # Construct the server envelope directly, independently of our encoder.
    expected = np.array([1.0, 2.0], dtype="<f4")
    wire = msgpack.packb(
        {"action": {"right_arm": {"__ndarray__": True, "data": expected.tobytes(), "shape": [2], "dtype": "<f4"}}}
    )
    np.testing.assert_array_equal(unpack(wire)["action"]["right_arm"], expected)
    image = np.arange(18, dtype=np.uint8).reshape(2, 3, 3).transpose(2, 0, 1)
    np.testing.assert_array_equal(unpack(pack({"image": image}))["image"], image)
    with pytest.raises(ValueError, match="dtype"):
        unpack(msgpack.packb({"__ndarray__": True, "dtype": "O", "shape": [1], "data": bytes(8)}))


@pytest.mark.parametrize("compressed", [False, True])
def test_cached_server_steps_become_chunk(compressed):
    from elbows_learn.deploy.transport import ENCODING, decompress_request

    requests = []

    def handler(socket):
        metadata = {"action_steps": 3}
        if compressed:
            metadata["request_encoding"] = ENCODING
        socket.send(pack(metadata))
        for chunk in range(2):
            for step in range(3):
                payload = socket.recv()
                requests.append(unpack(decompress_request(payload) if compressed else payload))
                socket.send(
                    pack(
                        {
                            "action": {"right_arm": np.full(6, chunk * 10 + step, dtype=np.float32)},
                            "need_obs": step == 2,
                        }
                    )
                )

    with serve(handler, "127.0.0.1", 0) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        client = PolicyClient(f"ws://127.0.0.1:{server.socket.getsockname()[1]}")
        try:
            for chunk in range(2):
                result = client.infer({"task": "pick up the cube"})
                np.testing.assert_array_equal(result[:, 0], np.arange(3) + chunk * 10)
        finally:
            client.close()
            server.shutdown()
            thread.join(timeout=2)
    assert requests == [{"task": "pick up the cube"}, {}, {}, {"task": "pick up the cube"}, {}, {}]


def test_mapping_includes_independent_gripper_scale():
    mapping = G05.mapping([57, -57, 57, 57, 57, 100], [0, 90, 90, 0, 0, -10], JOINTS)
    robot = np.array([0, -0.5, 0.5, 0, 0, 0.2])
    model = mapping.to_model(robot)
    assert model[-1] == 10
    np.testing.assert_allclose(mapping.to_robot(model[None], robot)[0], robot, atol=1e-6)
    with pytest.raises(ValueError):
        G05.mapping([0] * 6, [0] * 6, JOINTS)


def test_plans_preserve_other_joints_and_bound_motion():
    mapping = G05.mapping(np.ones(6), np.zeros(6), [*reversed(JOINTS), "extra"])
    command = np.zeros(7)
    command[-1] = 0.7
    actions = mapping.to_robot(np.ones((4, 6)), command)
    waypoints = constrain_actions(actions, command, np.full(7, -2), np.full(7, 2), 0.05)
    np.testing.assert_allclose(waypoints[:, -1], 0.7)
    assert np.max(np.abs(np.diff(waypoints, axis=0))) <= 0.050001
    np.testing.assert_allclose(waypoints[0], command)
    clipped = constrain_actions(
        np.array([[-1.76858, 1.55, 0.1]]),
        np.array([-1.8, 1.57, 0.0]),
        np.array([-1.76, -1.74, -2]),
        np.array([1.7, 1.54, 2]),
        0.05,
    )
    np.testing.assert_allclose(clipped[0], [-1.76, 1.54, 0.0])
    np.testing.assert_allclose(clipped[1], [-1.76, 1.54, 0.05])
    with pytest.raises(ValueError, match="invalid"):
        constrain_actions(actions * np.nan, command, np.full(7, -2), np.full(7, 2), 0.05)


@pytest.mark.parametrize("stamps,now", [([0, 90], 100), ([101, 90], 100), ([30, 90], 100), ([80, 99], 100)])
def test_stale_future_and_unsynchronized_observations_rejected(stamps, now):
    with pytest.raises(ValueError):
        require_fresh(stamps, now, max_age_ns=30, max_skew_ns=10)
    require_fresh([90, 95], 100, max_age_ns=30, max_skew_ns=10)


def test_actions_elapsed_during_inference_are_skipped():
    actions = np.arange(8, dtype=np.float32)[:, None].repeat(6, axis=1)
    assert np.array_equal(remaining_actions(actions, 1_000, 1_000, 10), actions)
    assert remaining_actions(actions, 1_000, 1_031, 10)[0, 0] == 3  # rounds to the nearest step
    assert len(remaining_actions(actions, 1_000, 1_200, 10)) == 0
    with pytest.raises(ValueError):
        remaining_actions(actions, 1_000, 999, 10)


@pytest.mark.parametrize("execute", [False, True])
@pytest.mark.parametrize("stop_start", [False, True])
@pytest.mark.parametrize("single_chunk", [False, True])
@pytest.mark.parametrize("stale", [False, True])
@pytest.mark.parametrize("frozen_cameras", [False, True])
def test_runner_reads_topics_and_publishes_only_when_requested(
    tmp_path, monkeypatch, execute, stale, frozen_cameras, stop_start, single_chunk
):
    import time
    from types import SimpleNamespace

    from elbows_learn.deploy import chunk_node
    from elbows_learn.deploy.chunk_node import clock_ns, run
    from elbows_learn.deploy.g05 import robotd as g05
    from elbows_learn.deploy.g05.robotd import G05, JOINTS

    config = tmp_path / "setup.toml"
    config.write_text("""[robotd]
joints = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
[robotd.plan]
q_min = [-2, -2, -2, -2, -2, -2]
q_max = [2, 2, 2, 2, 2, 2]
[policies.g05]
frequency = 100
[policies.g05.cameras]
exterior = "scene"
wrist_right = "wrist"
[policies.g05.mapping]
verified = true
scale = [2, 2, 2, 2, 2, 2]
offset = [0, 0, 0, 0, 0, 0]
""")
    if stop_start:
        config.write_text(
            config.read_text().replace("frequency = 100", 'frequency = 100\nexecution_mode = "stop_start"')
        )
    if single_chunk and stop_start and not stale:
        config.write_text(config.read_text().replace("frequency = 100", "frequency = 100\nmax_observation_skew = 0.3"))
    if stale:
        config.write_text(config.read_text().replace("[robotd.plan]", "[robotd.plan]\nmax_obs_age_ms = 8"))
    plans, calls, requests, diagnostics, predictions = [], [], [], [], []
    from threading import get_ident

    main_thread = get_ident()

    class Node:
        def __init__(self, *args):
            pass

        def log(self, severity, message, *, target, fields):
            assert get_ident() == main_thread, "node diagnostics must stay off the inference worker"
            diagnostics.append({"severity": severity, "message": message, "target": target, **fields})

        def call(self, service):
            calls.append(service)
            if service == "describe":
                return {"joints": JOINTS, "cameras": ["scene", "wrist"]}
            return {"ok": True, "message": "holding"}

        def subscriber(self, topic):
            if topic.startswith("camera/"):
                assert topic in ("camera/scene", "camera/wrist")
                frozen_stamp = clock_ns()
                return SimpleNamespace(
                    latest=lambda: SimpleNamespace(
                        stamp_ns=frozen_stamp if frozen_cameras else clock_ns(),
                        rgb=np.zeros((4, 5, 3), dtype=np.uint8),
                    )
                )
            assert topic == "state"
            return SimpleNamespace(
                latest=lambda: SimpleNamespace(
                    stamp_ns=clock_ns(),
                    q_cmd=np.zeros(6),
                    q_meas=np.zeros(6),
                    plan_seq=plans[-1].seq if plans else 0,
                    plans_rejected=0,
                    mode="hold",
                )
            )

        def publisher(self, topic):
            if topic == "policy_prediction":
                return SimpleNamespace(publish=predictions.append)
            calls.append("publisher")
            assert topic == "plan"
            return SimpleNamespace(publish=plans.append)

    class Client:
        steps = 8

        def __init__(self, url, timeout):
            assert timeout == 600

        def infer(self, request):
            requests.append(request)
            time.sleep(0.01)
            return np.full((8, 6), 0.1, dtype=np.float32)

        def close(self):
            pass

    monkeypatch.setattr(chunk_node, "Node", Node)
    monkeypatch.setattr(g05, "PolicyClient", Client)

    def warm_up(*args):
        assert "publisher" not in calls
        calls.append("warmup")
        return 0.0

    def confirm(prompt):
        assert "warmup" in calls
        assert "publisher" not in calls
        calls.append("confirmed")
        return ""

    monkeypatch.setattr(chunk_node, "warm_up", warm_up)
    monkeypatch.setattr("builtins.input", confirm)
    args = SimpleNamespace(
        setup=tmp_path,
        execute=execute,
        duration=0.2 if single_chunk and stop_start and not stale else 0.08,
        robot="test",
        server="ws://test",
        server_timeout=600,
        chunks=1 if single_chunk and stop_start else None,
        task="pick up cube",
    )
    if execute and stale:
        with pytest.raises(ValueError, match="deadline|too late|stale"):
            run(args, G05)
        assert plans == []
        assert len(requests) <= 1  # never retry an armed request that missed its deadline
        assert "hold" in calls
        return
    if frozen_cameras and stale:
        with pytest.raises(ValueError, match="stale"):  # a frozen camera soon exceeds the 8 ms age limit
            run(args, G05)
        assert any(event["event"] == "observations_invalid" for event in diagnostics)
        assert diagnostics[-1]["event"] == "policy_stopped"
        assert diagnostics[-1]["reason"] == "error"
        return
    run(args, G05)
    if single_chunk and stop_start and not stale:
        assert len(predictions) == 1
        assert len(plans) == int(execute)
        assert any(event["event"] == "chunk_limit_reached" for event in diagnostics)
    assert requests
    if frozen_cameras or (stop_start and not stale):
        assert len(requests) == 1  # a camera frame is never sent twice
    else:
        assert len(requests) > 1  # replans back to back
    assert requests[0]["images"]["exterior"].shape == (3, 4, 5)
    assert requests[0]["state"]["right_arm"].shape == (6,)
    assert predictions
    np.testing.assert_allclose(predictions[0]["actions"], np.full((8, 6), 0.1))
    np.testing.assert_allclose(predictions[0]["context"]["robot_targets"], np.full((8, 6), 0.05))
    configured = next(event for event in diagnostics if event["event"] == "policy_configured")
    assert configured["model_joints"] == JOINTS
    assert predictions[0]["run_id"] == configured["prediction_run_id"]
    assert predictions[0]["context"]["q_meas"] == [0] * 6
    assert not list(tmp_path.glob("*.jsonl"))
    assert diagnostics[0]["event"] == "policy_starting"
    assert diagnostics[-1]["event"] == "policy_stopped"
    assert diagnostics[-1]["reason"] == "completed"
    completed = [event for event in diagnostics if event["event"] == "inference_completed"]
    assert completed and completed[0]["inference_ms"] > 0
    assert completed[0]["camera_stamps"].keys() == {"exterior", "wrist_right"}
    assert completed[0]["prediction_seq"] == predictions[0]["prediction_seq"]
    if stale:
        assert all(p["context"]["outcome"] == "stale" for p in predictions)
        assert all("plan" not in p["context"] for p in predictions)
        assert any(
            event["event"] == "prediction_dropped" and event["reason"] == "stale" and event["severity"] == "warn"
            for event in diagnostics
        )
    else:
        plan_events = [event for event in diagnostics if event["event"] in ("plan_published", "plan_dry_run")]
        assert plan_events
        assert predictions[0]["context"]["outcome"] == ("published" if execute else "dry_run")
        assert plan_events[0]["event"] == ("plan_published" if execute else "plan_dry_run")
        assert plan_events[0]["plan_seq"] == predictions[0]["context"]["plan"]["seq"]
    assert ("publisher" in calls) is execute
    assert ("hold" in calls) is execute
    assert "enable" not in calls
    if execute and not stale:
        assert plans
        assert plans[0].obs_stamp_ns < plans[0].t0_ns  # original inference stamp retained
        # 10 ms steps: actions elapsed during inference are skipped, current command is waypoint 0.
        elapsed_steps = round((plans[0].t0_ns - plans[0].obs_stamp_ns) / 10_000_000)
        assert plans[0].waypoints.shape == (9 if stop_start else 9 - elapsed_steps, 6)
    else:
        assert plans == []


def test_setup_uses_robotd_limits_in_policy_joint_order(tmp_path):
    from elbows_learn.deploy.chunk_node import load_setup
    from elbows_learn.deploy.g05.robotd import G05, JOINTS

    path = tmp_path / "setup.toml"
    path.write_text("""[robotd]
joints = ['gripper', 'wrist_roll', 'wrist_flex', 'elbow_flex', 'shoulder_lift', 'shoulder_pan']
[robotd.plan]
q_min = [-1, -2, -3, -4, -5, -6]
q_max = [1, 2, 3, 4, 5, 6]
max_obs_age_ms = 200
[robotd.safety]
max_speed_rad_s = 0.3
[policies.g05]
frequency = 15
""")
    config, limits = load_setup(tmp_path, G05)
    assert len(JOINTS) == 6
    assert config["frequency"] == 15
    np.testing.assert_array_equal(limits["lower"], [-6, -5, -4, -3, -2, -1])
    np.testing.assert_array_equal(limits["upper"], [6, 5, 4, 3, 2, 1])
    assert limits["max_speed"] == 0.3
    assert limits["max_observation_age"] == pytest.approx(0.18)
    _, from_file = load_setup(path, G05)
    np.testing.assert_array_equal(from_file["upper"], limits["upper"])


@pytest.mark.parametrize(
    ("url", "authenticated"),
    [("wss://elbows-g05-serve.modal.run", True), ("wss://example.com", False), ("ws://localhost:8765", False)],
)
def test_modal_credentials_only_sent_to_secure_modal_endpoint(monkeypatch, url, authenticated):
    from elbows_learn.deploy import protocol as shared_protocol

    monkeypatch.setenv("MODAL_KEY", "test-key")
    monkeypatch.setenv("MODAL_SECRET", "test-secret")
    captured = {}

    class Socket:
        def recv(self, **kwargs):
            return pack({"action_steps": 32})

        def close(self):
            pass

    def connect(url, **kwargs):
        captured.update(kwargs)
        return Socket()

    monkeypatch.setattr(shared_protocol, "connect", connect)
    client = PolicyClient(url)
    client.close()
    assert captured["additional_headers"] == (
        {"Modal-Key": "test-key", "Modal-Secret": "test-secret"} if authenticated else {}
    )


def test_modal_compression_preserves_full_camera_observation():
    from elbows_learn.deploy.transport import MAX_MESSAGE_BYTES, compress_request, decompress_request

    rng = np.random.default_rng(42)
    observation = {
        "images": {
            "exterior": rng.integers(0, 256, (3, 480, 640), dtype=np.uint8),
            "wrist_right": rng.integers(0, 256, (3, 480, 640), dtype=np.uint8),
            "wrist_left": np.zeros((3, 480, 640), dtype=np.uint8),
        }
    }
    raw = pack(observation)
    assert len(raw) > MAX_MESSAGE_BYTES
    compressed = compress_request(raw)
    assert len(compressed) < MAX_MESSAGE_BYTES
    assert decompress_request(compressed) == raw
    assert decompress_request(raw) == raw


def test_compressed_observation_rejects_truncation_and_expansion():
    import zlib

    from elbows_learn.deploy.transport import MAX_OBSERVATION_BYTES, PREFIX, compress_request, decompress_request

    with pytest.raises(ValueError, match="invalid"):
        decompress_request(compress_request(b"observation")[:-1])
    with pytest.raises(ValueError, match="8 MiB"):
        decompress_request(PREFIX + zlib.compress(bytes(MAX_OBSERVATION_BYTES + 1)))


def test_mapping_reorders_both_directions_and_preserves_unmapped_commands():
    names = ["extra", *reversed(JOINTS)]
    mapping = G05.mapping([2, -3, 4, -5, 6, 100], [1, 2, 3, 4, 5, -10], names)
    state = np.array([0.7, 0.2, 0.1, 0.3, 0.4, 0.5, 0.6])
    expected = state[[6, 5, 4, 3, 2, 1]] * mapping.scale + mapping.offset
    np.testing.assert_allclose(mapping.to_model(state), expected)
    command = state.copy()
    command[0] = 0.9
    result = mapping.to_robot(np.stack([expected, expected + mapping.scale]), command)
    np.testing.assert_allclose(result[0, 1:], state[1:], atol=1e-6)
    np.testing.assert_allclose(result[1, 1:], state[1:] + 1, atol=1e-6)
    np.testing.assert_allclose(result[:, 0], 0.9)
    for names in [JOINTS[:-1], [*JOINTS, JOINTS[0]]]:
        with pytest.raises(ValueError, match="unique|has no joints"):
            G05.mapping(np.ones(6), np.zeros(6), names)


def test_stop_start_rejects_motion_or_loss_of_hold():
    from types import SimpleNamespace

    from elbows_learn.deploy.chunk_node import require_stationary

    observed = SimpleNamespace(q_meas=np.zeros(6), mode="hold")
    current = SimpleNamespace(q_meas=np.full(6, np.deg2rad(1)), mode="hold")
    require_stationary(observed, current, require_hold=True)
    current.q_meas[0] = np.deg2rad(3)
    with pytest.raises(ValueError, match="moved"):
        require_stationary(observed, current, require_hold=True)
    current.q_meas[:] = 0
    current.mode = "running"
    with pytest.raises(ValueError, match="left Hold"):
        require_stationary(observed, current, require_hold=True)


def test_robot_name_comes_from_the_setup(tmp_path):
    (tmp_path / "setup.toml").write_text('[robotd]\nname = "arm"\njoints = []\n')
    assert setup_robot_name(tmp_path) == "arm"
    (tmp_path / "setup.toml").write_text("[robotd]\njoints = []\n")
    assert setup_robot_name(tmp_path / "setup.toml") is None
