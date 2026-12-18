import json

import numpy as np
from prepare_local import prepare
from rollout import BASKET
from varied_eval import paired_cases
from varied_pickup import sample_case


def test_matched_edits_preserve_scene_and_target():
    case = sample_case(501030001, 3)
    target = min(case["objects"], key=lambda n: np.linalg.norm(np.array(case["objects"][n][:2]) - BASKET))
    case["target"] = target
    variants = paired_cases(case)
    moved, rotated = variants["moved"], variants["rotated"]
    assert moved["initial_q"] == rotated["initial_q"] == case["initial_q"]
    assert moved["colors"] == rotated["colors"] == case["colors"]
    for n in case["objects"]:
        if n != target:
            assert moved["objects"][n] == rotated["objects"][n] == case["objects"][n]
    m, r, o = (np.array(v["objects"][target]) for v in (moved, rotated, case))
    np.testing.assert_allclose(np.linalg.norm(m[:2] - o[:2]), 0.035)
    np.testing.assert_allclose(r[:2], o[:2])
    np.testing.assert_allclose(np.cos(2 * (r[2] - o[2])), 0.5)


def test_local_command_and_camera_are_causal(tmp_path):
    ticks = np.rint(np.arange(25) * 1e9 / 30).astype("int64")
    q = np.repeat(np.arange(25)[:, None], 6, 1)
    rgb = np.broadcast_to(np.arange(25, dtype=np.uint8)[:, None, None, None], (25, 4, 4, 3))
    source = tmp_path / "capture.npz"
    output = tmp_path / "train.npz"
    cfg = tmp_path / "rig.json"
    np.savez(source, rgb=rgb, q=q, cmd=q + 5, stamp_ns=ticks, image_stamp_ns=ticks + 2_000_000)
    cfg.write_text(
        json.dumps(
            {
                "settings": {
                    "scale": [2] * 6,
                    "offset": [3] * 6,
                    "joints": ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"],
                }
            }
        )
    )
    prepare(source, cfg, output)
    with np.load(output) as prepared:
        assert np.all(prepared["source_camera_ns"] <= prepared["stamp_ns"])
        assert np.all(prepared["source_state_ns"] <= prepared["stamp_ns"])
        np.testing.assert_array_equal(prepared["action"] - prepared["state"], np.full((24, 6), 10))
        np.testing.assert_array_equal(prepared["rgb"][:, 0, 0, 0], np.arange(24))


def test_dual_camera_recovery_uses_learner_history_and_expert_labels(tmp_path):
    import torch
    from varied_bc import CameraPolicy, Episodes, load_policy

    ticks = 20
    split = tmp_path / "train"
    split.mkdir()
    front = np.broadcast_to(np.arange(ticks, dtype=np.uint8)[:, None, None, None], (ticks, 96, 128, 3)).copy()
    q = np.broadcast_to(np.arange(ticks, dtype=np.float32)[:, None], (ticks, 6)).copy()
    cmd = q + 2
    active = np.vstack([q[0], cmd[:-1]])
    np.savez(split / "test.npz", rgb=front, rgb_wrist=front + 50, q=q, command=cmd, active=active)
    scene = {
        "split": "train",
        "file": "test.npz",
        "ticks": ticks,
        "expert_start_tick": 10,
        "objects": {"blue": [0.2, 0.0, 0.0]},
        "target": "blue",
    }
    data = Episodes(tmp_path, [scene], "cpu", wrist=True)
    idx = torch.tensor([0])
    first, live, history = data.batch(idx)
    assert data.tick.tolist() == list(range(10, ticks))
    assert first[0, 0, 0].tolist() == [0, 0, 0, 50, 50, 50]
    assert live[0, 0, 0].tolist() == [10, 10, 10, 60, 60, 60]
    assert history[0, :, 0].tolist() == [3, 7, 10]
    assert data.delta[0, 0, 0].item() == 2
    for wrist in (False, True):
        policy = CameraPolicy(torch.zeros(12), torch.ones(12), torch.ones(6), wrist=wrist)
        path = tmp_path / "policy.pt"
        torch.save({"state": policy.state_dict(), **({"wrist": True} if wrist else {})}, path)
        model = load_policy(path)
        channels = 6 if wrist else 3
        with torch.no_grad():
            pred, pose = model(first[..., :channels], live[..., :channels], history)
        assert pred.shape == (1, 10, 6) and pose.shape == (1, 4)
