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
