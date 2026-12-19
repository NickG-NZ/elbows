"""Synthetic camera with a non-centred principal point and distorted raw pixels."""

from __future__ import annotations

import time
import tomllib
import xml.etree.ElementTree as ET
from dataclasses import replace
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import tomli_w
from hardware.camera_calibration import (
    BOARD,
    CORNERS,
    CameraCalibration,
    board_image,
    detect,
    fit_extrinsics,
    fit_intrinsics,
    verify,
)
from hardware.camera_capture import camera_setup, mark_table, next_frames
from hardware.camera_cli import check_settings, write_board
from hardware.so101.camera import DEVICE, PIVOT_MM, RIG, calibrated_xml

from hardware import Setup

SETTINGS = {"driver": "uvc", "name": "synthetic", "width": 640, "height": 480, "fps": 30}
K = np.array([[590.0, 0, 315.0], [0, 600.0, 247.0], [0, 0, 1]])
DIST = np.array([-0.12, 0.04, 0.001, -0.002, 0.015])
POSITION = np.array([0.6, 0, 0.6])
ROTATION = np.array([[0, 0.8, -0.6], [1, 0, 0], [0, -0.6, -0.8]])
SQUARE = 30.0
SCENE = RIG.parents[2] / "elbows_sim/src/elbows_sim/scenes/arm_tabletop_roll.xml"


def project(xyz_mm):
    return cv2.projectPoints(np.array(xyz_mm, float) / 1000, ROTATION.T, -ROTATION.T @ POSITION, K, DIST)[0].reshape(
        -1, 2
    )


@pytest.fixture(scope="module")
def views():
    rng = np.random.default_rng(123)
    result = []
    for u in np.linspace(133, 507, 5):
        for v in np.linspace(105, 375, 5):
            rvec = rng.uniform(-0.6, 0.6, 3)
            z = rng.uniform(0.49, 0.77)
            centre = np.linalg.solve(K, [u, v, 1]) * z
            xyz = (CORNERS - [3.5, 2.5, 0]) * SQUARE / 1000
            result.append(cv2.projectPoints(xyz, rvec, centre, K, DIST)[0].reshape(-1, 2))
    return result


@pytest.fixture(scope="module")
def lens(views):
    bad = views[10].copy()
    bad[2] += 7
    return fit_intrinsics(DEVICE, SETTINGS, [*views, bad], SQUARE, "fixed", "native")


@pytest.fixture(scope="module")
def placements():
    # Generate independently from the known board layout. Screen down runs toward the robot's right.
    board = np.array([[x * SQUARE, -y * SQUARE, 0] for y in range(1, 5) for x in range(1, 7)])
    return [(origin, project(board + origin)) for origin in np.array([[30, 220, 8], [110, 80, 8], [50, -70, 8]])]


@pytest.fixture(scope="module")
def pose(lens, placements):
    return fit_extrinsics(lens, placements, SQUARE)


def test_board_image_detection_and_scale(tmp_path):
    write_board(tmp_path)
    assert "data:image/png;base64," in (tmp_path / "board.html").read_text()
    image = cv2.imread(str(tmp_path / "board.png"))
    np.testing.assert_array_equal(image, board_image())
    detector = cv2.aruco.CharucoDetector(BOARD)
    image = cv2.resize(image, (320, 240), interpolation=cv2.INTER_AREA)
    np.testing.assert_allclose(detect(detector, image), CORNERS[:, :2] * 40 + 20, atol=0.6)
    image[:120] = 0
    assert detect(detector, image) is None


def test_lens_fit_and_rejection(views, lens):
    assert lens.data["used_views"] == list(range(25))
    assert lens.quality["intrinsic_rms_px"] < 0.001
    np.testing.assert_allclose(lens.data["K"], K, atol=0.002)
    np.testing.assert_allclose(lens.data["distortion"], DIST, atol=0.0001)
    with pytest.raises(ValueError, match="sharp views"):
        fit_intrinsics(DEVICE, SETTINGS, views[:10], SQUARE, "fixed", "native")
    with pytest.raises(ValueError, match="four corners"):
        fit_intrinsics(DEVICE, SETTINGS, [views[10]] * 20, SQUARE, "fixed", "native")
    with pytest.raises(ValueError, match="settings changed"):
        check_settings(lens, DEVICE, SETTINGS | {"width": 1280})


def test_pose_checks_and_local_round_trip(pose, tmp_path):
    xyz = np.array([[30, 100, 0], [125, -170, 30], [310, 120, 10]], dtype=float)
    pixels = project(xyz)
    checked = verify(pose, list(zip(xyz, pixels)))
    assert checked.quality["placement_max_deg"] < 0.001
    assert checked.quality["placement_max_mm"] < 0.01
    assert checked.quality["verification_max_mm"] < 0.01
    path = checked.save(tmp_path / "scene_camera.toml")
    model = CameraCalibration.load(path)
    np.testing.assert_allclose(model.position_m, POSITION, atol=1e-5)
    np.testing.assert_allclose(model.rotation, ROTATION, atol=1e-5)
    np.testing.assert_allclose(model.project(xyz / 1000), pixels, atol=0.001)
    for p, uv in zip(xyz, pixels):
        np.testing.assert_allclose(model.pixel_to_plane(*uv, p[2] / 1000), p / 1000, atol=1e-5)
    with pytest.raises(ValueError, match="every point"):
        verify(pose, list(zip(xyz, pixels + [[0, 0], [0, 0], [10, 0]])))
    with pytest.raises(ValueError, match="behind"):
        model.pixel_to_plane(320, 240, 1)
    with pytest.raises(ValueError, match="parallel"):
        replace(model, rotation=np.eye(3)[[2, 0, 1]]).pixel_to_plane(*model.K[:2, 2], 0)
    with pytest.raises(ValueError, match="parameters"):
        CameraCalibration.from_record(replace(checked, data=checked.data | {"base_from_camera": -ROTATION}))


def test_inconsistent_measurements_fail(lens, placements):
    origin, pixels = placements[0]
    with pytest.raises(ValueError, match="disagree"):
        fit_extrinsics(lens, [(origin + [12, 0, 0], pixels), *placements[1:]], SQUARE)
    with pytest.raises(ValueError, match="spread"):
        fit_extrinsics(lens, [placements[0]] * 3, SQUARE)


def test_scene_export_and_frame_alignment(pose):
    model = CameraCalibration.from_record(pose)
    source = SCENE.read_text()
    xml = calibrated_xml(source, model, "2026-12-18")
    assert calibrated_xml(xml, model, "2026-12-18") == xml
    root = ET.fromstring(xml)
    assert [elem.get("name") for elem in root.findall("worldbody/camera")] == ["front", "top", DEVICE]
    camera = root.find(f"worldbody/camera[@name='{DEVICE}']")
    np.testing.assert_allclose(np.fromstring(camera.get("pos"), sep=" "), POSITION, atol=1e-5)
    np.testing.assert_allclose(np.fromstring(camera.get("xyaxes"), sep=" "), [0, 1, 0, -0.8, 0, 0.6], atol=1e-5)
    assert float(camera.get("fovy")) == pytest.approx(43.60282, abs=0.001)
    image = np.zeros((480, 640, 3), dtype=np.uint8)
    mark_table(image, model, np.array([-120, 400, -320, 320]), PIVOT_MM)
    assert np.count_nonzero(image)
    assert model.undistort_for_sim(image).shape == image.shape
    with pytest.raises(ValueError, match="640x480"):
        model.undistort_for_sim(image[::2])


def test_single_camera_setup_and_reference():
    setup = Setup.load(RIG)
    config = tomllib.loads(tomli_w.dumps(camera_setup(setup.device(DEVICE), DEVICE, "test")))
    assert config["robotd"]["devices"] == list(config["devices"]) == [DEVICE]
    with pytest.raises(ValueError, match="UVC"):
        camera_setup(setup.device("motor_bus"), "motor_bus", "test")
    for urdf in (SCENE.parents[1] / "robots/so101").rglob("*.urdf"):
        joint = ET.parse(urdf).find("joint[@name='shoulder_pan']/origin")
        np.testing.assert_allclose(np.fromstring(joint.get("xyz"), sep=" ")[:2] * 1000, PIVOT_MM[:2], atol=1e-4)


def test_frames_discard_stale_and_duplicate_samples():
    now = time.clock_gettime_ns(time.CLOCK_MONOTONIC)
    rgb = np.array([[[100, 0, 25]]], dtype=np.uint8)
    samples = iter(
        SimpleNamespace(seq=i, stamp_ns=t, rgb=rgb) for i, t in [(1, now - 10**9), (2, now), (2, now), (3, now)]
    )
    frames = next_frames(SimpleNamespace(latest=lambda: next(samples)), None, (1, 1))
    seq, stamp, image = next(frames)
    assert (seq, stamp) == (2, now)
    np.testing.assert_array_equal(image, [[[25, 0, 100]]])
    assert next(frames)[0] == 3


def test_moved_reuses_lens_and_marks_and_preserves_verified_file_on_failure(tmp_path, monkeypatch, lens, placements):
    from contextlib import nullcontext

    from hardware import camera_cli

    setup = tmp_path / "desk"
    setup.mkdir()
    (setup / "setup.toml").write_text(tomli_w.dumps({"devices": {DEVICE: SETTINGS}}))
    directory = setup / "calibration"
    active = directory / f"{DEVICE}.toml"
    lens.save(directory / f"{DEVICE}.intrinsics.toml")
    checks = np.array([[35, 135, 0], [135, -145, 12], [300, 100, 0]], dtype=float)
    clicks = project(checks)
    args = SimpleNamespace(
        setup=setup, camera=DEVICE, stage="moved", use_running=False, reuse_marks=False, focus=None, fov=None
    )
    edges = np.array([160.0, 360, 320, 320])

    class Preview:
        def __init__(self, *unused):
            self.reference = "pivot"
            self.root = SimpleNamespace(destroy=lambda: None)

        def ask(self, prompt, count, initial):
            if count == 1:
                return [float(initial)]
            if args.reuse_marks:
                np.testing.assert_allclose(np.fromstring(initial, sep=" "), edges)
            return edges

        def capture(self, stage, solve, *unused, marks):
            expected = [p for p, _ in placements] if stage == "extrinsics" else checks
            if args.reuse_marks:
                np.testing.assert_allclose(marks, expected)
            else:
                assert marks is None
            if stage == "extrinsics":
                return solve(placements)
            assert stage == "verify"
            return solve(list(zip(checks, clicks)))

    monkeypatch.setattr(camera_cli, "OUTPUT", tmp_path / "captures")
    monkeypatch.setattr(camera_cli, "frames", lambda *args: nullcontext(iter([None])))
    monkeypatch.setattr(camera_cli, "Preview", Preview)
    camera_cli.calibrate(args, PIVOT_MM, "pivot")
    saved = active.read_bytes()
    record = tomllib.loads(saved.decode())
    assert record["data"]["table_bounds_mm"] == pytest.approx([-121.1647, 398.8353, -320, 320])
    assert record["data"]["intrinsics_created"] == lens.created
    assert (setup / "notes.md").read_text().count("scene_camera calibration") == 1

    args.reuse_marks = True
    clicks[0, 0] += 20
    with pytest.raises(ValueError, match="every point"):
        camera_cli.calibrate(args, PIVOT_MM, "pivot")
    assert active.read_bytes() == saved
    assert (setup / "notes.md").read_text().count("scene_camera calibration") == 1
