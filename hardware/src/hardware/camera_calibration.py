"""Fixed cameras in a robot base frame. Distorted image pixels, metres, OpenCV right/down/forward axes.

    camera = CameraCalibration.load("hardware/setups/so101/calibration/scene_camera.toml")
    xyz = camera.pixel_to_plane(u, v, z=0.03)  # 3 cm above the tabletop

The screen faces up. Its top edge runs along base +x, from the marked outer corner to the right.
Screen down is therefore base -y. ChArUco's first interior corner is one square in on both axes.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np

from hardware import Calibration, CalibrationError

BOARD = cv2.aruco.CharucoBoard((7, 5), 1.0, 0.7, cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_50))
CORNERS = BOARD.getChessboardCorners()
MIN_VIEWS = 20
MIN_PLACEMENTS = 3
MAX_RMS_PX = 0.5
MAX_DISTANCE_MM = 5.0
MAX_ANGLE_DEG = 0.5


def board_image() -> np.ndarray:
    """Integer module sizes and a white quiet zone. Red arrow points at the measurement origin."""
    image = cv2.cvtColor(BOARD.generateImage((1600, 1200), marginSize=100), cv2.COLOR_GRAY2BGR)
    cv2.arrowedLine(image, (15, 15), (82, 82), (0, 0, 210), 10, cv2.LINE_AA, tipLength=0.4)
    return image


def detect(detector: cv2.aruco.CharucoDetector, image: np.ndarray) -> np.ndarray | None:
    """Require all internal corners, sorted by ID, so every exposure has the same correspondences."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    points, ids, _, _ = detector.detectBoard(gray)
    if ids is None or len(ids) != len(CORNERS):
        # Distant markers at 640x480 may be only ~12 px across. Retry at 2x, then map
        # pixel centres back to the native grid (u' = 2*(u + 0.5) - 0.5).
        enlarged = cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        points, ids, _, _ = detector.detectBoard(enlarged)
        if ids is None or len(ids) != len(CORNERS):
            return None
        points = (points - 0.5) / 2
    return points.reshape(-1, 2)[np.argsort(ids.ravel())]


@dataclass(frozen=True)
class CameraCalibration:
    size: tuple[int, int]  # width, height
    K: np.ndarray
    distortion: np.ndarray  # k1, k2, p1, p2, k3
    position_m: np.ndarray  # camera centre in base
    rotation: np.ndarray  # columns are camera right, down and forward in base

    @classmethod
    def load(cls, path: str | Path) -> CameraCalibration:
        return cls.from_record(Calibration.load(path, "camera", 1))

    @classmethod
    def from_record(cls, record: Calibration) -> CameraCalibration:
        data = record.data
        camera = cls(
            tuple(data["size"]),
            np.asarray(data["K"], dtype=float),
            np.asarray(data["distortion"], dtype=float),
            np.asarray(data["position_m"], dtype=float),
            np.asarray(data["base_from_camera"], dtype=float),
        )
        r = camera.rotation
        if (
            len(camera.size) != 2
            or min(camera.size) <= 0
            or camera.K.shape != (3, 3)
            or camera.distortion.shape != (5,)
            or camera.position_m.shape != (3,)
            or r.shape != (3, 3)
            or not all(np.isfinite(a).all() for a in (camera.K, camera.distortion, camera.position_m, r))
            or min(camera.K[0, 0], camera.K[1, 1]) <= 0
            or not np.allclose(r.T @ r, np.eye(3), atol=1e-6)
            or not np.isclose(np.linalg.det(r), 1)
        ):
            raise CalibrationError("invalid camera parameters")
        return camera

    def pixel_to_plane(self, u: float, v: float, z: float) -> np.ndarray:
        """Intersect one raw image ray with base height z. Returns [x, y, z] in metres."""
        if not np.isfinite([u, v, z]).all():
            raise ValueError("expected finite pixel and height")
        x, y = cv2.undistortPoints(np.array([[[u, v]]], dtype=float), self.K, self.distortion)[0, 0]
        ray = self.rotation @ [x, y, 1.0]
        if abs(ray[2]) < 1e-9:
            raise ValueError("ray parallel to plane")
        distance = (z - self.position_m[2]) / ray[2]
        if distance <= 0 or not np.isfinite(distance):
            raise ValueError("plane behind camera")
        return self.position_m + distance * ray

    def project(self, xyz: np.ndarray) -> np.ndarray:
        """Project N base points to raw image pixels."""
        local = (np.asarray(xyz) - self.position_m) @ self.rotation
        if np.any(local[:, 2] <= 0):
            raise ValueError("point behind camera")
        return cv2.projectPoints(local, np.zeros(3), np.zeros(3), self.K, self.distortion)[0].reshape(-1, 2)

    @property
    def fovy(self) -> float:
        return math.degrees(2 * math.atan(self.size[1] / (2 * self.K[1, 1])))

    def undistort_for_sim(self, image: np.ndarray) -> np.ndarray:
        """Resample into MuJoCo's centred, square-pixel fovy camera, including principal point correction."""
        w, h = self.size
        if image.shape[:2] != (h, w):
            raise ValueError(f"expected {w}x{h}")
        f = self.K[1, 1]
        target = np.array([[f, 0, (w - 1) / 2], [0, f, (h - 1) / 2], [0, 0, 1]])
        return cv2.undistort(image, self.K, self.distortion, newCameraMatrix=target)


def coverage(views: list[np.ndarray], size: tuple[int, int]) -> np.ndarray:
    """Return which of the four outer 25% × 25% regions contain detected corners."""
    if not views:
        return np.zeros(4, dtype=bool)
    pixels = np.concatenate(views) / size
    return np.array(
        [np.any(np.all(abs(pixels - corner) <= 0.25, axis=1)) for corner in ((0, 0), (1, 0), (0, 1), (1, 1))]
    )


def fit_intrinsics(
    device: str, settings: dict, views: list[np.ndarray], square_mm: float, focus: str, fov: str
) -> Calibration:
    """Fit the lens, dropping high-error exposures individually while retaining coverage and tilt."""
    if not math.isfinite(square_mm) or square_mm <= 0:
        raise ValueError("measure a positive square side in mm")
    size = (settings["width"], settings["height"])
    keep = list(range(len(views)))
    while True:
        if len(keep) < MIN_VIEWS:
            raise ValueError(f"need {MIN_VIEWS} sharp views below {MAX_RMS_PX} px, have {len(keep)}")
        images = [np.asarray(views[i], np.float32) for i in keep]
        if not coverage(images, size).all():
            raise ValueError("need good views in all four corners of the image")
        rms, K, dist, rotations, _, _, _, errors = cv2.calibrateCameraExtended(
            [CORNERS * (square_mm / 1000)] * len(images), images, size, None, None
        )
        if not math.isfinite(rms):
            raise ValueError("degenerate lens fit, vary the tilt and distance")
        if errors.max() < MAX_RMS_PX:
            break
        keep.pop(int(errors.argmax()))
    tilt = max(math.degrees(math.acos(abs(cv2.Rodrigues(r)[0][2, 2]))) for r in rotations)
    if tilt < 25:
        raise ValueError("need more oblique views, tilt the board 30–45 degrees")
    return Calibration(
        kind="camera_intrinsics",
        version=1,
        device=device,
        method="OpenCV ChArUco 7x5 DICT_5X5_50",
        data={
            "settings": settings,
            "size": list(size),
            "K": K.tolist(),
            "distortion": dist.flatten().tolist(),
            "square_mm": square_mm,
            "focus": focus,
            "fov": fov,
            "used_views": keep,
            "view_rms_px": errors.ravel().tolist(),
        },
        quality={"intrinsic_rms_px": rms},
    )


def board_points(origin_mm: np.ndarray, square_mm: float) -> np.ndarray:
    """Top-left outer corner in base millimetres, including height of the lit surface above the table."""
    return (origin_mm + CORNERS * [square_mm, -square_mm, 0]) / 1000


def _solve(points: np.ndarray, pixels: np.ndarray, lens: Calibration) -> CameraCalibration:
    K, dist = np.array(lens.data["K"]), np.array(lens.data["distortion"])
    ok, rvec, tvec = cv2.solvePnP(points, pixels, K, dist)
    if not ok:
        raise ValueError("could not solve camera pose")
    rotation = cv2.Rodrigues(rvec)[0].T
    centre = -rotation @ tvec.ravel()
    if centre[2] <= points[:, 2].max() or np.any(((points - centre) @ rotation)[:, 2] <= 0):
        raise ValueError("camera must see the board from above, check board orientation")
    return CameraCalibration(tuple(lens.data["size"]), K, dist, centre, rotation)


def fit_extrinsics(lens: Calibration, placements: list[tuple[np.ndarray, np.ndarray]], square_mm: float) -> Calibration:
    """Compare independent poses before jointly fitting all the measured board corners."""
    if not math.isfinite(square_mm) or square_mm <= 0:
        raise ValueError("measure a positive square side in mm")
    if len(placements) < MIN_PLACEMENTS:
        raise ValueError("measure at least three board placements")
    origins, images = zip(*placements)
    if any(np.linalg.norm(a[:2] - b[:2]) < square_mm for a, b in combinations(origins, 2)):
        raise ValueError("spread the placements at least one square apart")
    points = [board_points(o, square_mm) for o in origins]
    poses = [_solve(p, im, lens) for p, im in zip(points, images)]
    distances, angles = [], []
    for a, b in combinations(poses, 2):
        distances.append(float(np.linalg.norm(a.position_m - b.position_m) * 1000))
        cosine = (np.trace(a.rotation.T @ b.rotation) - 1) / 2
        angles.append(math.degrees(math.acos(np.clip(cosine, -1, 1))))
    if max(distances) > MAX_DISTANCE_MM or max(angles) >= MAX_ANGLE_DEG:
        raise ValueError(
            f"placements disagree by {max(distances):.2f} mm / {max(angles):.3f} deg, recheck measurements"
        )
    pose = _solve(np.concatenate(points), np.concatenate(images), lens)
    delta = pose.project(np.concatenate(points)) - np.concatenate(images)
    rms = float(np.sqrt(np.mean(np.sum(delta**2, axis=1))))
    return Calibration(
        kind="camera",
        version=1,
        device=lens.device,
        method=f"{lens.method}, joint solvePnP",
        data=lens.data
        | {
            "intrinsics_created": lens.created,
            "pose_square_mm": square_mm,
            "origins_mm": np.asarray(origins).tolist(),
            "position_m": pose.position_m.tolist(),
            "base_from_camera": pose.rotation.tolist(),
        },
        quality=lens.quality
        | {"extrinsic_rms_px": rms, "placement_max_mm": max(distances), "placement_max_deg": max(angles)},
    )


def verify(record: Calibration, checks: list[tuple[np.ndarray, np.ndarray]]) -> Calibration:
    """Independent (measured base xyz in mm, observed pixel) pairs. No refitting."""
    camera = CameraCalibration.from_record(record)
    if len(checks) < 3:
        raise ValueError("check at least three measured points across the workspace")
    xyz, pixels = zip(*checks)
    if any(np.linalg.norm(a[:2] - b[:2]) < 20 for a, b in combinations(xyz, 2)):
        raise ValueError("use distinct verification points across the workspace")
    recovered = np.array([camera.pixel_to_plane(*uv, p[2] / 1000) * 1000 for p, uv in checks])
    errors = np.linalg.norm(recovered - xyz, axis=1)
    if not np.isfinite(errors).all() or errors.max() >= MAX_DISTANCE_MM:
        raise ValueError(f"need <{MAX_DISTANCE_MM} mm error at every point, measured {errors.round(2)} mm")
    return replace(
        record,
        method=record.method + ", independent ray-plane checks",
        data=record.data
        | {"checks_mm": np.asarray(xyz).tolist(), "pixels": np.asarray(pixels).tolist(), "errors_mm": errors.tolist()},
        quality=record.quality
        | {"verification_max_mm": float(errors.max()), "verification_mean_mm": float(errors.mean())},
    )
