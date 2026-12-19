"""A calibrated pinhole camera in the robot base frame: projection, rays and where a pixel's ray meets a plane.

OpenCV conventions: K holds the focal lengths and principal point in pixels; `dist` is OpenCV's 5-term distortion
(k1, k2, p1, p2, k3); camera axes are x right, y down, z forward. `rotation`'s columns are those axes in base
coordinates and `position` is the camera's origin in the base frame (m). The real camera's values come from its
calibration file (`.notes/handoff-camera-calibration.md`); a simulator camera's from MuJoCo (no distortion).
"""

from __future__ import annotations

import math
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from jaxtyping import Float

if TYPE_CHECKING:
    import mujoco


@dataclass(frozen=True)
class CameraModel:
    width: int
    height: int
    K: Float[np.ndarray, "3 3"]
    dist: Float[np.ndarray, " 5"]
    rotation: Float[np.ndarray, "3 3"]
    position: Float[np.ndarray, " 3"]

    @classmethod
    def from_toml(cls, path: str | Path) -> CameraModel:
        data = tomllib.loads(Path(path).read_text())
        return cls(
            width=int(data["width"]),
            height=int(data["height"]),
            K=np.asarray(data["K"], float),
            dist=np.asarray(data.get("dist", [0.0] * 5), float),
            rotation=np.asarray(data["rotation"], float),
            position=np.asarray(data["position"], float),
        )

    @classmethod
    def from_mujoco(
        cls, model: mujoco.MjModel, data: mujoco.MjData, camera: str, width: int, height: int
    ) -> CameraModel:
        """A simulator camera as MuJoCo renders it: square pixels, centred principal point, no distortion."""
        import mujoco  # here, not at import: Triton must load before MuJoCo on the Warp backend

        cam = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, camera)
        if cam < 0:
            raise KeyError(f"no camera named {camera!r}")
        focal = (height / 2) / math.tan(math.radians(float(model.cam_fovy[cam])) / 2)
        K = np.array([[focal, 0.0, width / 2], [0.0, focal, height / 2], [0.0, 0.0, 1.0]])
        axes = data.cam_xmat[cam].reshape(3, 3)  # columns: MuJoCo's camera x (right), y (up), z (backward)
        rotation = np.stack([axes[:, 0], -axes[:, 1], -axes[:, 2]], axis=1)
        return cls(width, height, K, np.zeros(5), rotation, data.cam_xpos[cam].copy())

    # --- camera <-> image -------------------------------------------------------------------------------------------
    def _distort(self, xy: Float[np.ndarray, "n 2"]) -> Float[np.ndarray, "n 2"]:
        k1, k2, p1, p2, k3 = self.dist
        x = xy[:, 0]
        y = xy[:, 1]
        r2 = x * x + y * y
        radial = 1 + k1 * r2 + k2 * r2**2 + k3 * r2**3
        return np.stack(
            [x * radial + 2 * p1 * x * y + p2 * (r2 + 2 * x * x), y * radial + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y],
            axis=-1,
        )

    def _undistort(self, xy_distorted: Float[np.ndarray, "n 2"]) -> Float[np.ndarray, "n 2"]:
        """Invert the distortion by fixed-point iteration (as OpenCV's undistortPoints does)."""
        xy = xy_distorted.copy()
        if not self.dist.any():
            return xy
        for _ in range(20):
            xy = xy + (xy_distorted - self._distort(xy))
        return xy

    def project(self, points: Float[np.ndarray, "n 3"]) -> Float[np.ndarray, "n 2"]:
        """Pixels (u, v) of points in the base frame. Points behind the camera give NaN."""
        camera = (np.atleast_2d(points) - self.position) @ self.rotation
        z = np.where(camera[:, 2] > 1e-9, camera[:, 2], np.nan)
        xy = self._distort(camera[:, :2] / z[:, None])
        return xy @ self.K[:2, :2].T + self.K[:2, 2]

    def rays(self, pixels: Float[np.ndarray, "n 2"]) -> Float[np.ndarray, "n 3"]:
        """Unit directions in the base frame of the rays through pixels (u, v)."""
        xy = (np.atleast_2d(pixels) - self.K[:2, 2]) @ np.linalg.inv(self.K[:2, :2]).T
        xy = self._undistort(xy)
        directions = np.concatenate([xy, np.ones((len(xy), 1))], axis=1) @ self.rotation.T
        return directions / np.linalg.norm(directions, axis=1, keepdims=True)

    def pixel_to_plane(self, pixels: Float[np.ndarray, "n 2"], height: float | np.ndarray) -> Float[np.ndarray, "n 3"]:
        """Where the rays through pixels meet the horizontal plane z = height (base frame). NaN for rays parallel to
        it or meeting it behind the camera."""
        directions = self.rays(pixels)
        dz = np.where(np.abs(directions[:, 2]) > 1e-9, directions[:, 2], np.nan)
        t = (np.asarray(height, float) - self.position[2]) / dz
        t = np.where(t > 0, t, np.nan)
        return self.position + t[:, None] * directions

    def depth(self, points: Float[np.ndarray, "n 3"]) -> Float[np.ndarray, " n"]:
        """Distance of points along the camera's viewing axis (m)."""
        return ((np.atleast_2d(points) - self.position) @ self.rotation)[:, 2]
