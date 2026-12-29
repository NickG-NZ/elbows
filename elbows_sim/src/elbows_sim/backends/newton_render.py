"""Camera renderers for `NewtonSim`: fast batched `SensorCamera` (Warp/OptiX) and standalone OVRTX (`ViewerRTX`)."""

from __future__ import annotations

import math
from typing import Any

import newton
import numpy as np
import torch
import warp as wp
from newton.sensors import SensorCamera
from torch import Tensor

from .newton_model import CameraBinding


def _quat_xyzw_to_rot(q: np.ndarray) -> np.ndarray:
    x, y, z, w = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _camera_world_pose(
    cam: CameraBinding, body_q_world: np.ndarray, bodies_per_world: int, world_idx: int
) -> tuple[np.ndarray, np.ndarray]:
    """Return camera world `(pos[3], rot[3,3])` where columns are (+X right, +Y up, +Z back/-forward)."""
    local_p = np.asarray(cam.local_pos, dtype=np.float64)
    local_r = _quat_xyzw_to_rot(np.asarray(cam.local_quat_xyzw, dtype=np.float64))
    if cam.body_idx < 0:
        return local_p, local_r
    bq = body_q_world[world_idx * bodies_per_world + cam.body_idx]
    body_p = np.asarray(bq[:3], dtype=np.float64)
    body_r = _quat_xyzw_to_rot(bq[3:7])
    return body_p + body_r @ local_p, body_r @ local_r


class WarpCameraRenderer:
    """Batched GPU/CPU camera renderer backed by `newton.sensors.SensorCamera` (`warp` or `optix`)."""

    def __init__(self, model: newton.Model, num_envs: int, device: torch.device, backend: str = "warp"):
        self._model = model
        self._num_envs = num_envs
        self._device = device
        self._backend = backend
        self._cache: dict[tuple[str, int, int], tuple[SensorCamera, wp.array, wp.array]] = {}

    def render(
        self,
        state: newton.State,
        cam: CameraBinding,
        env_ids: Tensor | None,
        width: int,
        height: int,
    ) -> Tensor:
        key = (cam.label, width, height)
        if key not in self._cache:
            sensor = SensorCamera(
                self._model,
                cameras=cam.label,
                width=width,
                height=height,
                backend=self._backend,
                sample_count=1,
            )
            sensor.create_default_light()
            color = sensor.allocate_image_color()
            rays = sensor.compute_camera_rays_pinhole(width, height, fov=math.radians(cam.fovy_deg))
            self._cache[key] = (sensor, color, rays)
        sensor, color, rays = self._cache[key]
        sensor.update(state, camera_rays=rays, color_image=color)
        # Unpack uint32 RGBA -> uint8 (num_envs, height, width, 3) on `self._device` without host round-trip on CUDA.
        raw = wp.to_torch(color).view(torch.uint8).reshape(self._num_envs, height, width, 4)[..., :3]
        if env_ids is None:
            return raw.clone().to(self._device)
        return raw[env_ids.to(raw.device)].clone().to(self._device)

    def close(self) -> None:
        self._cache.clear()


class OvrtxCameraRenderer:
    """Photorealistic ray-traced renderer backed by standalone kit-less `ovrtx` + `ovstage` (`ViewerRTX`).

    Isolates worlds using `ViewerRTX.set_visible_worlds([world_id])` so overlapping envs at (0, 0, 0) never
    occlude each other, and writes exact USD camera matrices + vertical FOV directly to the OVStage camera
    prim (preserving arbitrary camera roll on link-mounted wrist cameras).
    """

    def __init__(self, model: newton.Model, bodies_per_world: int, num_envs: int, device: torch.device):
        self._model = model
        self._bodies_per_world = bodies_per_world
        self._num_envs = num_envs
        self._device = device
        self._viewers: dict[tuple[int, int], Any] = {}
        self._frame_counter = 0

    def _get_viewer(self, width: int, height: int) -> Any:
        key = (width, height)
        if key not in self._viewers:
            from newton.viewer import ViewerRTX

            viewer = ViewerRTX(
                width=width,
                height=height,
                headless=True,
                async_rendering=False,
                environment="studio",
            )
            viewer.set_model(self._model)
            self._viewers[key] = viewer
        return self._viewers[key]

    @staticmethod
    def _set_viewer_camera_from_pose(viewer: Any, pos: np.ndarray, rot: np.ndarray, fovy_deg: float) -> None:
        """Align `ViewerRTX`'s camera to `(pos, rot)` (+X right, +Y up, -Z forward) and vertical FOV."""
        # Forward vector is -rot[:, 2]; compute pitch/yaw for ViewerRTX's camera controller.
        fwd = -rot[:, 2]
        pitch = math.degrees(math.asin(float(np.clip(fwd[2], -1.0, 1.0))))
        horiz = math.hypot(float(fwd[0]), float(fwd[1]))
        yaw = math.degrees(math.atan2(float(fwd[1]), float(fwd[0]))) if horiz > 1e-6 else 0.0
        viewer.camera.fov = float(fovy_deg)
        viewer.set_camera(wp.vec3(float(pos[0]), float(pos[1]), float(pos[2])), pitch=pitch, yaw=yaw)

    def _write_exact_camera_matrix(self, viewer: Any, pos: np.ndarray, rot: np.ndarray, fovy_deg: float) -> None:
        """Write exact 4x4 row-vector USD camera transform (including roll) once OVStage is live."""
        if getattr(viewer, "_phase", 0) != viewer._PHASE_RENDER or getattr(viewer, "_ovstage", None) is None:
            return
        cam_path = getattr(viewer, "_camera_path", None)
        if not cam_path:
            return
        # USD camera matrix in row-vector convention: rows 0..2 are (+X, +Y, +Z) basis, row 3 is translation.
        mat = np.eye(4, dtype=np.float64)
        mat[:3, :3] = rot.T
        mat[3, :3] = pos
        viewer._write_ovstage_matrix_attribute([cam_path], mat[None, :, :])
        # Keep vertical aperture matching fovy_deg given ViewerRTX's focal length (default 24 mm).
        v_ap = 2.0 * 24.0 * math.tan(0.5 * math.radians(fovy_deg))
        viewer._write_runtime_attribute([cam_path], "verticalAperture", np.array([v_ap], dtype=np.float32))

    def render(
        self,
        state: newton.State,
        cam: CameraBinding,
        env_ids: Tensor | None,
        width: int,
        height: int,
    ) -> Tensor:
        import ovrtx

        viewer = self._get_viewer(width, height)
        worlds = list(range(self._num_envs)) if env_ids is None else env_ids.tolist()
        body_q_np = state.body_q.numpy()
        frames: list[Tensor] = []

        for w in worlds:
            pos, rot = _camera_world_pose(cam, body_q_np, self._bodies_per_world, w)
            viewer.set_visible_worlds([w])
            self._set_viewer_camera_from_pose(viewer, pos, rot, cam.fovy_deg)
            self._frame_counter += 1
            viewer.begin_frame(self._frame_counter / 60.0)
            viewer.log_state(state)
            viewer.end_frame()

            # For top-down or rolled cameras where Euler pitch/yaw is degenerate (|pitch| ~ 90 deg),
            # push the exact 4x4 camera matrix directly into OVStage and re-step OVRTX once.
            if abs(float(-rot[2, 2])) > 0.99 or abs(float(rot[2, 0])) > 0.05:
                self._write_exact_camera_matrix(viewer, pos, rot, cam.fovy_deg)
                viewer._ovstage.advance_write_floor(viewer._ovstage_ordinal, __import__("ovstage").Scope.ALL).wait()
                prods = viewer._rtx.step({viewer._render_product_path}, 1.0 / 60.0, ordinal=viewer._ovstage_ordinal)
                rv = prods[viewer._render_product_path].frames[0].render_vars[viewer._render_var_path]
                if self._device.type == "cuda":
                    with rv.map(device=ovrtx.Device.CUDA) as mapped:
                        frames.append(torch.from_dlpack(mapped)[..., :3].clone().to(self._device))
                else:
                    with rv.map(device=ovrtx.Device.CPU) as mapped:
                        frames.append(torch.as_tensor(np.from_dlpack(mapped)[..., :3].copy(), device=self._device))
                continue

            rgb = wp.to_torch(viewer.get_frame()).clone().to(self._device)
            frames.append(rgb)

        return torch.stack(frames, dim=0)

    def close(self) -> None:
        for viewer in self._viewers.values():
            viewer.close()
        self._viewers.clear()
