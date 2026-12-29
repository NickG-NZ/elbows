"""Modal L4 spike: evaluate Newton (RJ45 contacts) + standalone OVRTX/OVStage rendering.

    uv run modal run elbows_learn/scripts/newton_ovrtx_spike_modal.py --mode bench
    uv run modal run elbows_learn/scripts/newton_ovrtx_spike_modal.py --mode probe
    uv run modal run elbows_learn/scripts/newton_ovrtx_spike_modal.py --mode inspect

Modes:
- `bench`: Run the full RJ45 insertion (VBD + MJWarp), parallel-jaw controlled sliding/pivoting,
  and OVRTX vs SensorCamera (Warp/OptiX) throughput & visual quality benchmark on an L4 GPU.
  Saves logs, PNGs, and MP4s under `runs/newton_ovrtx_spike/`.
- `probe`: Environment, driver, Vulkan ICD, and `newton`/`ovrtx`/`ovstage` inventory.
- `inspect`: Fast (~15s) API introspection of `ViewerRTX`, `SolverMuJoCo`, `SensorCamera`, `ovrtx`.
"""

from __future__ import annotations

import dataclasses
import importlib
import importlib.metadata
import io
import math
import os
import shutil
import subprocess
import time
import traceback
from pathlib import Path
from typing import Any

import modal

LOCAL_WARP_CACHE = "/tmp/warp-cache"
LOCAL_XDG_CACHE = "/tmp/xdg-cache"
OUT_DIR = Path("runs/newton_ovrtx_spike")

app = modal.App("elbows-newton-ovrtx-spike")
kernel_cache = modal.Volume.from_name("elbows-warp-cache", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install(
        "libvulkan1",
        "vulkan-tools",
        "libgl1",
        "libegl1",
        "libosmesa6",
        "libglib2.0-0",
        "libx11-6",
        "libxext6",
        "libxcursor1",
        "libxi6",
        "libxinerama1",
        "libxrandr2",
        "libgomp1",
    )
    .uv_pip_install(
        "newton[examples]",
        "ovrtx",
        "ovstage",
        "torch",
        "pillow",
        "imageio[ffmpeg]",
    )
    .env(
        {
            "NVIDIA_VISIBLE_DEVICES": "all",
            "NVIDIA_DRIVER_CAPABILITIES": "all",
            "WARP_CACHE_PATH": LOCAL_WARP_CACHE,
            "XDG_CACHE_HOME": LOCAL_XDG_CACHE,
        }
    )
)


def _run_cmd(cmd: list[str], timeout: int = 120) -> str:
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
        out = (proc.stdout or "") + (("\n[stderr]\n" + proc.stderr) if proc.stderr else "")
        return f"$ {' '.join(cmd)} (rc={proc.returncode})\n{out.strip()}"
    except (OSError, subprocess.SubprocessError) as exc:
        return f"$ {' '.join(cmd)} -> EXCEPTION: {exc}"


def _pkg_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "NOT INSTALLED"


def _restore_caches() -> None:
    Path(LOCAL_WARP_CACHE).mkdir(parents=True, exist_ok=True)
    Path(LOCAL_XDG_CACHE).mkdir(parents=True, exist_ok=True)
    Path("/root/.cache").mkdir(parents=True, exist_ok=True)
    if Path("/cache/newton-warp").exists():
        shutil.copytree("/cache/newton-warp", LOCAL_WARP_CACHE, dirs_exist_ok=True)
    if Path("/cache/newton-xdg").exists():
        shutil.copytree("/cache/newton-xdg", LOCAL_XDG_CACHE, dirs_exist_ok=True)
    if Path("/cache/root-cache").exists():
        shutil.copytree("/cache/root-cache", "/root/.cache", dirs_exist_ok=True)


def _save_caches() -> None:
    if Path(LOCAL_WARP_CACHE).exists():
        shutil.copytree(LOCAL_WARP_CACHE, "/cache/newton-warp", dirs_exist_ok=True)
    if Path(LOCAL_XDG_CACHE).exists():
        shutil.copytree(LOCAL_XDG_CACHE, "/cache/newton-xdg", dirs_exist_ok=True)
    if Path("/root/.cache").exists():
        shutil.copytree("/root/.cache", "/cache/root-cache", dirs_exist_ok=True)
    kernel_cache.commit()


def _encode_png(rgb_u8: Any) -> bytes:
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(rgb_u8).save(buf, format="PNG")
    return buf.getvalue()


def _encode_mp4(frames: list[Any], fps: int = 30) -> bytes:
    import imageio.v3 as iio

    out_path = Path("/tmp/_spike_clip.mp4")
    iio.imwrite(out_path, frames, fps=fps, codec="libx264")
    return out_path.read_bytes()


def _quat_pitch_deg(q_xyzw: Any) -> float:
    """Return signed pitch (rotation about +X axis) in degrees from Warp xyzw quaternion."""
    x, y, z, w = float(q_xyzw[0]), float(q_xyzw[1]), float(q_xyzw[2]), float(q_xyzw[3])
    # Rotate +Y forward vector by q, then measure elevation in YZ plane
    vy_y = 1.0 - 2.0 * (x * x + z * z)
    vy_z = 2.0 * (y * z + x * w)
    return math.degrees(math.atan2(vy_z, vy_y))


@app.function(image=image, gpu="L4", timeout=1800, volumes={"/cache": kernel_cache})
def benchmark_rj45_and_rtx() -> dict[str, Any]:
    """Run RJ45 insertion (VBD & MJWarp), parallel-jaw sliding/pivoting, and RTX vs SensorCamera benchmarks."""
    _restore_caches()
    t_all = time.perf_counter()
    log: list[str] = []
    files: dict[str, bytes] = {}

    def emit(msg: str) -> None:
        line = f"[{time.perf_counter() - t_all:6.1f}s] {msg}"
        print(line, flush=True)
        log.append(line)

    try:
        import newton
        import newton.examples
        import newton.usd
        import numpy as np
        import torch
        import warp as wp
        from newton.math import quat_between_vectors_robust
        from newton.sensors import SensorCamera
        from newton.solvers import SolverMuJoCo, SolverVBD
        from newton.viewer import ViewerRTX
        from pxr import Usd, UsdGeom

        wp.init()
        emit(
            f"GPU: {torch.cuda.get_device_name(0)} | newton={_pkg_version('newton')} "
            f"| mjwarp={_pkg_version('mujoco-warp')} | ovrtx={_pkg_version('ovrtx')} "
            f"| ovstage={_pkg_version('ovstage')}"
        )

        # ------------------------------------------------------------------
        # Load RJ45 CAD asset and time SDF construction
        # ------------------------------------------------------------------
        t0 = time.perf_counter()
        usd_path = newton.examples.get_asset("rj45_plug.usd")
        stage = Usd.Stage.Open(usd_path)
        emit(f"Loaded asset {usd_path} in {time.perf_counter() - t0:.2f}s")

        def load_rj45_mesh(prim_path: str, max_res: int, gap: float) -> tuple[newton.Mesh, wp.vec3]:
            prim = stage.GetPrimAtPath(prim_path)
            usd_mesh = newton.usd.get_mesh(prim, load_normals=True)
            tf = newton.usd.get_transform(prim, local=False)
            pos = wp.transform_get_translation(tf)
            verts = np.array(usd_mesh.vertices, dtype=np.float32)
            inds = np.array(usd_mesh.indices, dtype=np.int32)
            norms = np.array(usd_mesh.normals, dtype=np.float32) if usd_mesh.normals is not None else None
            mesh = newton.Mesh(verts, inds, normals=norms)
            ts = time.perf_counter()
            mesh.build_sdf(max_resolution=max_res, narrow_band_range=(-2.0 * gap, 2.0 * gap), margin=gap)
            emit(
                f"  {prim_path}: {len(verts)} verts, {len(inds) // 3} tris, "
                f"bbox={(verts.max(0) - verts.min(0)) * 1000.0} mm, SDF({max_res}) in {time.perf_counter() - ts:.2f}s"
            )
            return mesh, pos

        gap = 0.002
        sdf_res = 64  # fast build; check contact fidelity vs 128 below
        socket_mesh, sc = load_rj45_mesh("/World/Socket", sdf_res, gap)
        plug_mesh, pc = load_rj45_mesh("/World/Plug", sdf_res, gap)
        latch_mesh, lc = load_rj45_mesh("/World/Latch", sdf_res, gap)

        # Cable centerline
        cable_prim = stage.GetPrimAtPath("/World/CableCurve")
        cable_pts_raw = UsdGeom.BasisCurves(cable_prim).GetPointsAttr().Get()
        cable_tf = newton.usd.get_transform(cable_prim, local=False)
        cable_origin = wp.transform_get_translation(cable_tf)
        plug_y_offset = -0.025
        cable_points = tuple(
            wp.vec3(
                float(p[0]) + float(cable_origin[0]),
                float(p[1]) + float(cable_origin[1]) + plug_y_offset,
                float(p[2]) + float(cable_origin[2]),
            )
            for p in cable_pts_raw
        )

        # ==================================================================
        # TEST A1: RJ45 Programmatic Insertion + Latch Lock (SolverVBD) + RTX Video
        # ==================================================================
        emit("\n--- TEST A1: RJ45 Insertion + Latch Lock (SolverVBD + ViewerRTX) ---")
        try:
            shape_cfg = newton.ModelBuilder.ShapeConfig(
                mu=0.05, ke=1.0e5, kd=0.0, gap=gap, density=1.0e6, mu_torsional=0.0, mu_rolling=0.0
            )
            latch_cfg = dataclasses.replace(shape_cfg, density=30.0 * shape_cfg.density)

            builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
            builder.rigid_gap = 0.005
            builder.add_ground_plane()

            socket_shape = builder.add_shape_mesh(
                -1, mesh=socket_mesh, xform=wp.transform(sc, wp.quat_identity()), cfg=shape_cfg, opacity=0.45
            )
            plug_pos0 = wp.vec3(pc[0], pc[1] + plug_y_offset, pc[2])
            plug_body = builder.add_link(xform=wp.transform(plug_pos0, wp.quat_identity()), label="plug")
            plug_shape = builder.add_shape_mesh(plug_body, mesh=plug_mesh, cfg=shape_cfg)

            latch_pos0 = wp.vec3(lc[0], lc[1] + plug_y_offset, lc[2])
            latch_body = builder.add_link(xform=wp.transform(latch_pos0, wp.quat_identity()), label="latch")
            latch_shape = builder.add_shape_mesh(latch_body, mesh=latch_mesh, cfg=latch_cfg)

            joint_dof = newton.ModelBuilder.JointDofConfig
            d6_joint = builder.add_joint_d6(
                parent=-1,
                child=plug_body,
                linear_axes=(
                    joint_dof(axis=(1.0, 0.0, 0.0)),
                    joint_dof(axis=(0.0, 1.0, 0.0)),
                    joint_dof(axis=(0.0, 0.0, 1.0)),
                ),
                angular_axes=None,
                parent_xform=wp.transform(plug_pos0, wp.quat_identity()),
                child_xform=wp.transform_identity(),
            )
            rev_joint = builder.add_joint_revolute(
                parent=plug_body,
                child=latch_body,
                axis=(-1.0, 0.0, 0.0),
                parent_xform=wp.transform(lc - pc, wp.quat_identity()),
                child_xform=wp.transform_identity(),
                target_ke=0.15,
                target_kd=0.03,
                limit_lower=-0.2,
                limit_upper=0.3,
                limit_kd=1.0e-4,
                collision_filter_parent=True,
            )
            builder.add_articulation([d6_joint, rev_joint])

            rod = newton.Rod(cable_points, radius=0.00325)
            cable_quats = [wp.quat(*(float(v) for v in frame)) for frame in rod.quaternions]
            rod_bodies, _ = builder.add_rod(
                rod=rod,
                cfg=dataclasses.replace(builder.default_shape_cfg, ke=1.0e5, kd=0.0, mu=2.0),
                bend_stiffness=10.0,
                bend_damping=1.0,
                label="cable",
            )
            kin_count = 4
            for bi in rod_bodies[:kin_count]:
                for cs in builder.body_shapes[bi]:
                    for conn in (socket_shape, plug_shape, latch_shape):
                        builder.add_shape_collision_filter_pair(cs, conn)
            for bi in (*rod_bodies[:kin_count], rod_bodies[-1]):
                builder.body_mass[bi] = 0.0
                builder.body_inv_mass[bi] = 0.0
                builder.body_inertia[bi] = wp.mat33(0.0)
                builder.body_inv_inertia[bi] = wp.mat33(0.0)

            builder.color()
            model_vbd = builder.finalize()

            @wp.kernel
            def drive_plug_kernel(
                body_q: wp.array[wp.transform],
                body_qd: wp.array[wp.spatial_vector],
                body_f: wp.array[wp.spatial_vector],
                body_mass: wp.array[float],
                target_arr: wp.array[wp.vec3],
                plug_idx: int,
                latch_idx: int,
                gravity: wp.vec3,
            ):
                m0 = body_mass[plug_idx]
                m1 = body_mass[latch_idx]
                wp.atomic_add(body_f, plug_idx, wp.spatial_vector(-gravity * m0, wp.vec3(0.0)))
                wp.atomic_add(body_f, latch_idx, wp.spatial_vector(-gravity * m1, wp.vec3(0.0)))
                tgt = target_arr[0]
                pos0 = wp.transform_get_translation(body_q[plug_idx])
                vel0 = wp.spatial_top(body_qd[plug_idx])
                vel1 = wp.spatial_top(body_qd[latch_idx])
                mult0 = 10.0 + m0
                f0 = mult0 * (80.0 * (tgt - pos0) - 12.0 * vel0)
                wp.atomic_add(body_f, plug_idx, wp.spatial_vector(f0, wp.vec3(0.0)))
                accel = (tgt - pos0) * (mult0 * 80.0 / m0)
                f1 = accel * m1 - vel1 * ((10.0 + m1) * 12.0)
                wp.atomic_add(body_f, latch_idx, wp.spatial_vector(f1, wp.vec3(0.0)))

            @wp.kernel
            def sync_cable_kernel(
                body_q: wp.array[wp.transform],
                body_qd: wp.array[wp.spatial_vector],
                plug_idx: int,
                anchor_ids: wp.array[int],
                anchor_offs: wp.array[wp.vec3],
                anchor_rots: wp.array[wp.quat],
            ):
                tid = wp.tid()
                ptf = body_q[plug_idx]
                ppos = wp.transform_get_translation(ptf)
                prot = wp.transform_get_rotation(ptf)
                idx = anchor_ids[tid]
                body_q[idx] = wp.transform(
                    ppos + wp.quat_rotate(prot, anchor_offs[tid]),
                    wp.normalize(wp.mul(prot, anchor_rots[tid])),
                )
                body_qd[idx] = wp.spatial_vector(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

            @wp.kernel
            def align_cable_kernel(
                body_q: wp.array[wp.transform],
                c_idx: wp.array[int],
                c_next: wp.array[int],
                c_offs: wp.array[wp.vec3],
            ):
                tid = wp.tid()
                bi = c_idx[tid]
                bn = c_next[tid]
                tf = body_q[bi]
                pos = wp.transform_get_translation(tf)
                rot = wp.transform_get_rotation(tf)
                ntf = body_q[bn]
                seg = (
                    wp.transform_get_translation(ntf)
                    + wp.quat_rotate(wp.transform_get_rotation(ntf), c_offs[tid])
                    - pos
                )
                slen = wp.length(seg)
                if slen < 1.0e-10:
                    return
                zc = wp.quat_rotate(rot, wp.vec3(0.0, 0.0, 1.0))
                body_q[bi] = wp.transform(pos, wp.normalize(wp.mul(quat_between_vectors_robust(zc, seg / slen), rot)))

            anchor_ids = wp.array(rod_bodies[:kin_count], dtype=int, device=model_vbd.device)
            anchor_offs = wp.array(
                [0.5 * (cable_points[i] + cable_points[i + 1]) - plug_pos0 for i in range(kin_count)],
                dtype=wp.vec3,
                device=model_vbd.device,
            )
            anchor_rots = wp.array(cable_quats[:kin_count], dtype=wp.quat, device=model_vbd.device)
            align_start = kin_count - 1
            align_ids = wp.array(rod_bodies[align_start:-1], dtype=int, device=model_vbd.device)
            align_next = wp.array(rod_bodies[align_start + 1 :], dtype=int, device=model_vbd.device)
            align_offs = wp.array(
                [
                    wp.vec3(0.0, 0.0, -0.5 * float(wp.length(cable_points[i + 2] - cable_points[i + 1])))
                    for i in range(align_start, len(rod_bodies) - 1)
                ],
                dtype=wp.vec3,
                device=model_vbd.device,
            )

            s0 = model_vbd.state()
            s1 = model_vbd.state()
            ctrl = model_vbd.control()
            cp = newton.CollisionPipeline(model_vbd)
            contacts = cp.contacts()
            solver_vbd = SolverVBD(model_vbd, iterations=12, rigid_body_contact_buffer_size=256)
            target_wp = wp.array([plug_pos0], dtype=wp.vec3, device=model_vbd.device)
            gravity = wp.vec3(0.0, 0.0, -9.81)
            substeps = 6
            sim_dt = (1.0 / 60.0) / substeps

            def step_vbd_once() -> None:
                nonlocal s0, s1
                for _ in range(substeps):
                    s0.clear_forces()
                    wp.launch(
                        drive_plug_kernel,
                        dim=1,
                        inputs=(
                            s0.body_q,
                            s0.body_qd,
                            s0.body_f,
                            model_vbd.body_mass,
                            target_wp,
                            plug_body,
                            latch_body,
                            gravity,
                        ),
                        device=model_vbd.device,
                    )
                    wp.launch(
                        sync_cable_kernel,
                        dim=kin_count,
                        inputs=(s0.body_q, s0.body_qd, plug_body, anchor_ids, anchor_offs, anchor_rots),
                        device=model_vbd.device,
                    )
                    cp.collide(s0, contacts)
                    solver_vbd.step(s0, s1, ctrl, contacts, sim_dt)
                    s0, s1 = s1, s0
                    wp.launch(
                        align_cable_kernel,
                        dim=len(align_ids),
                        inputs=(s0.body_q, align_ids, align_next, align_offs),
                        device=model_vbd.device,
                    )

            # Warmup + capture CUDA graph
            t_comp = time.perf_counter()
            step_vbd_once()
            wp.synchronize()
            emit(f"VBD first step (compile + run): {time.perf_counter() - t_comp:.2f}s")

            # Reset state for clean insertion sequence & RTX render
            s0 = model_vbd.state()
            s1 = model_vbd.state()
            with wp.ScopedCapture() as cap:
                step_vbd_once()
            vbd_graph = cap.graph

            viewer = ViewerRTX(
                width=512,
                height=384,
                headless=True,
                async_rendering=False,
                environment="studio",
            )
            viewer.set_model(model_vbd)
            # Close-up 3/4 wrist-like view of plug entering socket
            viewer.set_camera(
                pos=wp.vec3(float(sc[0]) + 0.055, float(sc[1]) - 0.045, float(sc[2]) + 0.025),
                pitch=-22.0,
                yaw=140.0,
            )

            rtx_frames: list[np.ndarray] = []
            max_latch_deflect = 0.0
            dy_inserted = 0.0
            dy_after_pull = 0.0
            t_rtx_total = 0.0
            t_phys_total = 0.0

            # 90 frames: 0..59 push +27mm into socket, 60..89 pull back -18mm to test latch lock
            for frame in range(90):
                if frame < 60:
                    frac = frame / 59.0
                    ty = float(plug_pos0[1]) + 0.027 * frac
                else:
                    frac = (frame - 60) / 29.0
                    ty = float(plug_pos0[1]) + 0.027 - 0.018 * frac
                target_wp.assign([wp.vec3(float(plug_pos0[0]), ty, float(plug_pos0[2]))])

                tp = time.perf_counter()
                wp.capture_launch(vbd_graph)
                wp.synchronize()
                t_phys_total += time.perf_counter() - tp

                bq = s0.body_q.numpy()
                dy = (float(bq[plug_body, 1]) - float(plug_pos0[1])) * 1000.0
                latch_pitch = _quat_pitch_deg(bq[latch_body, 3:7]) - _quat_pitch_deg(bq[plug_body, 3:7])
                max_latch_deflect = max(max_latch_deflect, abs(latch_pitch))
                if frame == 59:
                    dy_inserted = dy
                if frame == 89:
                    dy_after_pull = dy
                if frame in (0, 25, 45, 59, 75, 89):
                    n_con = int(contacts.rigid_contact_count.numpy()[0])
                    emit(
                        f"  VBD frame {frame:2d}: plug_dy={dy:+6.2f} mm, latch_deg={latch_pitch:+6.2f}, contacts={n_con}"
                    )

                tr = time.perf_counter()
                viewer.begin_frame(frame / 60.0)
                viewer.log_state(s0)
                viewer.end_frame()
                img = viewer.get_frame().numpy().copy()
                t_rtx_total += time.perf_counter() - tr
                rtx_frames.append(img)

            viewer.close()
            emit(
                f"VBD insertion summary: inserted_dy={dy_inserted:+.2f} mm, after_pull_dy={dy_after_pull:+.2f} mm "
                f"(pull_slip={dy_inserted - dy_after_pull:+.2f} mm), max_latch_deflect={max_latch_deflect:.2f} deg"
            )
            emit(
                f"VBD 1-world physics: {90 / t_phys_total:.1f} frames/s ({t_phys_total / 90 * 1000:.2f} ms/frame); "
                f"ViewerRTX 512x384 (sync): {90 / t_rtx_total:.1f} fps ({t_rtx_total / 90 * 1000:.2f} ms/frame)"
            )
            files["rj45_rtx_approach.png"] = _encode_png(rtx_frames[0])
            files["rj45_rtx_mid.png"] = _encode_png(rtx_frames[35])
            files["rj45_rtx_inserted.png"] = _encode_png(rtx_frames[59])
            files["rj45_rtx_locked_pull.png"] = _encode_png(rtx_frames[89])
            files["rj45_rtx_insertion.mp4"] = _encode_mp4(rtx_frames, fps=30)

            # Also render the exact same final state with SensorCamera (Warp & OptiX) for visual comparison
            for cam_backend in ("warp", "optix"):
                try:
                    scam = SensorCamera(model_vbd, width=512, height=384, backend=cam_backend, sample_count=4)
                    scam.create_default_light()
                    color_out = scam.allocate_image_color()
                    # Build camera transform looking from same viewpoint toward socket
                    cam_pos = np.array(
                        [float(sc[0]) + 0.055, float(sc[1]) - 0.045, float(sc[2]) + 0.025], dtype=np.float32
                    )
                    look_at = np.array([float(sc[0]), float(sc[1]) - 0.005, float(sc[2])], dtype=np.float32)
                    fwd = look_at - cam_pos
                    fwd /= np.linalg.norm(fwd)
                    right = np.cross(fwd, np.array([0.0, 0.0, 1.0], dtype=np.float32))
                    right /= np.linalg.norm(right)
                    up = np.cross(right, fwd)
                    # OpenGL camera: +X right, +Y up, -Z forward
                    rot_m = np.stack([right, up, -fwd], axis=1)
                    q_cam = wp.quat_from_matrix(wp.mat33(*rot_m.flatten().tolist()))
                    tf_one = wp.transform(wp.vec3(*cam_pos.tolist()), q_cam)
                    rays = scam.compute_camera_rays_pinhole(512, 384, math.radians(45.0))
                    cam_tf = wp.array([[tf_one]], dtype=wp.transformf, device=model_vbd.device)
                    try:
                        scam.update(s0, camera_transforms=cam_tf, camera_rays=rays, color_image=color_out)
                    except (ValueError, TypeError, RuntimeError):
                        cam_tf = wp.array([tf_one], dtype=wp.transformf, device=model_vbd.device)
                        scam.update(s0, camera_transforms=cam_tf, camera_rays=rays, color_image=color_out)
                    wp.synchronize()
                    rgba_u32 = color_out.numpy()
                    rgba = rgba_u32.reshape(-1, 384, 512)[0].view(np.uint8).reshape(384, 512, 4)
                    files[f"rj45_sensorcam_{cam_backend}.png"] = _encode_png(rgba[..., :3])
                    emit(
                        f"Saved SensorCamera({cam_backend}) 512x384 image "
                        f"(out_shape={rgba_u32.shape}, mean RGB={rgba[..., :3].mean():.1f})"
                    )
                except (RuntimeError, ValueError, TypeError, AttributeError, IndexError):
                    emit(f"SensorCamera({cam_backend}) failed:\n{traceback.format_exc()}")

        except (RuntimeError, ValueError, TypeError, AttributeError, OSError):
            emit(f"TEST A1 FAILED:\n{traceback.format_exc()}")

        # ==================================================================
        # TEST A2: Batched RJ45 (Socket + Plug + Latch + 5-link cable) in SolverMuJoCo (MJWarp)
        # ==================================================================
        emit("\n--- TEST A2: Batched RJ45 SDF Contacts in SolverMuJoCo (MJWarp) ---")
        for use_mjc_contacts in (False, True):
            for num_worlds in (64, 512):
                try:
                    t_b = time.perf_counter()
                    env_b = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
                    mjc_cfg = newton.ModelBuilder.ShapeConfig(mu=0.15, mu_torsional=0.005, density=1.2e3, gap=gap)
                    env_b.add_shape_mesh(-1, mesh=socket_mesh, xform=wp.transform(sc, wp.quat_identity()), cfg=mjc_cfg)
                    plug_p0 = wp.vec3(pc[0], pc[1] + plug_y_offset, pc[2])
                    pb = env_b.add_link(xform=wp.transform(plug_p0, wp.quat_identity()), label="plug")
                    env_b.add_shape_mesh(pb, mesh=plug_mesh, cfg=mjc_cfg)
                    lb = env_b.add_link(
                        xform=wp.transform(wp.vec3(lc[0], lc[1] + plug_y_offset, lc[2]), wp.quat_identity()),
                        label="latch",
                    )
                    env_b.add_shape_mesh(lb, mesh=latch_mesh, cfg=mjc_cfg)

                    jd = newton.ModelBuilder.JointDofConfig
                    j_plug = env_b.add_joint_d6(
                        parent=-1,
                        child=pb,
                        linear_axes=(jd(axis=(1, 0, 0)), jd(axis=(0, 1, 0)), jd(axis=(0, 0, 1))),
                        angular_axes=None,
                        parent_xform=wp.transform(plug_p0, wp.quat_identity()),
                        child_xform=wp.transform_identity(),
                    )
                    j_latch = env_b.add_joint_revolute(
                        parent=pb,
                        child=lb,
                        axis=(-1.0, 0.0, 0.0),
                        parent_xform=wp.transform(lc - pc, wp.quat_identity()),
                        child_xform=wp.transform_identity(),
                        target_ke=0.02,
                        target_kd=0.002,
                        limit_lower=-0.2,
                        limit_upper=0.3,
                        collision_filter_parent=True,
                    )
                    # 4-segment articulated cable tail (compatible with SolverMuJoCo)
                    prev_b = pb
                    cable_joints = []
                    seg_len = 0.015
                    for seg_i in range(4):
                        c_pos = wp.vec3(
                            float(plug_p0[0]),
                            float(plug_p0[1]) - 0.015 - (seg_i + 0.5) * seg_len,
                            float(plug_p0[2]),
                        )
                        cb = env_b.add_link(xform=wp.transform(c_pos, wp.quat_identity()), label=f"cable_{seg_i}")
                        env_b.add_shape_capsule(
                            cb,
                            radius=0.003,
                            half_height=seg_len * 0.45,
                            xform=wp.transform(
                                wp.vec3(0.0), wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), math.pi / 2.0)
                            ),
                            cfg=mjc_cfg,
                        )
                        parent_anchor = wp.vec3(0.0, -0.015, 0.0) if seg_i == 0 else wp.vec3(0.0, -seg_len * 0.5, 0.0)
                        jc = env_b.add_joint_d6(
                            parent=prev_b,
                            child=cb,
                            linear_axes=None,
                            angular_axes=(
                                jd(axis=(1, 0, 0), target_ke=0.002, target_kd=0.0005),
                                jd(axis=(0, 0, 1), target_ke=0.002, target_kd=0.0005),
                            ),
                            parent_xform=wp.transform(parent_anchor, wp.quat_identity()),
                            child_xform=wp.transform(wp.vec3(0.0, seg_len * 0.5, 0.0), wp.quat_identity()),
                            collision_filter_parent=True,
                        )
                        cable_joints.append(jc)
                        prev_b = cb
                    env_b.add_articulation([j_plug, j_latch, *cable_joints])

                    full_b = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
                    full_b.add_ground_plane()
                    full_b.replicate(env_b, num_worlds)
                    m_mjc = full_b.finalize()
                    s0_m = m_mjc.state()
                    s1_m = m_mjc.state()
                    c_m = m_mjc.control()
                    cp_m = newton.CollisionPipeline(m_mjc)
                    con_m = cp_m.contacts()
                    solver_m = SolverMuJoCo(
                        m_mjc,
                        use_mujoco_contacts=use_mjc_contacts,
                        iterations=20,
                        ls_iterations=10,
                        nconmax=64,
                        njmax=256,
                    )

                    def step_mjc(
                        _use_mjc: bool = use_mjc_contacts,
                        _cp: Any = cp_m,
                        _con: Any = con_m,
                        _sol: Any = solver_m,
                        _ctrl: Any = c_m,
                    ) -> None:
                        nonlocal s0_m, s1_m
                        for _ in range(4):
                            if not _use_mjc:
                                _cp.collide(s0_m, _con)
                            _sol.step(s0_m, s1_m, _ctrl, _con, 0.0025)
                            s0_m, s1_m = s1_m, s0_m

                    step_mjc()
                    wp.synchronize()
                    with wp.ScopedCapture() as cap_m:
                        step_mjc()
                    g_m = cap_m.graph

                    n_bench = 100
                    wp.synchronize()
                    t_s = time.perf_counter()
                    for _ in range(n_bench):
                        wp.capture_launch(g_m)
                    wp.synchronize()
                    dt_bench = time.perf_counter() - t_s
                    finite = bool(np.all(np.isfinite(s0_m.body_q.numpy())))
                    rate = n_bench * num_worlds / dt_bench
                    emit(
                        f"  SolverMuJoCo(use_mjc_contacts={use_mjc_contacts}, worlds={num_worlds:4d}): "
                        f"{rate:10,.0f} env ctrl-steps/s (4x2.5ms substeps), finite={finite}, "
                        f"setup={t_s - t_b:.1f}s"
                    )
                except (RuntimeError, ValueError, TypeError, AttributeError):
                    emit(
                        f"  SolverMuJoCo(use_mjc_contacts={use_mjc_contacts}, worlds={num_worlds}) FAILED:\n"
                        + traceback.format_exc()
                    )

        # ==================================================================
        # TEST B: Parallel-Jaw Controlled Sliding & Pivoting on Real RJ45 Plug
        # ==================================================================
        emit("\n--- TEST B: Parallel-Jaw Controlled Sliding & Pivoting on Real RJ45 Plug ---")
        try:

            def run_jaw_pivot_trial(
                label: str, squeeze_kp: float, target_gap_mm: float, capture_rtx: bool = False
            ) -> dict[str, float]:
                b = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
                b.add_ground_plane()

                # RJ45 plug half-width along X is ~5.8 mm (11.68 mm standard RJ45 width)
                p_verts = np.array(plug_mesh.vertices, dtype=np.float32)
                plug_half_x = 0.5 * float(p_verts[:, 0].max() - p_verts[:, 0].min())
                plug_half_y = 0.5 * float(p_verts[:, 1].max() - p_verts[:, 1].min())
                plug_z = 0.06

                plug_cfg = newton.ModelBuilder.ShapeConfig(
                    mu=0.6, mu_torsional=0.008, mu_rolling=0.001, density=1.5e3, gap=0.001
                )
                jaw_cfg = newton.ModelBuilder.ShapeConfig(
                    mu=0.6, mu_torsional=0.008, mu_rolling=0.001, density=2.0e3, gap=0.001
                )
                ramp_cfg = newton.ModelBuilder.ShapeConfig(mu=0.15, mu_torsional=0.0, density=2.0e3, gap=0.001)

                # Free RJ45 plug + latch (6-DoF free body!)
                plug_start = wp.vec3(0.0, 0.0, plug_z)
                pb = b.add_link(xform=wp.transform(plug_start, wp.quat_identity()), label="plug")
                b.add_shape_mesh(pb, mesh=plug_mesh, cfg=plug_cfg)
                j_free = b.add_joint_free(parent=-1, child=pb)
                b.add_articulation([j_free])

                # Parallel-jaw carriage translating ONLY along +Y (zero wrist pitch!)
                carriage = b.add_link(
                    xform=wp.transform(wp.vec3(0.0, -0.003, plug_z), wp.quat_identity()), label="carriage"
                )
                # Two finger pads (prismatic along ±X relative to carriage)
                pad_hx, pad_hy, pad_hz = 0.003, 0.009, 0.008
                l_pad = b.add_link(
                    xform=wp.transform(wp.vec3(-(plug_half_x + pad_hx + 0.001), -0.003, plug_z), wp.quat_identity()),
                    label="left_jaw",
                )
                b.add_shape_box(l_pad, hx=pad_hx, hy=pad_hy, hz=pad_hz, cfg=jaw_cfg)
                r_pad = b.add_link(
                    xform=wp.transform(wp.vec3(+(plug_half_x + pad_hx + 0.001), -0.003, plug_z), wp.quat_identity()),
                    label="right_jaw",
                )
                b.add_shape_box(r_pad, hx=pad_hx, hy=pad_hy, hz=pad_hz, cfg=jaw_cfg)

                j_car = b.add_joint_prismatic(
                    parent=-1,
                    child=carriage,
                    axis=(0.0, 1.0, 0.0),
                    parent_xform=wp.transform(wp.vec3(0.0, -0.003, plug_z), wp.quat_identity()),
                    child_xform=wp.transform_identity(),
                    target_ke=500.0,
                    target_kd=40.0,
                    limit_lower=-0.05,
                    limit_upper=0.08,
                )
                j_left = b.add_joint_prismatic(
                    parent=carriage,
                    child=l_pad,
                    axis=(1.0, 0.0, 0.0),
                    parent_xform=wp.transform(wp.vec3(-(plug_half_x + pad_hx + 0.001), 0.0, 0.0), wp.quat_identity()),
                    child_xform=wp.transform_identity(),
                    target_ke=squeeze_kp,
                    target_kd=max(2.0, 0.1 * squeeze_kp),
                    limit_lower=-0.015,
                    limit_upper=0.015,
                )
                j_right = b.add_joint_prismatic(
                    parent=carriage,
                    child=r_pad,
                    axis=(-1.0, 0.0, 0.0),
                    parent_xform=wp.transform(wp.vec3(+(plug_half_x + pad_hx + 0.001), 0.0, 0.0), wp.quat_identity()),
                    child_xform=wp.transform_identity(),
                    target_ke=squeeze_kp,
                    target_kd=max(2.0, 0.1 * squeeze_kp),
                    limit_lower=-0.015,
                    limit_upper=0.015,
                )
                b.add_articulation([j_car, j_left, j_right])

                # Angled faceplate / chamfer ahead of plug nose: tilts +25 deg about X so pushing straight
                # along +Y exerts an upward-pitching torque on the plug nose!
                ramp_rot = wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), math.radians(-25.0))
                b.add_shape_box(
                    -1,
                    hx=0.035,
                    hy=0.004,
                    hz=0.025,
                    xform=wp.transform(wp.vec3(0.0, plug_half_y + 0.016, plug_z - 0.002), ramp_rot),
                    cfg=ramp_cfg,
                )

                m = b.finalize()
                st0 = m.state()
                st1 = m.state()
                ct = m.control()
                cp_j = newton.CollisionPipeline(m)
                con_j = cp_j.contacts()
                sol = SolverMuJoCo(
                    m, use_mujoco_contacts=False, iterations=40, ls_iterations=20, nconmax=128, njmax=512
                )

                vrtx = None
                frames_j: list[np.ndarray] = []
                if capture_rtx:
                    vrtx = ViewerRTX(width=512, height=384, headless=True, async_rendering=False, environment="studio")
                    vrtx.set_model(m)
                    vrtx.set_camera(pos=wp.vec3(0.065, -0.025, plug_z + 0.025), pitch=-20.0, yaw=150.0)

                squeeze_m = 0.001 + (target_gap_mm / 1000.0)  # +1mm closes contact + penetration into PD spring
                n_frames = 80
                for fr in range(n_frames):
                    # First 20 frames: pinch securely; frames 20..79: translate carriage +22 mm into angled chamfer
                    y_tgt = 0.0 if fr < 20 else 0.022 * ((fr - 20) / 59.0)
                    # joint_target_pos order: free(7?) -> actually prismatic targets are last 3 DOFs
                    jt = np.zeros(m.joint_dof_count, dtype=np.float32)
                    jt[-3] = y_tgt
                    jt[-2] = squeeze_m
                    jt[-1] = squeeze_m
                    ct.joint_target_pos.assign(jt)
                    for _ in range(8):
                        cp_j.collide(st0, con_j)
                        sol.step(st0, st1, ct, con_j, 0.002)
                        st0, st1 = st1, st0
                    if vrtx is not None:
                        vrtx.begin_frame(fr / 60.0)
                        vrtx.log_state(st0)
                        vrtx.end_frame()
                        frames_j.append(vrtx.get_frame().numpy().copy())

                if vrtx is not None:
                    vrtx.close()
                    files[f"jaw_pivot_{label}_start.png"] = _encode_png(frames_j[19])
                    files[f"jaw_pivot_{label}_end.png"] = _encode_png(frames_j[-1])
                    files[f"jaw_pivot_{label}.mp4"] = _encode_mp4(frames_j, fps=30)

                bq = st0.body_q.numpy()
                plug_q = bq[pb]
                car_q = bq[carriage]
                pitch_deg = _quat_pitch_deg(plug_q[3:7])
                rel_y_mm = (float(plug_q[1]) - float(car_q[1])) * 1000.0
                rel_z_mm = (float(plug_q[2]) - float(car_q[2])) * 1000.0
                dropped = abs(rel_z_mm) > 20.0 or abs(rel_y_mm) > 35.0
                res = {
                    "pitch_deg": pitch_deg,
                    "rel_y_mm": rel_y_mm,
                    "rel_z_mm": rel_z_mm,
                    "car_y_mm": float(car_q[1]) * 1000.0,
                    "dropped": float(dropped),
                }
                emit(
                    f"  Jaw trial [{label:12s}] (kp={squeeze_kp:5.0f}, squeeze={target_gap_mm:.1f}mm): "
                    f"plug_pitch={pitch_deg:+6.2f} deg, in-hand_dy={rel_y_mm:+6.2f} mm, "
                    f"in-hand_dz={rel_z_mm:+6.2f} mm, car_y={res['car_y_mm']:+5.2f} mm, dropped={dropped}"
                )
                return res

            run_jaw_pivot_trial("tight", squeeze_kp=600.0, target_gap_mm=3.0, capture_rtx=False)
            run_jaw_pivot_trial("slip_med", squeeze_kp=120.0, target_gap_mm=1.5, capture_rtx=True)
            run_jaw_pivot_trial("slip_light", squeeze_kp=40.0, target_gap_mm=1.0, capture_rtx=False)
        except (RuntimeError, ValueError, TypeError, AttributeError):
            emit(f"TEST B FAILED:\n{traceback.format_exc()}")

        # ==================================================================
        # TEST C: Rendering Throughput — OVRTX (ViewerRTX + direct CUDA DLPack) vs SensorCamera
        # ==================================================================
        emit("\n--- TEST C: Rendering Throughput Benchmark (L4) ---")
        try:
            # Build a clean multi-world RJ45 scene for batched SensorCamera & single-scene OVRTX timings
            def make_rj45_render_model(n_worlds: int) -> newton.Model:
                eb = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
                cfg = newton.ModelBuilder.ShapeConfig(mu=0.5, density=1.2e3)
                eb.add_shape_mesh(-1, mesh=socket_mesh, xform=wp.transform(sc, wp.quat_identity()), cfg=cfg)
                p0 = wp.vec3(pc[0], pc[1] + plug_y_offset * 0.4, pc[2])
                pb = eb.add_link(xform=wp.transform(p0, wp.quat_identity()), label="plug")
                eb.add_shape_mesh(pb, mesh=plug_mesh, cfg=cfg)
                lb = eb.add_link(
                    xform=wp.transform(wp.vec3(lc[0], lc[1] + plug_y_offset * 0.4, lc[2]), wp.quat_identity()),
                    label="latch",
                )
                eb.add_shape_mesh(lb, mesh=latch_mesh, cfg=cfg)
                fb = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
                fb.add_ground_plane()
                fb.replicate(eb, n_worlds)
                return fb.finalize()

            m1 = make_rj45_render_model(1)
            st1 = m1.state()

            # C1: ViewerRTX (ovrtx + ovstage) at 128x128, 256x256, 320x240 (sync & async)
            for w, h in ((128, 128), (256, 256), (320, 240)):
                for async_r in (False, True):
                    v = ViewerRTX(width=w, height=h, headless=True, async_rendering=async_r, environment="studio")
                    v.set_model(m1)
                    v.set_camera(
                        pos=wp.vec3(float(sc[0]) + 0.055, float(sc[1]) - 0.045, float(sc[2]) + 0.025),
                        pitch=-22.0,
                        yaw=140.0,
                    )
                    # Warmup
                    for i in range(5):
                        v.begin_frame(i / 60.0)
                        v.log_state(st1)
                        v.end_frame()
                        _ = v.get_frame()
                    # Benchmark step-only vs step+get_frame
                    n_it = 60
                    t0 = time.perf_counter()
                    for i in range(n_it):
                        v.begin_frame((i + 5) / 60.0)
                        v.log_state(st1)
                        v.end_frame()
                        _ = v.get_frame()
                    dt = time.perf_counter() - t0
                    emit(
                        f"  ViewerRTX {w}x{h} (async={async_r!s:5s}, with get_frame): "
                        f"{n_it / dt:6.1f} fps ({dt / n_it * 1000:5.2f} ms/frame)"
                    )
                    # Test direct CUDA DLPack zero-copy readback from underlying ovrtx renderer
                    if (w, h) == (256, 256) and not async_r:
                        rtx_obj = v._rtx
                        rp_path = v._render_product_path
                        rv_path = v._render_var_path
                        ord_base = v._ovstage_ordinal
                        # Benchmark direct ovrtx.Renderer.step + Device.CUDA DLPack -> torch.Tensor!
                        t_cu = time.perf_counter()
                        last_shape = None
                        last_dtype = None
                        for i in range(n_it):
                            prods = rtx_obj.step({rp_path}, 1.0 / 60.0, ordinal=ord_base)
                            rv_out = prods[rp_path].frames[0].render_vars[rv_path]
                            with rv_out.map(device=importlib.import_module("ovrtx").Device.CUDA) as mapped:
                                tensor = torch.from_dlpack(mapped)
                                last_shape = tuple(tensor.shape)
                                last_dtype = str(tensor.dtype)
                        torch.cuda.synchronize()
                        dt_cu = time.perf_counter() - t_cu
                        emit(
                            f"  Direct ovrtx.step + Device.CUDA DLPack->Torch 256x256: "
                            f"{n_it / dt_cu:6.1f} fps ({dt_cu / n_it * 1000:5.2f} ms/frame), "
                            f"shape={last_shape}, dtype={last_dtype}"
                        )
                    v.close()

            # C2: Batched SensorCamera (Warp & OptiX) across parallel worlds!
            for cam_backend in ("warp", "optix"):
                for n_w in (64, 256, 1024):
                    mw = make_rj45_render_model(n_w)
                    stw = mw.state()
                    for w, h in ((128, 128), (256, 256)):
                        try:
                            scam = SensorCamera(mw, width=w, height=h, backend=cam_backend, sample_count=1)
                            scam.create_default_light()
                            col = scam.allocate_image_color()
                            dep = scam.allocate_image_depth()
                            cam_pos = np.array(
                                [float(sc[0]) + 0.055, float(sc[1]) - 0.045, float(sc[2]) + 0.025], dtype=np.float32
                            )
                            look_at = np.array([float(sc[0]), float(sc[1]) - 0.005, float(sc[2])], dtype=np.float32)
                            fwd = look_at - cam_pos
                            fwd /= np.linalg.norm(fwd)
                            right = np.cross(fwd, np.array([0.0, 0.0, 1.0], dtype=np.float32))
                            right /= np.linalg.norm(right)
                            up = np.cross(right, fwd)
                            rot_m = np.stack([right, up, -fwd], axis=1)
                            q_cam = wp.quat_from_matrix(wp.mat33(*rot_m.flatten().tolist()))
                            tf_one = wp.transform(wp.vec3(*cam_pos.tolist()), q_cam)
                            rays = scam.compute_camera_rays_pinhole(w, h, math.radians(45.0))
                            cam_tfs = wp.array([[tf_one]] * n_w, dtype=wp.transformf, device=mw.device)
                            try:
                                scam.update(
                                    stw, camera_transforms=cam_tfs, camera_rays=rays, color_image=col, depth_image=dep
                                )
                            except (ValueError, TypeError, RuntimeError):
                                cam_tfs = wp.array([tf_one] * n_w, dtype=wp.transformf, device=mw.device)
                                scam.update(
                                    stw, camera_transforms=cam_tfs, camera_rays=rays, color_image=col, depth_image=dep
                                )
                            wp.synchronize()
                            n_it = 20
                            t0 = time.perf_counter()
                            for _ in range(n_it):
                                scam.update(
                                    stw, camera_transforms=cam_tfs, camera_rays=rays, color_image=col, depth_image=dep
                                )
                            wp.synchronize()
                            dt = time.perf_counter() - t0
                            fps_total = n_it * n_w / dt
                            vram_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)
                            emit(
                                f"  SensorCamera({cam_backend:5s}) {w}x{h} RGB+D x {n_w:4d} worlds: "
                                f"{fps_total:9,.0f} frames/s ({dt / n_it * 1000:6.2f} ms/batch), "
                                f"torch_peak={vram_mb:.0f} MB"
                            )
                        except (RuntimeError, ValueError, TypeError, AttributeError):
                            emit(
                                f"  SensorCamera({cam_backend}) {w}x{h} x {n_w} FAILED: "
                                + traceback.format_exc().splitlines()[-1]
                            )
        except (RuntimeError, ValueError, TypeError, AttributeError):
            emit(f"TEST C FAILED:\n{traceback.format_exc()}")

        # Check peak GPU VRAM via nvidia-smi
        emit("\n" + _run_cmd(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv"]))

    finally:
        _save_caches()

    return {"log": "\n".join(log), "files": files}


@app.function(image=image, gpu="L4", timeout=1800, volumes={"/cache": kernel_cache})
def probe_environment_and_rj45(num_frames: int = 120) -> dict[str, Any]:
    """Run Phases 1-3 diagnostic probe on a Modal L4."""
    report: dict[str, Any] = {"sections": {}, "files": {}}

    p1: list[str] = []
    p1.append(_run_cmd(["nvidia-smi"]))
    p1.append(_run_cmd(["vulkaninfo", "--summary"]))
    for icd_dir in ("/etc/vulkan/icd.d", "/usr/share/vulkan/icd.d", "/etc/vulkan/implicit_layer.d"):
        path = Path(icd_dir)
        entries = sorted(p.name for p in path.iterdir()) if path.exists() else ["<missing>"]
        p1.append(f"{icd_dir}: {entries}")
    p1.append(
        f"VK_ICD_FILENAMES={os.environ.get('VK_ICD_FILENAMES')!r} VK_DRIVER_FILES={os.environ.get('VK_DRIVER_FILES')!r}"
    )

    pkgs = ["newton", "warp-lang", "mujoco", "mujoco-warp", "ovrtx", "ovstage", "usd-core", "torch", "numpy"]
    p1.append("\nInstalled packages:")
    for pkg in pkgs:
        p1.append(f"  {pkg}: {_pkg_version(pkg)}")

    report["sections"]["phase1_env"] = "\n".join(p1)
    return report


@app.function(image=image, gpu="L4", timeout=300)
def inspect_apis() -> str:
    """Fast (~15s) inspection of ViewerRTX, SolverMuJoCo, SensorCamera, Gaussian, and ovrtx render outputs."""
    import newton
    import newton.sensors
    import newton.solvers
    import newton.viewer
    import ovrtx

    parts: list[str] = []
    parts.append(f"newton.solvers: {[m for m in dir(newton.solvers) if not m.startswith('_')]}")
    parts.append(f"newton.sensors: {[m for m in dir(newton.sensors) if not m.startswith('_')]}")
    parts.append(f"ViewerRTX: {[m for m in dir(newton.viewer.ViewerRTX) if not m.startswith('__')]}")
    parts.append(f"ovrtx: {[m for m in dir(ovrtx) if not m.startswith('_')]}")
    return "\n".join(parts)


@app.function(image=image, gpu="L4", timeout=1200, volumes={"/cache": kernel_cache})
def benchmark_jaw_and_cameras() -> dict[str, Any]:
    """Run Test B (parallel-jaw sliding/pivoting on RJ45) + Test C (SensorCamera Warp + multi-camera OVRTX)."""
    _restore_caches()
    t_all = time.perf_counter()
    log: list[str] = []
    files: dict[str, bytes] = {}

    def emit(msg: str) -> None:
        line = f"[{time.perf_counter() - t_all:6.1f}s] {msg}"
        print(line, flush=True)
        log.append(line)

    try:
        import newton
        import newton.examples
        import newton.usd
        import numpy as np
        import ovrtx
        import ovstage
        import torch
        import warp as wp
        from newton.sensors import SensorCamera
        from newton.solvers import SolverMuJoCo
        from newton.viewer import ViewerRTX
        from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdRender

        wp.init()
        usd_path = newton.examples.get_asset("rj45_plug.usd")
        stage = Usd.Stage.Open(usd_path)

        def load_rj45_mesh(prim_path: str, max_res: int = 64, gap: float = 0.002) -> tuple[newton.Mesh, wp.vec3]:
            prim = stage.GetPrimAtPath(prim_path)
            usd_mesh = newton.usd.get_mesh(prim, load_normals=True)
            tf = newton.usd.get_transform(prim, local=False)
            pos = wp.transform_get_translation(tf)
            verts = np.array(usd_mesh.vertices, dtype=np.float32)
            inds = np.array(usd_mesh.indices, dtype=np.int32)
            norms = np.array(usd_mesh.normals, dtype=np.float32) if usd_mesh.normals is not None else None
            mesh = newton.Mesh(verts, inds, normals=norms)
            mesh.build_sdf(max_resolution=max_res, narrow_band_range=(-2.0 * gap, 2.0 * gap), margin=gap)
            return mesh, pos

        socket_mesh, sc = load_rj45_mesh("/World/Socket")
        plug_mesh, pc = load_rj45_mesh("/World/Plug")
        latch_mesh, lc = load_rj45_mesh("/World/Latch")
        emit("Loaded RJ45 CAD meshes & SDFs")

        # ------------------------------------------------------------------
        # TEST B: Parallel-Jaw Controlled Sliding & Pivoting on Real RJ45 Plug
        # ------------------------------------------------------------------
        emit("\n--- TEST B: Parallel-Jaw Controlled Sliding & Pivoting (SolverMuJoCo + SDF) ---")
        try:
            p_verts = np.array(plug_mesh.vertices, dtype=np.float32)
            p_min, p_max = p_verts.min(axis=0), p_verts.max(axis=0)
            plug_hx = 0.5 * float(p_max[0] - p_min[0])
            plug_hy = 0.5 * float(p_max[1] - p_min[1])
            plug_mid_y = 0.5 * float(p_min[1] + p_max[1])
            emit(
                f"  Plug mesh bounds (mm): min={p_min * 1000}, max={p_max * 1000}, "
                f"hx={plug_hx * 1000:.2f}, hy={plug_hy * 1000:.2f}, mid_y={plug_mid_y * 1000:.2f}"
            )

            def run_jaw_pivot_trial(
                label: str,
                squeeze_kp: float,
                squeeze_mm: float,
                mu_pad: float = 0.6,
                mu_torsional: float = 0.008,
                capture_rtx: bool = False,
            ) -> dict[str, float]:
                b = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
                b.add_ground_plane()

                plug_z = 0.06
                plug_cfg = newton.ModelBuilder.ShapeConfig(
                    mu=mu_pad, mu_torsional=mu_torsional, mu_rolling=0.001, density=1.5e3, gap=0.001
                )
                jaw_cfg = newton.ModelBuilder.ShapeConfig(
                    mu=mu_pad, mu_torsional=mu_torsional, mu_rolling=0.001, density=2.0e3, gap=0.001
                )
                palm_cfg = newton.ModelBuilder.ShapeConfig(mu=0.3, density=2.0e3, has_shape_collision=False)
                ramp_cfg = newton.ModelBuilder.ShapeConfig(mu=0.12, mu_torsional=0.0, density=2.0e3, gap=0.001)

                # Free 6-DoF RJ45 plug + articulated latch!
                plug_start = wp.vec3(0.0, 0.0, plug_z)
                pb = b.add_link(xform=wp.transform(plug_start, wp.quat_identity()), label="plug")
                b.add_shape_mesh(pb, mesh=plug_mesh, cfg=plug_cfg)
                lb = b.add_link(xform=wp.transform(plug_start + (lc - pc), wp.quat_identity()), label="latch")
                b.add_shape_mesh(lb, mesh=latch_mesh, cfg=plug_cfg)
                j_free = b.add_joint_free(parent=-1, child=pb)
                j_latch = b.add_joint_revolute(
                    parent=pb,
                    child=lb,
                    axis=(-1.0, 0.0, 0.0),
                    parent_xform=wp.transform(lc - pc, wp.quat_identity()),
                    child_xform=wp.transform_identity(),
                    target_ke=0.02,
                    target_kd=0.002,
                    limit_lower=-0.2,
                    limit_upper=0.3,
                    collision_filter_parent=True,
                )
                b.add_articulation([j_free, j_latch])

                # Parallel-jaw gripper pinching the plug body mid-section (mid_y ~ -21mm), translating ONLY along +Y!
                pinch_y = plug_mid_y
                carriage = b.add_link(
                    xform=wp.transform(wp.vec3(0.0, pinch_y, plug_z), wp.quat_identity()), label="carriage"
                )
                b.add_shape_box(
                    carriage,
                    hx=0.016,
                    hy=0.004,
                    hz=0.007,
                    xform=wp.transform(wp.vec3(0.0, -0.032, 0.0), wp.quat_identity()),
                    cfg=palm_cfg,
                )

                pad_hx, pad_hy, pad_hz = 0.003, 0.009, 0.007
                clear_x = 0.0012
                l_pad = b.add_link(
                    xform=wp.transform(wp.vec3(-(plug_hx + pad_hx + clear_x), pinch_y, plug_z), wp.quat_identity()),
                    label="left_jaw",
                )
                b.add_shape_box(l_pad, hx=pad_hx, hy=pad_hy, hz=pad_hz, cfg=jaw_cfg)
                r_pad = b.add_link(
                    xform=wp.transform(wp.vec3(+(plug_hx + pad_hx + clear_x), pinch_y, plug_z), wp.quat_identity()),
                    label="right_jaw",
                )
                b.add_shape_box(r_pad, hx=pad_hx, hy=pad_hy, hz=pad_hz, cfg=jaw_cfg)

                j_car = b.add_joint_prismatic(
                    parent=-1,
                    child=carriage,
                    axis=(0.0, 1.0, 0.0),
                    parent_xform=wp.transform(wp.vec3(0.0, pinch_y, plug_z), wp.quat_identity()),
                    child_xform=wp.transform_identity(),
                    target_ke=800.0,
                    target_kd=50.0,
                    limit_lower=-0.05,
                    limit_upper=0.08,
                )
                j_left = b.add_joint_prismatic(
                    parent=carriage,
                    child=l_pad,
                    axis=(1.0, 0.0, 0.0),
                    parent_xform=wp.transform(wp.vec3(-(plug_hx + pad_hx + clear_x), 0.0, 0.0), wp.quat_identity()),
                    child_xform=wp.transform_identity(),
                    target_ke=squeeze_kp,
                    target_kd=max(2.0, 0.12 * squeeze_kp),
                    limit_lower=-0.015,
                    limit_upper=0.015,
                )
                j_right = b.add_joint_prismatic(
                    parent=carriage,
                    child=r_pad,
                    axis=(-1.0, 0.0, 0.0),
                    parent_xform=wp.transform(wp.vec3(+(plug_hx + pad_hx + clear_x), 0.0, 0.0), wp.quat_identity()),
                    child_xform=wp.transform_identity(),
                    target_ke=squeeze_kp,
                    target_kd=max(2.0, 0.12 * squeeze_kp),
                    limit_lower=-0.015,
                    limit_upper=0.015,
                )
                b.add_articulation([j_car, j_left, j_right])

                # Angled chamfer / faceplate ahead of plug nose (+Y): tilted -28 deg about X so straight +Y push
                # pitches the plug nose upward about +X!
                ramp_rot = wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), math.radians(-28.0))
                b.add_shape_box(
                    -1,
                    hx=0.032,
                    hy=0.004,
                    hz=0.022,
                    xform=wp.transform(wp.vec3(0.0, float(p_max[1]) + 0.012, plug_z - 0.003), ramp_rot),
                    cfg=ramp_cfg,
                )

                m = b.finalize()
                st0 = m.state()
                st1 = m.state()
                ct = m.control()
                tgt_attr = ct.joint_target_q

                cp_j = newton.CollisionPipeline(m)
                con_j = cp_j.contacts()
                sol = SolverMuJoCo(
                    m, use_mujoco_contacts=False, iterations=40, ls_iterations=20, nconmax=128, njmax=512
                )

                vrtx = None
                frames_j: list[np.ndarray] = []
                if capture_rtx:
                    vrtx = ViewerRTX(width=512, height=384, headless=True, async_rendering=False, environment="studio")
                    vrtx.set_model(m)
                    vrtx.set_camera(pos=wp.vec3(0.085, -0.025, plug_z + 0.028), pitch=-18.0, yaw=165.0)

                squeeze_m = clear_x + (squeeze_mm / 1000.0)
                n_frames = 90
                peak_pitch = 0.0
                for fr in range(n_frames):
                    y_tgt = 0.0 if fr < 25 else 0.024 * ((fr - 25) / 64.0)
                    jt = np.zeros(len(tgt_attr), dtype=np.float32)
                    jt[-3] = y_tgt
                    jt[-2] = squeeze_m
                    jt[-1] = squeeze_m
                    tgt_attr.assign(jt)
                    for _ in range(8):
                        cp_j.collide(st0, con_j)
                        sol.step(st0, st1, ct, con_j, 0.002)
                        st0, st1 = st1, st0
                    bq = st0.body_q.numpy()
                    p_deg = _quat_pitch_deg(bq[pb, 3:7])
                    if abs(p_deg) > abs(peak_pitch):
                        peak_pitch = p_deg
                    if vrtx is not None:
                        vrtx.begin_frame(fr / 60.0)
                        vrtx.log_state(st0)
                        vrtx.end_frame()
                        frames_j.append(vrtx.get_frame().numpy().copy())

                if vrtx is not None:
                    vrtx.close()
                    files[f"jaw_pivot_{label}_start.png"] = _encode_png(frames_j[24])
                    files[f"jaw_pivot_{label}_mid.png"] = _encode_png(frames_j[55])
                    files[f"jaw_pivot_{label}_end.png"] = _encode_png(frames_j[-1])
                    files[f"jaw_pivot_{label}.mp4"] = _encode_mp4(frames_j, fps=30)

                bq = st0.body_q.numpy()
                plug_q = bq[pb]
                car_q = bq[carriage]
                l_q = bq[l_pad]
                r_q = bq[r_pad]
                pitch_deg = _quat_pitch_deg(plug_q[3:7])
                rel_y_mm = (float(plug_q[1]) - float(car_q[1]) + plug_mid_y) * 1000.0
                rel_z_mm = (float(plug_q[2]) - float(car_q[2])) * 1000.0
                jaw_gap_mm = (float(r_q[0]) - float(l_q[0]) - 2.0 * pad_hx) * 1000.0
                dropped = abs(rel_z_mm) > 20.0 or abs(rel_y_mm) > 35.0
                emit(
                    f"  Jaw [{label:10s}] kp={squeeze_kp:5.0f} sq={squeeze_mm:.1f}mm: "
                    f"final_pitch={pitch_deg:+6.2f} deg (peak={peak_pitch:+6.2f}), "
                    f"in-hand dy={rel_y_mm:+6.2f} mm, dz={rel_z_mm:+6.2f} mm, "
                    f"jaw_gap={jaw_gap_mm:.2f} mm, car_y={(float(car_q[1]) - pinch_y) * 1000:+5.2f} mm, "
                    f"dropped={dropped}"
                )
                return {"pitch_deg": pitch_deg, "peak_pitch": peak_pitch, "rel_y_mm": rel_y_mm, "rel_z_mm": rel_z_mm}

            run_jaw_pivot_trial("tight", squeeze_kp=800.0, squeeze_mm=3.0, capture_rtx=True)
            run_jaw_pivot_trial("slip_med", squeeze_kp=120.0, squeeze_mm=1.2, capture_rtx=True)
            run_jaw_pivot_trial("slip_soft", squeeze_kp=45.0, squeeze_mm=0.8, capture_rtx=False)
        except (RuntimeError, ValueError, TypeError, AttributeError):
            emit(f"  TEST B FAILED:\n{traceback.format_exc()}")

        # ------------------------------------------------------------------
        # TEST C1: SensorCamera (Warp backend) — visual comparison + batched throughput!
        # ------------------------------------------------------------------
        emit("\n--- TEST C1: Newton SensorCamera (Warp) Visual + Batched Throughput ---")
        cam_pos = np.array([float(sc[0]) + 0.055, float(sc[1]) - 0.045, float(sc[2]) + 0.025], dtype=np.float32)
        look_at = np.array([float(sc[0]), float(sc[1]) - 0.005, float(sc[2])], dtype=np.float32)
        fwd = look_at - cam_pos
        fwd /= np.linalg.norm(fwd)
        right = np.cross(fwd, np.array([0.0, 0.0, 1.0], dtype=np.float32))
        right /= np.linalg.norm(right)
        up = np.cross(right, fwd)
        rot_m = np.stack([right, up, -fwd], axis=1)
        q_cam = wp.quat_from_matrix(wp.mat33(*rot_m.flatten().tolist()))
        cam_xform = wp.transform(wp.vec3(*cam_pos.tolist()), q_cam)

        def make_cam_model(n_worlds: int) -> newton.Model:
            eb = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
            cfg = newton.ModelBuilder.ShapeConfig(mu=0.5, density=1.2e3)
            eb.add_shape_mesh(-1, mesh=socket_mesh, xform=wp.transform(sc, wp.quat_identity()), cfg=cfg, opacity=0.45)
            p0 = wp.vec3(pc[0], pc[1] - 0.008, pc[2])
            pb = eb.add_link(xform=wp.transform(p0, wp.quat_identity()), label="plug")
            eb.add_shape_mesh(pb, mesh=plug_mesh, cfg=cfg)
            lb = eb.add_link(xform=wp.transform(p0 + (lc - pc), wp.quat_identity()), label="latch")
            eb.add_shape_mesh(lb, mesh=latch_mesh, cfg=cfg)
            eb.add_site(-1, xform=cam_xform, label="wrist_cam")
            fb = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
            fb.add_ground_plane()
            fb.replicate(eb, n_worlds)
            return fb.finalize()

        # Visual comparison PNG at 512x384 (4 spp)
        try:
            m1_cam = make_cam_model(1)
            st1_cam = m1_cam.state()
            scam_hi = SensorCamera(
                m1_cam,
                sites="wrist_cam",
                width=512,
                height=384,
                backend="warp",
                sample_count=4,
                default_render_config=SensorCamera.RenderConfig(anti_aliasing=SensorCamera.AntiAliasing.SSAA),
            )
            scam_hi.create_default_light()
            col_hi = scam_hi.allocate_image_color()
            rays_hi = scam_hi.compute_camera_rays_pinhole(512, 384, math.radians(45.0))
            scam_hi.update(st1_cam, camera_rays=rays_hi, color_image=col_hi)
            wp.synchronize()
            arr_u32 = col_hi.numpy()
            rgba = arr_u32.reshape(-1, 384, 512)[0].view(np.uint8).reshape(384, 512, 4)
            files["rj45_sensorcam_warp.png"] = _encode_png(rgba[..., :3])
            emit(f"  Saved rj45_sensorcam_warp.png (shape={arr_u32.shape}, mean RGB={rgba[..., :3].mean():.1f})")
        except (RuntimeError, ValueError, TypeError, AttributeError):
            emit(f"  SensorCamera 512x384 visual failed:\n{traceback.format_exc()}")

        # Batched throughput at 64, 256, 1024 worlds x (128x128, 256x256)
        for n_w in (64, 256, 1024):
            mw = make_cam_model(n_w)
            stw = mw.state()
            for w, h in ((128, 128), (256, 256)):
                try:
                    scam = SensorCamera(mw, sites="wrist_cam", width=w, height=h, backend="warp", sample_count=1)
                    scam.create_default_light()
                    col = scam.allocate_image_color()
                    dep = scam.allocate_image_depth()
                    rays = scam.compute_camera_rays_pinhole(w, h, math.radians(45.0))
                    scam.update(stw, camera_rays=rays, color_image=col, depth_image=dep)
                    wp.synchronize()
                    n_it = 30
                    t0 = time.perf_counter()
                    for _ in range(n_it):
                        scam.update(stw, camera_rays=rays, color_image=col, depth_image=dep)
                    wp.synchronize()
                    dt = time.perf_counter() - t0
                    emit(
                        f"  SensorCamera(warp) {w}x{h} RGB+D x {n_w:4d} worlds: "
                        f"{n_it * n_w / dt:9,.0f} frames/s ({dt / n_it * 1000:6.2f} ms/batch)"
                    )
                except (RuntimeError, ValueError, TypeError, AttributeError):
                    emit(f"  SensorCamera(warp) {w}x{h} x {n_w} FAILED: {traceback.format_exc().splitlines()[-1]}")

        # ------------------------------------------------------------------
        # TEST C2: Batched Multi-Camera OVRTX Throughput (N RenderProducts in 1 step!)
        # ------------------------------------------------------------------
        emit("\n--- TEST C2: Multi-Camera OVRTX Throughput (N RenderProducts in 1 ovrtx.step) ---")
        try:
            # Export a clean USD scene with N spaced RJ45 worlds + N cameras + N RenderProducts
            for n_cams, res, minimal in (
                (16, 128, False),
                (64, 128, False),
                (16, 128, True),
                (64, 128, True),
                (16, 256, True),
            ):
                usd_file = f"/tmp/ovrtx_batch_{n_cams}_{res}.usda"
                st_usd = Usd.Stage.CreateNew(usd_file)
                UsdGeom.SetStageUpAxis(st_usd, UsdGeom.Tokens.z)
                UsdGeom.SetStageMetersPerUnit(st_usd, 1.0)
                UsdGeom.Xform.Define(st_usd, "/World")

                # Studio dome + key light
                dome = UsdLux.DomeLight.Define(st_usd, "/World/Dome")
                dome.CreateIntensityAttr(0.8)
                sun = UsdLux.DistantLight.Define(st_usd, "/World/Sun")
                sun.CreateIntensityAttr(3.0)
                UsdGeom.XformCommonAPI(sun).SetRotate(Gf.Vec3f(45.0, 20.0, 0.0))

                # Shared RenderVar
                UsdGeom.Scope.Define(st_usd, "/Render")
                UsdGeom.Scope.Define(st_usd, "/Render/Vars")
                rv = UsdRender.Var.Define(st_usd, "/Render/Vars/LdrColor")
                rv.CreateSourceNameAttr("LdrColor")
                rv.CreateDataTypeAttr("color4f")

                # Convert plug/socket mesh points once
                s_pts = [Gf.Vec3f(*v.tolist()) for v in np.array(socket_mesh.vertices, dtype=np.float32)]
                s_idx = np.array(socket_mesh.indices, dtype=np.int32).tolist()
                s_cnt = [3] * (len(s_idx) // 3)
                p_pts = [Gf.Vec3f(*v.tolist()) for v in np.array(plug_mesh.vertices, dtype=np.float32)]
                p_idx = np.array(plug_mesh.indices, dtype=np.int32).tolist()
                p_cnt = [3] * (len(p_idx) // 3)

                rp_paths: set[str] = set()
                grid_n = math.ceil(math.sqrt(n_cams))
                for idx in range(n_cams):
                    gx, gy = (idx % grid_n) * 0.25, (idx // grid_n) * 0.25
                    env_p = f"/World/Env_{idx}"
                    env_xf = UsdGeom.Xform.Define(st_usd, env_p)
                    env_xf.AddTranslateOp().Set(Gf.Vec3d(gx, gy, 0.0))

                    ms = UsdGeom.Mesh.Define(st_usd, f"{env_p}/Socket")
                    ms.CreatePointsAttr(s_pts)
                    ms.CreateFaceVertexCountsAttr(s_cnt)
                    ms.CreateFaceVertexIndicesAttr(s_idx)
                    ms.AddTranslateOp().Set(Gf.Vec3d(float(sc[0]), float(sc[1]), float(sc[2])))

                    mp = UsdGeom.Mesh.Define(st_usd, f"{env_p}/Plug")
                    mp.CreatePointsAttr(p_pts)
                    mp.CreateFaceVertexCountsAttr(p_cnt)
                    mp.CreateFaceVertexIndicesAttr(p_idx)
                    mp.AddTranslateOp().Set(Gf.Vec3d(float(pc[0]), float(pc[1]) - 0.008, float(pc[2])))

                    cam = UsdGeom.Camera.Define(st_usd, f"{env_p}/Cam")
                    cam.CreateFocalLengthAttr(24.0)
                    cam.CreateHorizontalApertureAttr(20.0)
                    cam.CreateClippingRangeAttr(Gf.Vec2f(0.005, 10.0))
                    # Look-at transform in local env coordinates
                    mat = Gf.Matrix4d(1.0)
                    mat.SetLookAt(
                        Gf.Vec3d(float(sc[0]) + 0.055, float(sc[1]) - 0.045, float(sc[2]) + 0.025),
                        Gf.Vec3d(float(sc[0]), float(sc[1]) - 0.005, float(sc[2])),
                        Gf.Vec3d(0.0, 0.0, 1.0),
                    )
                    cam.AddTransformOp().Set(mat.GetInverse())

                    rp_p = f"/Render/Product_{idx}"
                    rp = UsdRender.Product.Define(st_usd, rp_p)
                    rp.CreateResolutionAttr(Gf.Vec2i(res, res))
                    rp.CreateCameraRel().SetTargets([Sdf.Path(f"{env_p}/Cam")])
                    rp.CreateOrderedVarsRel().SetTargets([Sdf.Path("/Render/Vars/LdrColor")])
                    rp_paths.add(rp_p)

                st_usd.Save()

                cfg_r = ovrtx.RendererConfig(
                    log_level="error",
                    read_gpu_transforms=True,
                    enable_geometry_streaming=False,
                    enable_minimal=minimal,
                )
                rtx = ovrtx.Renderer(config=cfg_r)
                ovst = ovstage.Stage(f"batch_{n_cams}_{res}_{int(minimal)}")
                rtx.attach_ovstage(ovst)
                ovstage.population.open_usd(ovst, usd_file, 1, 0.0)
                ovst.advance_write_floor(1, ovstage.Scope.ALL).wait()

                # Warmup
                for _ in range(3):
                    prods = rtx.step(rp_paths, 1.0 / 60.0, ordinal=1)
                    for rp_p in rp_paths:
                        with (
                            prods[rp_p]
                            .frames[0]
                            .render_vars["/Render/Vars/LdrColor"]
                            .map(device=ovrtx.Device.CUDA) as mapped
                        ):
                            _ = torch.from_dlpack(mapped)
                torch.cuda.synchronize()

                n_it = 20
                t0 = time.perf_counter()
                for _ in range(n_it):
                    prods = rtx.step(rp_paths, 1.0 / 60.0, ordinal=1)
                    for rp_p in rp_paths:
                        with (
                            prods[rp_p]
                            .frames[0]
                            .render_vars["/Render/Vars/LdrColor"]
                            .map(device=ovrtx.Device.CUDA) as mapped
                        ):
                            _ = torch.from_dlpack(mapped)
                torch.cuda.synchronize()
                dt = time.perf_counter() - t0
                emit(
                    f"  OVRTX multi-camera ({n_cams:2d} x {res}x{res}, minimal={minimal!s:5s}, CUDA DLPack->Torch): "
                    f"{n_it * n_cams / dt:7.1f} frames/s ({dt / n_it * 1000:6.2f} ms/batch)"
                )
                if n_cams == 16 and res == 256 and minimal:
                    prods_s = rtx.step({"/Render/Product_0"}, 1.0 / 60.0, ordinal=1)
                    with (
                        prods_s["/Render/Product_0"]
                        .frames[0]
                        .render_vars["/Render/Vars/LdrColor"]
                        .map(device=ovrtx.Device.CPU) as mapped_s
                    ):
                        arr_s = np.from_dlpack(mapped_s)
                        files["rj45_ovrtx_minimal_256.png"] = _encode_png(arr_s[..., :3].copy())
                rtx.detach_ovstage()
                ovst.destroy()
                rtx.destroy()
        except (RuntimeError, ValueError, TypeError, AttributeError, OSError):
            emit(f"  TEST C2 FAILED:\n{traceback.format_exc()}")

        emit("\n" + _run_cmd(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv"]))
    finally:
        _save_caches()

    return {"log": "\n".join(log), "files": files}


@app.function(image=image, gpu="L4", timeout=600, volumes={"/cache": kernel_cache})
def benchmark_ovrtx_minimal() -> dict[str, Any]:
    """Fresh process to benchmark OVRTX with enable_minimal=True (avoids process-wide mode lock)."""
    _restore_caches()
    t_all = time.perf_counter()
    log: list[str] = []
    files: dict[str, bytes] = {}

    def emit(msg: str) -> None:
        line = f"[{time.perf_counter() - t_all:6.1f}s] {msg}"
        print(line, flush=True)
        log.append(line)

    try:
        import newton
        import newton.examples
        import newton.usd
        import numpy as np
        import ovrtx
        import ovstage
        import torch
        import warp as wp
        from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdRender

        wp.init()
        usd_path = newton.examples.get_asset("rj45_plug.usd")
        stage = Usd.Stage.Open(usd_path)

        def load_raw(prim_path: str) -> tuple[np.ndarray, np.ndarray, wp.vec3]:
            prim = stage.GetPrimAtPath(prim_path)
            um = newton.usd.get_mesh(prim, load_normals=True)
            pos = wp.transform_get_translation(newton.usd.get_transform(prim, local=False))
            return np.array(um.vertices, dtype=np.float32), np.array(um.indices, dtype=np.int32), pos

        sv, si, sc = load_raw("/World/Socket")
        pv, pi, pc = load_raw("/World/Plug")
        s_pts = [Gf.Vec3f(*v.tolist()) for v in sv]
        s_idx = si.tolist()
        s_cnt = [3] * (len(s_idx) // 3)
        p_pts = [Gf.Vec3f(*v.tolist()) for v in pv]
        p_idx = pi.tolist()
        p_cnt = [3] * (len(p_idx) // 3)

        for n_cams, res in ((1, 128), (16, 128), (64, 128), (16, 256)):
            usd_file = f"/tmp/ovrtx_min_{n_cams}_{res}.usda"
            st_usd = Usd.Stage.CreateNew(usd_file)
            UsdGeom.SetStageUpAxis(st_usd, UsdGeom.Tokens.z)
            UsdGeom.SetStageMetersPerUnit(st_usd, 1.0)
            UsdGeom.Xform.Define(st_usd, "/World")
            UsdLux.DomeLight.Define(st_usd, "/World/Dome").CreateIntensityAttr(0.8)
            sun = UsdLux.DistantLight.Define(st_usd, "/World/Sun")
            sun.CreateIntensityAttr(3.0)
            UsdGeom.XformCommonAPI(sun).SetRotate(Gf.Vec3f(45.0, 20.0, 0.0))

            UsdGeom.Scope.Define(st_usd, "/Render")
            UsdGeom.Scope.Define(st_usd, "/Render/Vars")
            rv = UsdRender.Var.Define(st_usd, "/Render/Vars/LdrColor")
            rv.CreateSourceNameAttr("LdrColor")
            rv.CreateDataTypeAttr("color4f")

            rp_paths: set[str] = set()
            grid_n = math.ceil(math.sqrt(n_cams))
            for idx in range(n_cams):
                gx, gy = (idx % grid_n) * 0.25, (idx // grid_n) * 0.25
                env_p = f"/World/Env_{idx}"
                UsdGeom.Xform.Define(st_usd, env_p).AddTranslateOp().Set(Gf.Vec3d(gx, gy, 0.0))
                ms = UsdGeom.Mesh.Define(st_usd, f"{env_p}/Socket")
                ms.CreatePointsAttr(s_pts)
                ms.CreateFaceVertexCountsAttr(s_cnt)
                ms.CreateFaceVertexIndicesAttr(s_idx)
                ms.AddTranslateOp().Set(Gf.Vec3d(float(sc[0]), float(sc[1]), float(sc[2])))
                mp = UsdGeom.Mesh.Define(st_usd, f"{env_p}/Plug")
                mp.CreatePointsAttr(p_pts)
                mp.CreateFaceVertexCountsAttr(p_cnt)
                mp.CreateFaceVertexIndicesAttr(p_idx)
                mp.AddTranslateOp().Set(Gf.Vec3d(float(pc[0]), float(pc[1]) - 0.008, float(pc[2])))
                cam = UsdGeom.Camera.Define(st_usd, f"{env_p}/Cam")
                cam.CreateFocalLengthAttr(24.0)
                cam.CreateHorizontalApertureAttr(20.0)
                cam.CreateClippingRangeAttr(Gf.Vec2f(0.005, 10.0))
                mat = Gf.Matrix4d(1.0)
                mat.SetLookAt(
                    Gf.Vec3d(float(sc[0]) + 0.055, float(sc[1]) - 0.045, float(sc[2]) + 0.025),
                    Gf.Vec3d(float(sc[0]), float(sc[1]) - 0.005, float(sc[2])),
                    Gf.Vec3d(0.0, 0.0, 1.0),
                )
                cam.AddTransformOp().Set(mat.GetInverse())
                rp_p = f"/Render/Product_{idx}"
                rp = UsdRender.Product.Define(st_usd, rp_p)
                rp.CreateResolutionAttr(Gf.Vec2i(res, res))
                rp.CreateCameraRel().SetTargets([Sdf.Path(f"{env_p}/Cam")])
                rp.CreateOrderedVarsRel().SetTargets([Sdf.Path("/Render/Vars/LdrColor")])
                rp_paths.add(rp_p)
            st_usd.Save()

            cfg_r = ovrtx.RendererConfig(
                log_level="error",
                read_gpu_transforms=True,
                enable_geometry_streaming=False,
                enable_minimal=True,
            )
            rtx = ovrtx.Renderer(config=cfg_r)
            ovst = ovstage.Stage(f"min_{n_cams}_{res}")
            rtx.attach_ovstage(ovst)
            ovstage.population.open_usd(ovst, usd_file, 1, 0.0)
            ovst.advance_write_floor(1, ovstage.Scope.ALL).wait()

            for _ in range(3):
                prods = rtx.step(rp_paths, 1.0 / 60.0, ordinal=1)
                for rp_p in rp_paths:
                    with (
                        prods[rp_p]
                        .frames[0]
                        .render_vars["/Render/Vars/LdrColor"]
                        .map(device=ovrtx.Device.CUDA) as mapped
                    ):
                        _ = torch.from_dlpack(mapped)
            torch.cuda.synchronize()

            n_it = 25
            t0 = time.perf_counter()
            for _ in range(n_it):
                prods = rtx.step(rp_paths, 1.0 / 60.0, ordinal=1)
                for rp_p in rp_paths:
                    with (
                        prods[rp_p]
                        .frames[0]
                        .render_vars["/Render/Vars/LdrColor"]
                        .map(device=ovrtx.Device.CUDA) as mapped
                    ):
                        _ = torch.from_dlpack(mapped)
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            emit(
                f"  OVRTX minimal=True ({n_cams:2d} x {res}x{res}, CUDA DLPack->Torch): "
                f"{n_it * n_cams / dt:7.1f} frames/s ({dt / n_it * 1000:6.2f} ms/batch)"
            )
            if n_cams == 16 and res == 256:
                prods_s = rtx.step({"/Render/Product_0"}, 1.0 / 60.0, ordinal=1)
                with (
                    prods_s["/Render/Product_0"]
                    .frames[0]
                    .render_vars["/Render/Vars/LdrColor"]
                    .map(device=ovrtx.Device.CPU) as mapped_s
                ):
                    arr_s = np.from_dlpack(mapped_s)
                    files["rj45_ovrtx_minimal_256.png"] = _encode_png(arr_s[..., :3].copy())
            rtx.detach_ovstage()
            ovst.destroy()
            rtx.destroy()
    except (RuntimeError, ValueError, TypeError, AttributeError, OSError):
        emit(f"OVRTX minimal bench failed:\n{traceback.format_exc()}")
    finally:
        _save_caches()
    return {"log": "\n".join(log), "files": files}


@app.function(image=image, gpu="L4", timeout=1200, volumes={"/cache": kernel_cache})
def benchmark_jaw_and_sensorcam() -> dict[str, Any]:
    """Run corrected Test B (parallel-jaw sliding/pivoting on RJ45) + Test C1 (SensorCamera Warp)."""
    _restore_caches()
    t_all = time.perf_counter()
    log: list[str] = []
    files: dict[str, bytes] = {}

    def emit(msg: str) -> None:
        line = f"[{time.perf_counter() - t_all:6.1f}s] {msg}"
        print(line, flush=True)
        log.append(line)

    try:
        import inspect

        import newton
        import newton.examples
        import newton.usd
        import numpy as np
        import warp as wp
        from newton.sensors import SensorCamera
        from newton.solvers import SolverMuJoCo
        from newton.viewer import ViewerRTX
        from pxr import Usd

        wp.init()
        usd_path = newton.examples.get_asset("rj45_plug.usd")
        stage = Usd.Stage.Open(usd_path)

        def load_rj45_mesh(prim_path: str, max_res: int = 64, gap: float = 0.002) -> tuple[newton.Mesh, wp.vec3]:
            prim = stage.GetPrimAtPath(prim_path)
            usd_mesh = newton.usd.get_mesh(prim, load_normals=True)
            pos = wp.transform_get_translation(newton.usd.get_transform(prim, local=False))
            verts = np.array(usd_mesh.vertices, dtype=np.float32)
            inds = np.array(usd_mesh.indices, dtype=np.int32)
            norms = np.array(usd_mesh.normals, dtype=np.float32) if usd_mesh.normals is not None else None
            mesh = newton.Mesh(verts, inds, normals=norms)
            mesh.build_sdf(max_resolution=max_res, narrow_band_range=(-2.0 * gap, 2.0 * gap), margin=gap)
            return mesh, pos

        socket_mesh, sc = load_rj45_mesh("/World/Socket")
        plug_mesh, pc = load_rj45_mesh("/World/Plug")
        latch_mesh, lc = load_rj45_mesh("/World/Latch")

        # ------------------------------------------------------------------
        # TEST B: Parallel-Jaw Controlled Sliding & Pivoting on Real RJ45 Plug
        # ------------------------------------------------------------------
        emit("\n--- TEST B: Parallel-Jaw Controlled Sliding & Pivoting (SolverMuJoCo + SDF) ---")
        p_verts = np.array(plug_mesh.vertices, dtype=np.float32)
        p_min, p_max = p_verts.min(axis=0), p_verts.max(axis=0)
        # Measure exact plug half-width in the pinch zone (y in [-28mm, -14mm], flat sides of RJ45 body!)
        pinch_y = -0.020
        band = p_verts[(p_verts[:, 1] >= pinch_y - 0.008) & (p_verts[:, 1] <= pinch_y + 0.008)]
        plug_hx_pinch = 0.5 * float(band[:, 0].max() - band[:, 0].min()) if len(band) else 0.00584
        emit(
            f"  Plug pinch-band [-28,-12]mm half-width hx={plug_hx_pinch * 1000:.2f} mm "
            f"(overall max hx={0.5 * float(p_max[0] - p_min[0]) * 1000:.2f} mm)"
        )

        def run_jaw_pivot_trial(
            label: str,
            squeeze_kp: float,
            squeeze_mm: float,
            mu_pad: float = 0.8,
            mu_torsional: float = 0.01,
            capture_rtx: bool = False,
        ) -> dict[str, float]:
            b = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
            b.add_ground_plane()

            plug_z = 0.06
            plug_cfg = newton.ModelBuilder.ShapeConfig(
                mu=mu_pad, mu_torsional=mu_torsional, mu_rolling=0.001, density=1.4e3, gap=0.001
            )
            jaw_cfg = newton.ModelBuilder.ShapeConfig(
                mu=mu_pad, mu_torsional=mu_torsional, mu_rolling=0.001, density=2.0e3, gap=0.001
            )
            palm_cfg = newton.ModelBuilder.ShapeConfig(mu=0.3, density=2.0e3, has_shape_collision=False)
            ramp_cfg = newton.ModelBuilder.ShapeConfig(mu=0.10, mu_torsional=0.0, density=2.0e3, gap=0.001)

            # Free 6-DoF RJ45 plug + articulated latch!
            plug_start = wp.vec3(0.0, 0.0, plug_z)
            pb = b.add_link(xform=wp.transform(plug_start, wp.quat_identity()), label="plug")
            b.add_shape_mesh(pb, mesh=plug_mesh, cfg=plug_cfg)
            lb = b.add_link(xform=wp.transform(plug_start + (lc - pc), wp.quat_identity()), label="latch")
            b.add_shape_mesh(lb, mesh=latch_mesh, cfg=plug_cfg)
            j_free = b.add_joint_free(parent=-1, child=pb)
            j_latch = b.add_joint_revolute(
                parent=pb,
                child=lb,
                axis=(-1.0, 0.0, 0.0),
                parent_xform=wp.transform(lc - pc, wp.quat_identity()),
                child_xform=wp.transform_identity(),
                target_ke=0.02,
                target_kd=0.002,
                limit_lower=-0.2,
                limit_upper=0.3,
                collision_filter_parent=True,
            )
            b.add_articulation([j_free, j_latch])

            # Parallel-jaw gripper starting ALREADY IN CONTACT with the plug's flat sides (zero initial air gap!)
            carriage = b.add_link(
                xform=wp.transform(wp.vec3(0.0, pinch_y, plug_z), wp.quat_identity()), label="carriage"
            )
            b.add_shape_box(
                carriage,
                hx=0.016,
                hy=0.004,
                hz=0.007,
                xform=wp.transform(wp.vec3(0.0, -0.032, 0.0), wp.quat_identity()),
                cfg=palm_cfg,
            )
            pad_hx, pad_hy, pad_hz = 0.003, 0.009, 0.007
            l_pad = b.add_link(
                xform=wp.transform(wp.vec3(-(plug_hx_pinch + pad_hx), pinch_y, plug_z), wp.quat_identity()),
                label="left_jaw",
            )
            b.add_shape_box(l_pad, hx=pad_hx, hy=pad_hy, hz=pad_hz, cfg=jaw_cfg)
            r_pad = b.add_link(
                xform=wp.transform(wp.vec3(+(plug_hx_pinch + pad_hx), pinch_y, plug_z), wp.quat_identity()),
                label="right_jaw",
            )
            b.add_shape_box(r_pad, hx=pad_hx, hy=pad_hy, hz=pad_hz, cfg=jaw_cfg)

            j_car = b.add_joint_prismatic(
                parent=-1,
                child=carriage,
                axis=(0.0, 1.0, 0.0),
                parent_xform=wp.transform(wp.vec3(0.0, pinch_y, plug_z), wp.quat_identity()),
                child_xform=wp.transform_identity(),
                target_ke=1200.0,
                target_kd=60.0,
                limit_lower=-0.05,
                limit_upper=0.08,
            )
            j_left = b.add_joint_prismatic(
                parent=carriage,
                child=l_pad,
                axis=(1.0, 0.0, 0.0),
                parent_xform=wp.transform(wp.vec3(-(plug_hx_pinch + pad_hx), 0.0, 0.0), wp.quat_identity()),
                child_xform=wp.transform_identity(),
                target_ke=squeeze_kp,
                target_kd=max(2.0, 0.15 * squeeze_kp),
                limit_lower=-0.015,
                limit_upper=0.015,
            )
            j_right = b.add_joint_prismatic(
                parent=carriage,
                child=r_pad,
                axis=(-1.0, 0.0, 0.0),
                parent_xform=wp.transform(wp.vec3(+(plug_hx_pinch + pad_hx), 0.0, 0.0), wp.quat_identity()),
                child_xform=wp.transform_identity(),
                target_ke=squeeze_kp,
                target_kd=max(2.0, 0.15 * squeeze_kp),
                limit_lower=-0.015,
                limit_upper=0.015,
            )
            b.add_articulation([j_car, j_left, j_right])

            # Angled chamfer / faceplate ahead of plug nose (+Y): tilted -30 deg about X so straight +Y push
            # applies an upward-pitching torque on the plug nose!
            ramp_rot = wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), math.radians(-30.0))
            b.add_shape_box(
                -1,
                hx=0.030,
                hy=0.004,
                hz=0.020,
                xform=wp.transform(wp.vec3(0.0, float(p_max[1]) + 0.009, plug_z - 0.002), ramp_rot),
                cfg=ramp_cfg,
            )

            m = b.finalize()
            st0 = m.state()
            st1 = m.state()
            ct = m.control()
            cp_j = newton.CollisionPipeline(m)
            con_j = cp_j.contacts()
            sol = SolverMuJoCo(m, use_mujoco_contacts=False, iterations=50, ls_iterations=25, nconmax=128, njmax=512)

            vrtx = None
            frames_j: list[np.ndarray] = []
            if capture_rtx:
                vrtx = ViewerRTX(width=512, height=384, headless=True, async_rendering=False, environment="studio")
                vrtx.set_model(m)
                vrtx.set_camera(pos=wp.vec3(0.090, -0.045, plug_z + 0.032), pitch=-18.0, yaw=155.0)

            squeeze_m = squeeze_mm / 1000.0
            n_frames = 90
            peak_pitch = 0.0
            for fr in range(n_frames):
                # First 15 frames: hold steady pinch; frames 15..89: push straight +Y by +18 mm into angled chamfer
                y_tgt = 0.0 if fr < 15 else 0.018 * ((fr - 15) / 74.0)
                jt = np.zeros(len(ct.joint_target_q), dtype=np.float32)
                jt[-3] = y_tgt
                jt[-2] = squeeze_m
                jt[-1] = squeeze_m
                ct.joint_target_q.assign(jt)
                for _ in range(8):
                    cp_j.collide(st0, con_j)
                    sol.step(st0, st1, ct, con_j, 0.002)
                    st0, st1 = st1, st0
                bq = st0.body_q.numpy()
                p_deg = _quat_pitch_deg(bq[pb, 3:7])
                if abs(p_deg) > abs(peak_pitch):
                    peak_pitch = p_deg
                if vrtx is not None:
                    vrtx.begin_frame(fr / 60.0)
                    vrtx.log_state(st0)
                    vrtx.end_frame()
                    frames_j.append(vrtx.get_frame().numpy().copy())

            if vrtx is not None:
                vrtx.close()
                files[f"jaw_pivot_{label}_start.png"] = _encode_png(frames_j[14])
                files[f"jaw_pivot_{label}_mid.png"] = _encode_png(frames_j[50])
                files[f"jaw_pivot_{label}_end.png"] = _encode_png(frames_j[-1])
                files[f"jaw_pivot_{label}.mp4"] = _encode_mp4(frames_j, fps=30)

            bq = st0.body_q.numpy()
            plug_q = bq[pb]
            car_q = bq[carriage]
            l_q = bq[l_pad]
            r_q = bq[r_pad]
            pitch_deg = _quat_pitch_deg(plug_q[3:7])
            # Plug midpoint in world Y is plug_q[1] + pinch_y (for small angles); compare to carriage Y
            rel_y_mm = ((float(plug_q[1]) + pinch_y) - float(car_q[1])) * 1000.0
            rel_z_mm = (float(plug_q[2]) - float(car_q[2])) * 1000.0
            jaw_gap_mm = (float(r_q[0]) - float(l_q[0]) - 2.0 * pad_hx) * 1000.0
            dropped = abs(rel_z_mm) > 20.0 or abs(rel_y_mm) > 35.0
            emit(
                f"  Jaw [{label:10s}] kp={squeeze_kp:5.0f} sq={squeeze_mm:.1f}mm: "
                f"final_pitch={pitch_deg:+6.2f} deg (peak={peak_pitch:+6.2f}), "
                f"in-hand dy={rel_y_mm:+6.2f} mm, dz={rel_z_mm:+6.2f} mm, "
                f"jaw_gap={jaw_gap_mm:.2f} mm, car_dy={(float(car_q[1]) - pinch_y) * 1000:+5.2f} mm, "
                f"dropped={dropped}"
            )
            return {"pitch_deg": pitch_deg, "peak_pitch": peak_pitch, "rel_y_mm": rel_y_mm, "rel_z_mm": rel_z_mm}

        run_jaw_pivot_trial("tight", squeeze_kp=2500.0, squeeze_mm=2.0, capture_rtx=True)
        run_jaw_pivot_trial("slip_med", squeeze_kp=300.0, squeeze_mm=1.0, capture_rtx=True)
        run_jaw_pivot_trial("slip_soft", squeeze_kp=120.0, squeeze_mm=0.6, capture_rtx=False)

        # ------------------------------------------------------------------
        # TEST C1: SensorCamera (Warp backend) — visual comparison + batched throughput!
        # ------------------------------------------------------------------
        emit("\n--- TEST C1: Newton SensorCamera (Warp) Visual + Batched Throughput ---")
        sig_rays = inspect.signature(SensorCamera.compute_camera_rays_pinhole)
        emit(f"  SensorCamera.compute_camera_rays_pinhole{sig_rays}")

        cam_pos = np.array([float(sc[0]) + 0.055, float(sc[1]) - 0.045, float(sc[2]) + 0.025], dtype=np.float32)
        look_at = np.array([float(sc[0]), float(sc[1]) - 0.005, float(sc[2])], dtype=np.float32)
        fwd = look_at - cam_pos
        fwd /= np.linalg.norm(fwd)
        right = np.cross(fwd, np.array([0.0, 0.0, 1.0], dtype=np.float32))
        right /= np.linalg.norm(right)
        up = np.cross(right, fwd)
        rot_m = np.stack([right, up, -fwd], axis=1)
        q_cam = wp.quat_from_matrix(wp.mat33(*rot_m.flatten().tolist()))
        cam_xform = wp.transform(wp.vec3(*cam_pos.tolist()), q_cam)

        def make_cam_model(n_worlds: int) -> newton.Model:
            eb = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
            cfg = newton.ModelBuilder.ShapeConfig(mu=0.5, density=1.2e3)
            eb.add_shape_mesh(-1, mesh=socket_mesh, xform=wp.transform(sc, wp.quat_identity()), cfg=cfg, opacity=0.45)
            p0 = wp.vec3(pc[0], pc[1] - 0.008, pc[2])
            pb = eb.add_link(xform=wp.transform(p0, wp.quat_identity()), label="plug")
            eb.add_shape_mesh(pb, mesh=plug_mesh, cfg=cfg)
            lb = eb.add_link(xform=wp.transform(p0 + (lc - pc), wp.quat_identity()), label="latch")
            eb.add_shape_mesh(lb, mesh=latch_mesh, cfg=cfg)
            eb.add_site(-1, xform=cam_xform, label="wrist_cam")
            fb = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
            fb.add_ground_plane()
            fb.replicate(eb, n_worlds)
            return fb.finalize()

        def make_rays(scam_obj: Any, w: int, h: int, fov: float) -> Any:
            pnames = [p for p in sig_rays.parameters if p != "self"]
            if len(pnames) >= 3 and "width" in pnames and "height" in pnames:
                return scam_obj.compute_camera_rays_pinhole(width=w, height=h, **{pnames[2]: fov})
            if len(pnames) == 2 and "height" in pnames:
                return scam_obj.compute_camera_rays_pinhole(fov, h)
            return scam_obj.compute_camera_rays_pinhole(fov)

        try:
            m1_cam = make_cam_model(1)
            st1_cam = m1_cam.state()
            scam_hi = SensorCamera(
                m1_cam,
                sites="wrist_cam",
                width=512,
                height=384,
                backend="warp",
                sample_count=4,
                default_render_config=SensorCamera.RenderConfig(anti_aliasing=SensorCamera.AntiAliasing.SSAA),
            )
            scam_hi.create_default_light()
            col_hi = scam_hi.allocate_image_color()
            rays_hi = make_rays(scam_hi, 512, 384, math.radians(45.0))
            scam_hi.update(st1_cam, camera_rays=rays_hi, color_image=col_hi)
            wp.synchronize()
            arr_u32 = col_hi.numpy()
            rgba = arr_u32.reshape(-1, 384, 512)[0].view(np.uint8).reshape(384, 512, 4)
            files["rj45_sensorcam_warp.png"] = _encode_png(rgba[..., :3])
            emit(f"  Saved rj45_sensorcam_warp.png (shape={arr_u32.shape}, mean RGB={rgba[..., :3].mean():.1f})")
        except (RuntimeError, ValueError, TypeError, AttributeError):
            emit(f"  SensorCamera 512x384 visual failed:\n{traceback.format_exc()}")

        for n_w in (64, 256, 1024):
            mw = make_cam_model(n_w)
            stw = mw.state()
            for w, h in ((128, 128), (256, 256)):
                try:
                    scam = SensorCamera(mw, sites="wrist_cam", width=w, height=h, backend="warp", sample_count=1)
                    scam.create_default_light()
                    col = scam.allocate_image_color()
                    dep = scam.allocate_image_depth()
                    rays = make_rays(scam, w, h, math.radians(45.0))
                    scam.update(stw, camera_rays=rays, color_image=col, depth_image=dep)
                    wp.synchronize()
                    n_it = 30
                    t0 = time.perf_counter()
                    for _ in range(n_it):
                        scam.update(stw, camera_rays=rays, color_image=col, depth_image=dep)
                    wp.synchronize()
                    dt = time.perf_counter() - t0
                    emit(
                        f"  SensorCamera(warp) {w}x{h} RGB+D x {n_w:4d} worlds: "
                        f"{n_it * n_w / dt:9,.0f} frames/s ({dt / n_it * 1000:6.2f} ms/batch)"
                    )
                except (RuntimeError, ValueError, TypeError, AttributeError):
                    emit(f"  SensorCamera(warp) {w}x{h} x {n_w} FAILED: {traceback.format_exc().splitlines()[-1]}")

    except (RuntimeError, ValueError, TypeError, AttributeError, OSError):
        emit(f"BENCH3 FAILED:\n{traceback.format_exc()}")
    finally:
        _save_caches()

    return {"log": "\n".join(log), "files": files}


@app.local_entrypoint()
def main(mode: str = "bench", num_frames: int = 120) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if mode == "bench3":
        f_jaw = benchmark_jaw_and_sensorcam.spawn()
        f_min = benchmark_ovrtx_minimal.spawn()
        res_jaw = f_jaw.get()
        res_min = f_min.get()
        combined = res_jaw["log"] + "\n\n=== OVRTX enable_minimal=True ===\n" + res_min["log"]
        (OUT_DIR / "bench3.log").write_text(combined)
        print(combined)
        for res in (res_jaw, res_min):
            for fname, data in res["files"].items():
                out_path = OUT_DIR / fname
                out_path.write_bytes(data)
                print(f"Saved {out_path} ({len(data):,} bytes)")
        return
    if mode == "inspect":
        text = inspect_apis.remote()
        (OUT_DIR / "inspect_apis.log").write_text(text)
        print(text)
        return
    if mode == "probe":
        report = probe_environment_and_rj45.remote(num_frames=num_frames)
        for name, text in report["sections"].items():
            (OUT_DIR / f"{name}.log").write_text(text)
            print(text)
        return
    if mode == "bench2":
        result = benchmark_jaw_and_cameras.remote()
        (OUT_DIR / "bench2.log").write_text(result["log"])
        print(result["log"])
        for fname, data in result["files"].items():
            out_path = OUT_DIR / fname
            out_path.write_bytes(data)
            print(f"Saved {out_path} ({len(data):,} bytes)")
        return

    result = benchmark_rj45_and_rtx.remote()
    log_path = OUT_DIR / "bench.log"
    log_path.write_text(result["log"])
    print(result["log"])
    for fname, data in result["files"].items():
        out_path = OUT_DIR / fname
        out_path.write_bytes(data)
        print(f"Saved {out_path} ({len(data):,} bytes)")
