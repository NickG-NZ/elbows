# Modal L4 spike: Newton + standalone OVRTX for RJ45 insertion and jaw sliding

Evaluated **Newton 1.9.0** (`mujoco-warp 4.1.0`, `warp-lang 1.20.1`) paired with **standalone kit-less `ovrtx 0.7.0` + `ovstage 0.4.0`** (`usd-core 26.11`, `torch 2.16.0`) on a single Modal **NVIDIA L4** (driver `620.70.10`, Vulkan `1.4.357`, CUDA `13.5`, 23 GiB VRAM).

Reproducible runner: [`elbows_learn/scripts/newton_ovrtx_spike_modal.py`](../elbows_learn/scripts/newton_ovrtx_spike_modal.py). Local outputs (logs, PNGs, MP4s): `runs/newton_ovrtx_spike/`.

## Key verdicts

1. **Packaging & Modal L4 compatibility: works out of the box.**
   - `newton[examples]`, `ovrtx`, `ovstage`, and `torch` resolve and install together in one `uv pip install` on `debian_slim` (Python 3.12) with standard Vulkan/X11 apt packages (`libvulkan1`, `libgl1`, etc.; add `libopengl0` to silence a non-fatal `omni.usd_resolver` warning).
   - Modal L4 containers expose the proprietary NVIDIA Vulkan ICD (`/etc/vulkan/icd.d/nvidia_icd.json`, Vulkan 1.4.357) with zero extra setup.
2. **RJ45 CAD SDF physics & batched throughput: fast and stable.**
   - Newton ships a real RJ45 connector CAD asset (`rj45_plug.usd`: Socket `16.7 × 25.5 × 12.7 mm`, Plug `14.2 × 44.6 × 10.5 mm`, articulated revolute Latch `6.3 × 13.9 × 5.0 mm`, plus cable centerline).
   - Sparse SDF build (`max_resolution=64`) takes `< 0.05 s` per mesh once Warp kernels are cached.
   - `SolverVBD` (from `contacts_rj45_plug`, with `newton.Rod` cable) inserted `+21.9 mm` with `4.5°` latch deflection at `133.6 frames/s` (1 world).
   - **`SolverMuJoCo` (MJWarp 4.1.0)** runs the same SDF Socket + Plug + Latch + 4-link articulated cable (note: `SolverMuJoCo` does not support `ROD`/`DISTANCE` joints, so cables use articulated capsule chains) at:
     - **284,835 env ctrl-steps/s** at 512 worlds (`use_mujoco_contacts=True`, 4 × 2.5 ms substeps, `finite=True`).
     - **23,370 env ctrl-steps/s** at 512 worlds (`use_mujoco_contacts=False`, using Newton's `CollisionPipeline` SDF contacts, `finite=True`).
3. **Controlled parallel-jaw sliding & pivoting on the real RJ45 plug: validated.**
   - Pinching the free 6-DoF RJ45 plug + latch between two parallel pads (`mu=0.8`, `mu_torsional=0.01`) and pushing straight along `+Y` (zero wrist pitch) into a `30°` chamfered faceplate in `SolverMuJoCo` (`use_mujoco_contacts=False`):
     - `slip_med` (`kp=300`, `1.0 mm` squeeze): smooth monotonic **`+18.69°` in-hand pitch rotation** and **`−9.59 mm` axial slip** without dropping (`jaw_gap=13.83 mm` on the `14.18 mm` plug).
     - `slip_soft` (`kp=120`, `0.6 mm` squeeze): insufficient grip, plug tumbled out (`dropped=True`).
     - `tight` (`kp=2500`, `2.0 mm` squeeze): aggressive initial clamp impulse popped the plug out before contact (`dropped=True`), showing grip stiffness/normal-force control is a real physical regime to tune and randomize.
4. **Rendering: two complementary backends on the same Newton model.**

| Renderer (1× Modal L4) | Visual fidelity | 128×128 throughput | 256×256 throughput | Splat / lens support |
|---|---|---:|---:|---|
| **`SensorCamera(warp)`** (Newton built-in) | Basic diffuse ray-cast; no translucency, reflections, or cavity AO | **125,740–147,531 fps** (RGB+D, 64–1,024 worlds) | **30,689–38,238 fps** (RGB+D, 64–1,024 worlds) | Native `newton.Gaussian` (`.ply`/USD) + 8-param OpenCV distortion (`compute_camera_rays_pinhole_opencv`) |
| **Standalone `ovrtx 0.7` + `ovstage 0.4`** | Full Omniverse RTX ray/path tracing (translucent jack, reflections, contact shadows, cavity AO, full MDL library) | **142 fps** (1 cam) → **385 fps** (64 separate `RenderProduct`s, 4.0 GB VRAM) | **153 fps** (1 cam) → **204 fps** (16 separate `RenderProduct`s) | Zero-copy `Device.CUDA` DLPack → `torch.Tensor` (`uint8` RGBA); bundled `usdParticleField` (`ParticleField3DGaussianSplat`) USD plugin |

## Operational gotchas learned

- **Cache both Warp and OVRTX shaders on the Modal volume.** Cold Warp compile for VBD + SDF collision took ~260 s and cold `ovrtx` Vulkan shader compile took ~220 s; persisting `/tmp/warp-cache`, `/tmp/xdg-cache`, and `/root/.cache` cuts startup to ~15 s.
- **Process-wide `ovrtx` mode lock.** `RendererConfig.enable_minimal` cannot change after `ovrtx` initializes in a process; pick one config per worker process.
- **Per-`RenderProduct` overhead in `ovrtx`.** Stepping 64 separate `RenderProduct`s hit ~385 fps (~2.6 ms/product) regardless of `enable_minimal`. Before using `ovrtx` for online visual RL, test packing `N` cameras into a **single tiled `RenderProduct`** (if supported by `ovrtx 0.7`); otherwise use `ovrtx` for offline visual replay / DAgger rendering (SuperSONIC-style) and `SensorCamera(warp)` (or `newton[optix]`) for fast batched visual rollouts.
- **Newton 1.9 API specifics:**
  - `Control` uses `joint_target_q` / `joint_target_qd` (not `joint_target_pos`).
  - `SensorCamera.compute_camera_rays_pinhole(width, height, *, fov=...)` takes `(width, height)` positionally and `fov` as keyword; `sample_count > 1` requires `anti_aliasing=SSAA` or `MSAA`.
  - `SensorCamera(backend="optix")` requires installing `newton[optix]`.
  - `SolverMuJoCo` rejects zero-mass moving links and does not support `ROD` joints (use articulated capsule links for cables).

## Recommended architecture for `elbows`

Build a **`NewtonSim` backend** behind `elbows_sim`'s `Sim` contract (using `SolverMuJoCo` for batched RL with SDF + torsional friction, and optionally `SolverVBD` for deformable-rod validation), exposing two camera renderers over the same model/USD poses:
1. **`SensorCamera(warp)`** (or `optix`) for high-throughput visual RL iteration (30k–147k fps on 1× L4).
2. **`ovrtx` + `ovstage`** (CUDA DLPack → Torch) for photorealistic wrist-camera visual replay, DAgger distillation, and close-up sim-to-real evaluation (with optional `usdParticleField` workspace splats).
