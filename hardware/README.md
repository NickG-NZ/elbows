# Hardware

Setup notes, robot setup files (`setups/`) and diagnostics for physical robot experiments, starting
with the SO101 arm. Driver and discovery code lives in Rust, in `elbows_rt/` (`rt-devices`, `robotctl`).

## LeRobot (optional)

LeRobot handles SO101 motor setup, calibration, teleoperation and recording, so we can use the arm
before writing our own drivers. It is an optional extra (Python ≥ 3.12):

```bash
uv sync --extra lerobot          # a plain `uv sync` removes it again
uv run lerobot-info
```

SO101 bring-up, following the [LeRobot SO-101 guide](https://huggingface.co/docs/lerobot/so101).
We have a follower arm only (no leader, so no teleoperation).

```bash
PORT=$(robotctl devices port --setup hardware/setups/so101 motor_bus)           # see Serial ports
uv run lerobot-setup-motors --robot.type=so101_follower --robot.port=$PORT   # once, assigns motor IDs
uv run lerobot-calibrate --robot.type=so101_follower --robot.port=$PORT --robot.id=follower
```

### Serial ports

Each robot setup (a physical rig) has its own directory, `hardware/setups/<setup>/`, whose
`setup.toml` lists its devices, each with a `driver` (what kind of device it is) and whatever that
driver needs. Setups are local, not committed; pass one
with `--setup` to point the same code at a different robot. Serial devices are found by USB serial number, which is
the same on every OS, USB socket and replug (the port path is not: `/dev/cu.usbmodem…` on macOS,
`/dev/ttyACM0`/`ACM1` in plug order on Linux).

```bash
cargo install --path elbows_rt/crates/robotctl                    # once: puts robotctl on your PATH
cp -r hardware/setups/example hardware/setups/so101
robotctl devices list                                             # connected ports and USB serials
robotctl devices port --setup hardware/setups/so101 motor_bus           # current port of a device
```

On Linux, add yourself to the `dialout` group to open serial ports without sudo
(`sudo usermod -aG dialout $USER`, then log in again).

LeRobot saves its calibration under `~/.cache/huggingface/lerobot/calibration/`, keyed by `id`.
Reuse the same `id` every time. Not yet tested on our arm.

## Calibration

Our own calibration, for `robotd` and its drivers. Two kinds, stored by what they're tied to:

| | Characterization | In-situ |
|---|---|---|
| Describes | one physical unit | one rig, as assembled |
| Examples | camera intrinsics, IMU bias and noise, motor parameters | joint offsets and ranges, camera mounting pose |
| Valid until | the unit is changed or damaged | the rig is reassembled or bumped |
| Stored in | `hardware/devices/<serial>_calib.toml` | `hardware/setups/<setup>/calibration/<device>_calib.toml` |

Calibration data is local, never committed. Each file is a `[calibration]` header (kind, `[data]`
layout version, device, optional serial, time, method, optional quality numbers) plus a `[data]` table
whose layout the kind defines. [`tests/fixtures/example_calibration.toml`](tests/fixtures/example_calibration.toml)
shows the format.

- Procedures are Python, in `src/hardware/` (`Calibration`, `Setup`). Procedures that need the live
  arm will drive it through `robotd` once it has a Feetech driver.
- Drivers read the same files with `rt-devices`' `calibration` module, and refuse a kind or layout
  version they don't understand. Both readers test against the example file above.

### SO-101: joint centring, ranges and sim alignment (`so101-calibrate`)

Specific to the SO-101 and its Feetech STS3215 servos (`src/hardware/so101/`): motor IDs, joint directions
and the sim's end stops are this robot's. It writes a `joint_ranges` calibration, a format another robot's
procedure could also produce.

Talks to the servos directly over serial (`feetech.py`), so stop anything else using the port. Torque
goes off: support the arm.

```bash
uv run so101-calibrate --setup hardware/setups/so101 --write-servos
uv run so101-calibrate --setup hardware/setups/so101 --check    # live angles from the saved file
uv run so101-calibrate --setup hardware/setups/so101 --align    # recompute sim_center (no arm needed)
```

1. Move each joint slowly from end stop to end stop, firmly into both stops, then press Enter. Each
   joint's zero is the midpoint of its range.
2. Move each joint in turn about 20° in its positive direction (the URDF's), as prompted. The calibration
   records whether each motor turns the same way as its joint (`direction`, +1 or -1).

Joint angles match the sim through `sim_center`, the tick reading at the URDF's zero. It assumes the
real range's midpoint is the CAD range's midpoint, using the CAD end stops in
`elbows_sim/.../so101/hard_stops.toml` (from `elbows_sim/scripts/hard_stop_sweep.py`). Joints without
CAD stops use the range midpoint. `--align` prints each real range next to its CAD range: a large width
difference means that joint's real stop probably isn't the CAD contact, so its zero is less certain.

`--write-servos` centres the servos: it writes Homing_Offset to EEPROM so each range's midpoint reads
2048, then writes the measured range as the servo position limits. A range crossing 0/4095 would make
the servo turn the long way round, through its end stop. Without the flag, nothing is written to the
servos, and the file alone records the centre and range (unwrapped across 0/4095). Motor IDs default to
the stock SO-101 (1–6); a different arm sets `motors = { shoulder_pan = 1, … }` in its `setup.toml`
device table. The data layout is documented in `src/hardware/so101/calibrate.py`.

### SO-101: pre-programmed motions (`so101-move`)

Runs a joint-waypoint motion (`src/hardware/so101/motions/*.toml`, sim degrees) in the sim first, then on
the arm, over the same trajectory: a slow approach from the arm's current pose, the waypoints, and back.

```bash
uv run so101-move --setup hardware/setups/so101 --preview   # sim video in hardware/outputs/, from the arm's pose
uv run so101-move --setup hardware/setups/so101             # on the arm (asks first)
```

Before moving, a hold check streams each servo's own position to it for 0.4 s. A servo that drifts is
chasing a stale internal target and ignoring new goals, which happened right after calibrating with
`--write-servos` (the first run swung shoulder_pan and wrist_flex about 60 deg). Power-cycling the servos
(unplug their 12 V supply) clears it, so `so101-calibrate --write-servos` ends by asking for one.

Each joint is kept under `--max-speed` (30 deg/s), and targets 5 deg or more inside the calibrated
ranges. On the arm, the servos' torque (60 %) and speed are capped. A joint more than 15 deg behind its
target for 0.3 s (a collision, or not enough torque) stops the run and holds, as does Ctrl-C. At the end
it holds until you press Enter to release torque, so support the arm then.

## Camera discovery

From the repository root, run LeRobot's OpenCV discovery and capture tool:

```bash
uv tool run --from lerobot==0.7.0 lerobot-find-cameras opencv \
  --output-dir hardware/outputs/captured_images --record-time-s 2
```

This installs the tool in an isolated uv environment, discovers available cameras, and saves
test frames as `opencv_<index>.png`. It captures from all detected cameras. Outputs stay local
and are ignored by Git. See the [LeRobot camera documentation](https://huggingface.co/docs/lerobot/cameras).

On macOS, allow camera access when prompted. If the tool reports `not authorized to capture video`,
check System Settings → Privacy & Security → Camera for the application running the command,
then rerun it. Discovery may print errors for unused indices; check the detected-camera summary
and saved frames to determine success.

## Logitech BRIO 301 smoke test

Tested on 2026-11-18, on an Apple Silicon Mac with LeRobot 0.7.0:

- macOS identified the USB webcam as **BRIO 301** (Logitech).
- OpenCV's AVFoundation device ordering (sorted by unique ID) mapped the BRIO to index **0**.
- `lerobot-find-cameras opencv` opened that camera and repeatedly saved frames successfully.
- Reported default profile: **1920 × 1080 at 5 FPS**, using **AVFOUNDATION**.
- The discovery test frame is at `outputs/captured_images/opencv_0.png` (local only).

An earlier version of these notes incorrectly identified index 1 as the BRIO by using unsorted
AVFoundation enumeration. Index 1 was the MacBook Air camera; its 15 FPS default and initial
30 FPS measurements were not BRIO results.

Retested the BRIO at index 0 with OpenCV 4.13.0, explicitly requesting 30 FPS:

| Requested resolution | Measured frame delivery | Frames | Failed reads | Longest frame interval |
|---|---:|---:|---:|---:|
| 1920 × 1080 | 29.99 FPS | 300 | 0 | 66.17 ms |
| 1280 × 720 | 30.00 FPS | 300 | 0 | 64.62 ms |

Each run discarded 30 warmup frames, then read continuously for 10 seconds. Successful reads
were timestamped with `time.monotonic()`; FPS is `(frames - 1) / (last_time - first_time)`.
Returned frame dimensions matched the requests. This measures delivery to Python, not exposure
timing, unique exposures, or end-to-end latency. No video was saved during the FPS tests.

The initial scan encountered a macOS camera permission request; a subsequent scan succeeded.
This verifies discovery and short capture runs, not long-running reliability or robot integration.
Camera indices can change after reconnecting devices or rebooting; rerun discovery before
configuring the SO101 camera. The robot arm has not yet been configured or tested.
