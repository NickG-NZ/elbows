# Hardware

Robot setup files (`setups/`), calibration, and calibration procedures for physical robots. Driver
and discovery code lives in Rust, in `elbows_rt/` (`rt-devices`, `robotctl`).

## Setups

Each robot setup (a physical rig) has its own directory, `hardware/setups/<setup>/`, whose
`setup.toml` lists its devices, each with a `driver` (what kind of device it is) and whatever that
driver needs. Setups are local, not committed, except the template in `setups/example/`; pass one
with `--setup` to point the same code at a different robot. Notes about one rig go in its setup
directory too.

Serial devices are found by USB serial number, which is the same on every OS, USB socket and replug
(the port path is not: `/dev/cu.usbmodem…` on macOS, `/dev/ttyACM0`/`ACM1` in plug order on Linux).

```bash
cargo install --path elbows_rt/crates/robotctl                 # once: puts robotctl on your PATH
cp -r hardware/setups/example hardware/setups/<setup>
robotctl devices list                                          # connected ports and USB serials
robotctl devices cameras                                       # connected cameras
robotctl devices port --setup hardware/setups/<setup> <device> # current port of a device
```

On Linux, add yourself to the `dialout` group to open serial ports without sudo
(`sudo usermod -aG dialout $USER`, then log in again).

## Calibration

Calibration for `robotd` and its drivers. Two kinds, stored by what they're tied to:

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

- Procedures are Python, in `src/hardware/` (`Calibration`, `Setup`). Procedures for one robot model
  live in `src/hardware/<robot>/`; their module docs say how to run them.
- Drivers read the same files with `rt-devices`' `calibration` module, and refuse a kind or layout
  version they don't understand. Both readers test against the example file above.

## LeRobot (optional)

LeRobot is an optional extra (Python ≥ 3.12) for robots it supports:

```bash
uv sync --extra lerobot          # a plain `uv sync` removes it again
uv run lerobot-info
```
