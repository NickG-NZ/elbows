# elbows_rt

Real-time robot runtime in Rust. Design: [`docs/middleware.md`](../docs/middleware.md).

| Crate | What |
|---|---|
| `rt-core` | Messages and topic declarations, monotonic time, `ClockTrigger`, RT thread setup, cycle stats |
| `rt-node` | `Node`: the API every process uses for topics and services, on the robot (`Link::Local`) or off it (`Link::Remote`) |
| `rt-ipc` | Backend: topics over iceoryx2 (zero-copy shared-memory pub/sub) |
| `rt-devices` | Setup files, discovery, calibration files, device traits, drivers: `feetech` (serial servo bus), `uvc` (webcams), `ldrobot` (2D lidars) |
| `robotd` | The robot process: supervisor, RT loop, device threads |
| `rt-net` | Backend: Zenoh services, node presence, topics that leave the host |
| `robotctl` | Operator CLI: `status`/`enable`/`hold`/`stop` over Zenoh; `devices list`/`port`/`cameras`/`configure` |
| `robotview` | Viewer node: the robot model posed at the measured joints, joint plots, cameras and lidar scans, in [Rerun](https://rerun.io) |

```bash
cd elbows_rt
cargo test
cargo build --release
./target/release/robotd --robot so101 --setup ../hardware/setups/example  # terminal 1: starts disabled
./target/release/robotctl --robot so101 enable            # → hold
cargo run --release --example plan_demo -- --robot so101           # terminal 2: stand-in policy → running
cargo run --release --example plan_demo -- --robot so101 --remote  # or: a remote policy over Zenoh
./target/release/robotctl --robot so101 status            # mode, plans, timing, nodes
./target/release/robotctl --robot so101 stop              # → disabled
```

Nothing in the code is specific to a robot: its setup file describes it. `[robotd] joints = [...]`
names its joints (up to 64), and every message carries that many; the example setup is an SO-101.

Stop `plan_demo` (an example of `rt-node`, in `crates/rt-node/examples/`) and `robotd` holds the
last target. With no devices, `robotd` treats measured = commanded.

**Hardware.** `[robotd] devices = [...]` in the setup names the device tables robotd runs. Every key
a setup can hold is in `hardware/setups/example/setup.toml`. The `feetech` driver reads calibrated
joint angles and commands positions. Torque stays off until `enable`, so a disabled robot can be
moved by hand. A device that can't be commanded makes robotd observe only and refuse `enable`.

```bash
# Once per servo bus, with robotd stopped and the arm supported: write the settings the servos
# keep (gains, mode). robotd only checks them, and refuses to start if they differ. Power-cycle
# the servos after.
./target/release/robotctl devices configure --setup ../hardware/setups/so101 motor_bus

./target/release/robotd --robot so101 --setup ../hardware/setups/so101 --rate-hz 100
uv tool install rerun-sdk==0.43.2     # once: the Rerun viewer, same version as the SDK
./target/release/robotview --robot so101 --urdf ../elbows_sim/src/elbows_sim/robots/so101/upstream/so101_new_calib.urdf
./target/release/robotctl --robot so101 enable    # torque on, holding where the arm is
```

After `enable`, the joints must hold still for 0.4 s before plans are accepted. A joint that drifts
means a servo is chasing a stale target: robotd turns torque off and faults, and the servos need a
power cycle. While running, the commanded target moves at most `max_speed_rad_s`. A joint that lags
its target too long faults: robotd holds where the arm is, then turns torque off if it still lags.
Limits and checks are set in `[robotd.plan]` and `[robotd.safety]`. Keep the servos' power switch
within reach: if robotd dies, the servos hold their last goal with torque on.

**Lidar.** The `ldrobot` driver reads LDROBOT 2D lidars over a serial port (tested with the STL-19P, as in
the D500 kit). It publishes each turn on `scan/<device>`: angle, range and intensity per point, and the
rotation rate. `robotview` shows the scan coloured by intensity, with an arrow to the sensor's front. A rig
with only sensors sets `joints = []` and needs no URDF; robotd then refuses `enable`. To run a lidar alone,
from the repo root:

```bash
uv run robot-launch --setup hardware/setups/lidar
```

Policies in Python use the `elbows_rt` client (`elbows_rt/python/`). `uv run elbows-learn deploy RUN
--target …` runs a trained `elbows_learn` policy on the robot, sending plans.

`robotview --save FILE.rrd` records instead of opening the viewer; `--remote ENDPOINT` runs it from
another machine (joints only: camera frames and lidar scans stay on the robot's host). Cameras (`driver = "uvc"`)
publish RGB frames on `camera/<device>`; on macOS the first run asks for camera permission for your
terminal. RT scheduling settings go in the `[robotd]` table of the setup file; see `robotd/src/config.rs`.
On macOS everything runs, without RT scheduling. iceoryx2's CLI (`cargo install iceoryx2-cli`, then
`iox2 service list`) shows live topics.
