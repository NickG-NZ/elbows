# elbows_rt

Real-time robot runtime in Rust. Design: [`docs/middleware.md`](../docs/middleware.md).

| Crate | What |
|---|---|
| `rt-core` | Messages and topic declarations, monotonic time, `ClockTrigger`, RT thread setup, cycle stats |
| `rt-node` | `Node`: the API every process uses for topics and services, on the robot (`Link::Local`) or off it (`Link::Remote`) |
| `rt-ipc` | Backend: topics over iceoryx2 (zero-copy shared-memory pub/sub) |
| `rt-devices` | Setup files, discovery, calibration files, device traits, drivers: `feetech` (servo bus, read-only so far), `uvc` (webcams) |
| `robotd` | The robot process: supervisor, RT loop, device threads |
| `rt-net` | Backend: Zenoh services, node presence, topics that leave the host |
| `robotctl` | Operator CLI: `status`/`enable`/`hold`/`stop` over Zenoh; `devices list`/`port`/`cameras` |
| `robotview` | Viewer node: the robot model posed at the measured joints, joint plots and cameras, in [Rerun](https://rerun.io) |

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

**Hardware.** `[robotd] devices = [...]` in the setup names the device tables robotd runs. The
Feetech driver is read-only so far: it configures the servos (position mode, gains from the setup
table), turns torque off and reads calibrated joint angles, and robotd refuses `enable`. So move the
arm by hand and watch it:

```bash
./target/release/robotd --robot so101 --setup ../hardware/setups/so101 --rate-hz 100
uv tool install rerun-sdk==0.43.2     # once: the Rerun viewer, same version as the SDK
./target/release/robotview --robot so101 --urdf ../elbows_sim/src/elbows_sim/robots/so101/upstream/so101_new_calib.urdf
```

`robotview --save FILE.rrd` records instead of opening the viewer; `--remote ENDPOINT` runs it from
another machine (joints only: camera frames stay on the robot's host). Cameras (`driver = "uvc"`)
publish RGB frames on `camera/<device>`; on macOS the first run asks for camera permission for your
terminal. RT scheduling settings go in the `[robotd]` table of the setup file; see `robotd/src/config.rs`.
On macOS everything runs, without RT scheduling. iceoryx2's CLI (`cargo install iceoryx2-cli`, then
`iox2 service list`) shows live topics.
