<h1 align="center">elbows</h1>

<p align="center">
  <strong>Closing the sim to real gap for dextrous manipulation and whole body control.</strong>
</p>

<p align="center">
  <a href="LICENSE"><img alt="License: MITNC-1.0" src="https://img.shields.io/badge/license-MITNC--1.0-red.svg"></a>
  <img alt="Python 3.11+" src="https://img.shields.io/badge/python-3.11%2B-3776AB.svg?logo=python&logoColor=white">
  <img alt="Rust 1.89+" src="https://img.shields.io/badge/rust-1.89%2B-CE422B.svg?logo=rust&logoColor=white">
  <img alt="PyTorch 2.4+" src="https://img.shields.io/badge/PyTorch-2.4%2B-EE4C2C.svg?logo=pytorch&logoColor=white">
  <img alt="MuJoCo 3.3+" src="https://img.shields.io/badge/MuJoCo-3.3%2B-0B5FFF.svg">
  <img alt="Platform: macOS | Linux" src="https://img.shields.io/badge/platform-macOS%20%7C%20Linux-lightgrey.svg">
  <br>
  <a href="https://docs.astral.sh/uv/"><img alt="uv" src="https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json"></a>
  <a href="https://docs.astral.sh/ruff/"><img alt="Ruff" src="https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json"></a>
  <img alt="Status: early development" src="https://img.shields.io/badge/status-early%20development-orange.svg">
</p>

<img width="1774" height="887" alt="Robots Exploring a Misty Mountain Wilderness" src="https://github.com/user-attachments/assets/4973c0fd-37ca-400a-bc00-12c338aa83b2" />

## Overview

Robot policies trained in simulation often fail on real hardware. The simulator's model of the
robot and its world differs from reality: actuator dynamics, friction, contact, latency, sensing.
It is rarely clear which of those differences impact a given task most.  
**elbows** tackles this problem from three directions:

- **Model the gap.** Tools to measure where and why simulation and reality diverge, and which
  discrepancies change policy behaviour.
- **Overcome it with learning.** Architecting and training models that close the gap in both the simulation and policy. These include learned physics, neural online system identification and RL policies.
- **Deployment.** A clean runtime built on Rust for hard real-time deployment with ultra low latency on-device IPC and cross device message passing. Building the runtime software alongside the simulation and policy training accelerates iteration loops for closing the sim to real gap.

To move quickly, much of the experimentation is run by autonomous research agents. They work in
parallel against frozen evaluations, including held-out physics randomisation that acts as a proxy
for the real world.

## Repository layout

| Package | Purpose |
|---|---|
| [`elbows_sim/`](elbows_sim/README.md) | Simulator-agnostic environments, tasks and evaluation, on MuJoCo and MJX. |
| [`elbows_learn/`](elbows_learn/README.md) | Training methods and per-task recipes on top of `elbows_sim`. |
| [`elbows_rt/`](elbows_rt/README.md) | Rust real-time runtime: `robotd` (supervisor + control loop), zero-copy topics over iceoryx2, device drivers and discovery, `robotctl`. |
| [`autoresearch/`](autoresearch/README.md) | Parallel autonomous research loops, after [karpathy/autoresearch](https://github.com/karpathy/autoresearch). |
| [`hardware/`](hardware/README.md) | Robot setup files, calibration and calibration procedures. |

## Getting started

**Prerequisites:** Python 3.11+, [uv](https://docs.astral.sh/uv/), macOS or Linux. Everything
below runs on a laptop CPU. GPU workloads run on [Modal](https://modal.com).

```bash
git clone git@github.com:NickG-NZ/elbows.git
cd elbows
uv sync
```

---

### 🏋️ Train and evaluate a policy

PPO on a 2-link reaching arm, about a minute on a laptop CPU:

```bash
uv run elbows-learn list                                   # available recipes
uv run elbows-learn train reach_ppo                        # writes runs/reach_ppo-mujoco-s0/
uv run elbows-learn eval runs/reach_ppo-mujoco-s0/policy.pt --video runs/reach.mp4
```

---

### 🔬 Run an autonomous research experiment

Train, evaluate against a frozen eval, and record the
result in the shared ledger:

```bash
uv run ar tasks
uv run ar run cartpole-swingup -m "baseline"
uv run ar ledger cartpole-swingup
```

To run many research agents in parallel in the cloud, with experiments on Modal GPUs, see
[`autoresearch/README.md`](autoresearch/README.md) and [`docs/agent-infra.md`](docs/agent-infra.md).
Modal's credentials are kept in [Doppler](https://www.doppler.com): run commands that need them as
`doppler run -- <cmd>`, and never commit `.env` files.

---

### 🤖 Run the real-time runtime with a robot and camera

With Rust 1.89+ installed, install the
runtime's programs (on your `PATH`, in `~/.cargo/bin`) and discover the connected devices:

```bash
for c in robotd robotctl robotview; do cargo install --path elbows_rt/crates/$c; done
uv tool install rerun-sdk==0.43.2      # the Rerun viewer robotview opens
robotctl devices list                  # serial ports and their USB serials
robotctl devices cameras               # cameras and their names and unique IDs
```

Describe the robot in a setup file, e.g. `hardware/setups/so101/setup.toml` for an SO-101, using
the USB serial and camera reported above:

```toml
[robotd]
joints = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
devices = ["motor_bus", "wrist_camera"]

[devices.motor_bus]
driver = "feetech"
usb_serial = "YOUR_USB_SERIAL"

[devices.wrist_camera]
driver = "uvc"
name = "YOUR_CAMERA_NAME"
width = 640
height = 480
fps = 30
```

The motor bus needs a calibration file in the setup directory; see
[calibration](hardware/README.md#calibration). Then, from the repository root:

```bash
# Terminal 1: the robot process; runs the motor bus and the camera
robotd --robot so101 --setup hardware/setups/so101 --rate-hz 100

# Terminal 2: the robot model, joint plots and camera feed
robotview --robot so101 --urdf elbows_sim/src/elbows_sim/robots/so101/upstream/so101_new_calib.urdf

# Terminal 3: mode, timing and connected nodes
robotctl --robot so101 status
```

To move the arm, first write the servos' settings, once, with robotd stopped and the arm
supported, then power-cycle the servos. After that, enable it (torque on, holding where it is) and
run a trained policy, which sends plans to robotd:

```bash
robotctl devices configure --setup hardware/setups/so101 motor_bus
robotctl --robot so101 enable
uv run elbows-learn train so101_pose_ppo                        # ~7 min on a laptop CPU
uv run elbows-learn deploy runs/so101_pose_ppo-mujoco-s0 --target 0 -30 30 60 0 10 --duration 10
robotctl --robot so101 stop                                     # torque off: support the arm
```

See [`elbows_rt/README.md`](elbows_rt/README.md) for more.

---

## Development

```bash
uv run --group dev pytest -q                                          # tests
uv run --group dev ruff check . && uv run --group dev ruff format .   # lint and format
```

Conventions for humans and coding agents are in [`AGENTS.md`](AGENTS.md).

## License

Released under the [MIT + NO CLAUDE License (MITNC-1.0)](LICENSE), a source-available license. Bundled third-party
assets keep their own licenses.
