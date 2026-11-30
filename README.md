<h1 align="center">elbows</h1>

<p align="center">
  <strong>Closing the sim to real gap for dextrous manipulation and whole body control.</strong>
</p>

<p align="center">
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-blue.svg"></a>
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
It is rarely clear which of those differences actually matter for a given task. **elbows** has two
aims:

- **Understand the gap.** Measure where and why simulation and reality diverge, and which
  discrepancies change how a policy behaves.
- **Overcome it with learning.** Develop learning-based methods that close the gap on the simulation
  side, and remain robust on the policy side. These include neural system identification fitted online from
  limited data samples, world models and neural simulators as well as robust adaptive policies.

To move quickly, much of the experimentation is run by autonomous research agents. They work in
parallel against frozen evaluations, including held-out physics randomisation that acts as a proxy
for the real world.

## Repository layout

| Package | Purpose |
|---|---|
| [`elbows_sim/`](elbows_sim/README.md) | Simulator-agnostic environments, tasks and evaluation. MuJoCo and MJX today, Isaac Lab and MJWarp planned. |
| [`elbows_learn/`](elbows_learn/README.md) | Training methods and per-task recipes on top of `elbows_sim`. PPO today; VLAs, world models and neural simulators planned. |
| [`elbows_rt/`](elbows_rt/README.md) | Rust real-time runtime: `robotd` (supervisor + control loop), zero-copy topics over iceoryx2, device drivers and discovery, `robotctl`. |
| [`autoresearch/`](autoresearch/README.md) | Parallel autonomous research loops, after [karpathy/autoresearch](https://github.com/karpathy/autoresearch). |
| [`infra/`](infra/) | Cloud agent environment and secrets bootstrap. |
| [`hardware/`](hardware/README.md) | Physical robot setup notes, camera diagnostics, robot setup files and calibration for SO101 experiments. |
| [`docs/`](docs/) | [Agent infrastructure setup](docs/agent-infra.md), the [autoresearch landscape survey](docs/autoresearch-landscape.md), [real-time control design](docs/realtime-control.md) for running policies on hardware, and the [robot middleware design](docs/middleware.md). |

## Getting started

**Prerequisites:** Python 3.11+, [uv](https://docs.astral.sh/uv/), macOS or Linux. Everything
below runs on a laptop CPU. GPU workloads run on [Modal](https://modal.com).

```bash
git clone git@github.com:NickG-NZ/elbows.git
cd elbows
uv sync
```

**Train and evaluate a policy.** PPO on a 2-link reaching arm, about a minute on a laptop CPU:

```bash
uv run elbows-learn list                                   # available recipes
uv run elbows-learn train reach_ppo                        # writes runs/reach_ppo-mujoco-s0/
uv run elbows-learn eval runs/reach_ppo-mujoco-s0/policy.pt --video runs/reach.mp4
```

**Run an autonomous research experiment.** Train, evaluate against a frozen eval, and record the
result in the shared ledger:

```bash
uv run ar tasks
uv run ar run cartpole-swingup -m "baseline"
uv run ar ledger cartpole-swingup
```

To run many research agents in parallel in the cloud, see
[`autoresearch/README.md`](autoresearch/README.md) and [`docs/agent-infra.md`](docs/agent-infra.md).

**Secrets.** Credentials (e.g. for Modal) are managed in [Doppler](https://www.doppler.com). Run
commands that need them as `doppler run -- <cmd>`. Never commit `.env` files.

## Development

```bash
uv run --group dev pytest -q                                          # tests
uv run --group dev ruff check . && uv run --group dev ruff format .   # lint and format
```

Conventions for humans and coding agents are in [`AGENTS.md`](AGENTS.md).

## Status

elbows is in early development and its interfaces will change.

- **Working today:** MuJoCo and MJX backends, a reaching task, PPO training and video evaluation, and the
  parallel autoresearch harness with a CPU cart-pole task.
- **Next:** GPU simulation (Isaac Lab, MJWarp), system identification and actuator modelling,
  world models and neural simulators, and evaluation on real hardware.

## License

Released under the [MIT License](LICENSE).
