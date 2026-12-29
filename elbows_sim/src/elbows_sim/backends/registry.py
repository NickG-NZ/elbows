"""Backends by name. Each is imported only when asked for, so a missing simulator never breaks the others."""

from __future__ import annotations

import importlib
import importlib.util
import sys

import torch

from ..core.sim import Sim
from ..core.spec import SceneSpec

BACKENDS: dict[str, str] = {
    "mujoco": "elbows_sim.backends.mujoco_cpu:MujocoSim",
    "isaac": "elbows_sim.backends.isaac:IsaacLabSim",
    "mjx": "elbows_sim.backends.mjx:MjxSim",  # MuJoCo in JAX; `uv sync --extra mjx`
    "mjwarp": "elbows_sim.backends.mjwarp:MjWarpSim",  # GPU MuJoCo, same interface
    "newton": "elbows_sim.backends.newton:NewtonSim",  # Newton (MJWarp + SDF/USD + SensorCamera/OVRTX)
}


def backend_class(name: str) -> type[Sim]:
    if name not in BACKENDS:
        raise KeyError(f"unknown backend {name!r}; choose from {sorted(BACKENDS)}")
    module, cls = BACKENDS[name].split(":")
    load_triton_before_mujoco()
    try:
        return getattr(importlib.import_module(module), cls)
    except ImportError as e:
        raise ImportError(f"backend {name!r} is not installed ({e}); try `uv sync --extra {name}`") from e


def load_triton_before_mujoco() -> None:
    """Import Triton, if installed, before MuJoCo is: the other way round segfaults the process (mujoco 4.0.1 and
    the Triton of torch 2.15's CUDA builds, on Linux), and Torch loads Triton lazily, e.g. when an optimizer is made."""
    if "mujoco" not in sys.modules and importlib.util.find_spec("triton") is not None:
        importlib.import_module("torch._dynamo")  # imports Triton


def available_backends() -> list[str]:
    out = []
    for name in BACKENDS:
        try:
            if backend_class(name).available():
                out.append(name)
        except ImportError:
            pass
    return out


def make_sim(name: str, scene: SceneSpec, num_envs: int, device: str | torch.device | None = None) -> Sim:
    return backend_class(name)(scene, num_envs=num_envs, device=device)
