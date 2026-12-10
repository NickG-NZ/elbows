"""Tasks: reward, observation and reset logic written once against the `Sim` interface."""

from __future__ import annotations

from abc import ABC, abstractmethod

import torch
from jaxtyping import Bool, Float, Int
from torch import Tensor

from .sim import Sim
from .spec import SceneSpec, TensorSpec


class Task(ABC):
    scene: SceneSpec
    max_episode_steps: int = 200
    instruction: str = ""

    def bind(self, num_envs: int, device: torch.device) -> None:
        """Allocate per-env task buffers (targets, goals, ...). Called once by TaskEnv."""
        self.num_envs = num_envs
        self.device = device

    @abstractmethod
    def observation_spec(self) -> dict[str, TensorSpec]:
        """By convention "policy" is the actor's input; add "critic" for privileged values, images, etc."""

    @abstractmethod
    def reset(self, sim: Sim, env_ids: Int[Tensor, " num_ids"], rng: torch.Generator) -> None:
        """Sample initial states and task parameters for `env_ids` and write them into the sim.

        Sample with `rng` (a CPU generator) and move to `sim.device`, so episodes are reproducible
        across backends and devices.
        """

    def advance(self, sim: Sim) -> None:
        """Called once per control step, right after `sim.step()`. Update time-varying task state here
        (clocks, moving references) so `reward` and `observe` see the current step."""

    @abstractmethod
    def observe(self, sim: Sim) -> dict[str, Float[Tensor, "num_envs ..."]]: ...

    @abstractmethod
    def reward(self, sim: Sim, action: Float[Tensor, "num_envs num_joints"]) -> Float[Tensor, " num_envs"]: ...

    def terminated(self, sim: Sim) -> Bool[Tensor, " num_envs"]:
        return torch.zeros(sim.num_envs, dtype=torch.bool, device=sim.device)

    def metrics(self, sim: Sim) -> dict[str, Float[Tensor, " num_envs"]]:
        """Per-env scalars reported at the end of each episode (e.g. success)."""
        return {}
