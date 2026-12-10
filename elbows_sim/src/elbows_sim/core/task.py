"""Tasks: reward, observation and reset logic written once against the `Sim` interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable

import torch
from jaxtyping import Bool, Float, Int
from torch import Tensor

from .sim import Sim
from .spec import SceneSpec, TensorSpec


class Task(ABC):
    scene: SceneSpec
    max_episode_steps: int = 200
    instruction: str = ""
    # For tasks that are left-right symmetric: +1 or -1 per actuated joint, the sign its position takes in the
    # mirror image (e.g. -1 for a base yaw joint). Set it and implement `mirror_observation` to support mirroring.
    mirror_joint_signs: tuple[float, ...] | None = None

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

    def mirror_observation(
        self,
        observation: dict[str, Float[Tensor, "batch ..."]],
        mirror_action: Callable[[Float[Tensor, "batch num_joints"]], Float[Tensor, "batch num_joints"]],
    ) -> dict[str, Float[Tensor, "batch ..."]]:
        """The observation of the left-right mirror image of the state that gave `observation` (reflected through
        the robot's x-z plane). `mirror_action` mirrors actions, for observations that contain them."""
        raise NotImplementedError(f"{type(self).__name__} doesn't support mirroring")

    def metrics(self, sim: Sim) -> dict[str, Float[Tensor, " num_envs"]]:
        """Per-env scalars reported at the end of each episode (e.g. success)."""
        return {}
