"""An RL recipe says how to learn one task: which task (from elbows_sim), which algorithm, and its settings.

Tasks define *what* to do and know nothing about training; recipes hold everything task-specific
about *how* to learn it. One task can have many recipes (state vs. vision, quick smoke test vs. full run).
Recipe modules are named `<task>_<algorithm>.py`.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

from ..ppo import PPOConfig
from ..wrappers import build_task


@dataclass(frozen=True)
class Recipe:
    name: str
    task: str  # a key of elbows_sim.TASKS
    description: str
    ppo: PPOConfig  # the algorithm's settings; another algorithm (e.g. SAC) would get its own config here
    num_envs: int = 64
    backend: str = "mujoco"  # default only; any backend that implements the task works
    task_kwargs: dict = field(default_factory=dict)
    eval_episodes: int = 32
    # Explicit model/robot adapter, independent of the environment used to train it.
    deployment_adapter: str | None = None
    # A task wrapper (a key of rl.wrappers.WRAPPERS) that changes what the policy observes, and its kwargs.
    wrapper: str | None = None
    wrapper_kwargs: dict = field(default_factory=dict)

    def make_task(self):
        return build_task(self.task, self.task_kwargs, self.wrapper, self.wrapper_kwargs)

    def to_dict(self) -> dict:
        return asdict(self)

    def checkpoint_metadata(self) -> dict:
        metadata = {"recipe": self.to_dict()}
        if self.deployment_adapter is not None:
            metadata["deployment"] = {"adapter": self.deployment_adapter, "config": dict(self.task_kwargs)}
        return metadata
