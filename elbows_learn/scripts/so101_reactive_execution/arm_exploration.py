"""Short bursts of autoregressive Gaussian exploration for the SO-101 carry policy."""

import math
from collections.abc import Callable
from dataclasses import dataclass

import torch
from carry import HZ
from carry_actor import TRACK_DIM
from elbows_learn.rl.ppo import ActorCritic
from elbows_learn.rl.ppo_training import Rollout
from torch import Tensor
from torch.distributions import Normal


@dataclass(frozen=True)
class ArmNoise:
    """Marginal std in normalized command units, exponential correlation time in ms."""

    std: float
    tau_ms: float
    ticks: int = 40
    speed_mps: float = 0.03

    def __post_init__(self):
        if not all(map(math.isfinite, (self.std, self.tau_ms, self.speed_mps))):
            raise ValueError("Nonfinite exploration parameters")
        if self.std <= 0 or self.tau_ms < 0 or self.ticks < 1 or self.speed_mps <= 0:
            raise ValueError("Invalid exploration parameters")

    @property
    def rho(self) -> float:
        return math.exp(-1000 / (HZ * self.tau_ms)) if self.tau_ms else 0.0

    def conditional(self, base: Normal, age: Tensor, residual: Tensor) -> Normal:
        """At onset draw from the stationary marginal. Outside the window return to independent noise."""
        active = ((age >= 0) & (age < self.ticks))[:, None]
        continuing = active & (age[:, None] > 0)
        mean = base.loc.clone()
        mean[:, :3] += torch.where(continuing, self.rho * residual, 0.0)
        scale = base.scale.clone()
        innovation = self.std * math.sqrt(1 - self.rho**2)
        scale[:, :3] = torch.where(continuing, innovation, torch.where(active, self.std, base.scale[:, :3]))
        return Normal(mean, scale)


@dataclass(kw_only=True)
class ArmRollout(Rollout):
    """One episode per world. Keep the raw actions, including those clipped by the simulator."""

    noise: ArmNoise
    onset: Tensor
    residual: Tensor

    @classmethod
    def from_reset(cls, data: Rollout, noise: ArmNoise) -> "ArmRollout":
        steps, worlds, _ = data.actions.shape
        onset = data.actions.new_full((worlds,), steps, dtype=torch.long)
        return cls(**vars(data), noise=noise, onset=onset, residual=data.actions.new_zeros(worlds, 3))

    @torch.no_grad()
    def sample(self, tick: int, obs: Tensor, base: Normal) -> tuple[Tensor, Normal]:
        # CarryInputs places object velocity after the two xyz positions. No launch clock or goal bit.
        speed = obs[:, TRACK_DIM + 6 : TRACK_DIM + 8].norm(dim=-1)
        self.onset.masked_fill_((self.onset > tick) & (speed > self.noise.speed_mps), tick)
        dist = self.noise.conditional(base, tick - self.onset, self.residual)
        action = dist.sample()
        self.residual = action[:, :3] - base.loc[:, :3]
        return action, dist

    def likelihood(self, model: ActorCritic, keep: Tensor) -> Callable[[Tensor | slice], Tensor]:
        """Index predecessors in the original rollout before masking or shuffling PPO samples."""
        ticks, worlds = keep.nonzero(as_tuple=True)
        age = ticks - self.onset[worlds]

        def log_prob(idx: Tensor | slice) -> Tensor:
            t, w, elapsed = ticks[idx], worlds[idx], age[idx]
            base = model.dist(self.observations[t, w])
            residual = base.loc.new_zeros(len(t), 3)
            if self.noise.tau_ms:
                positions = ((elapsed > 0) & (elapsed < self.noise.ticks)).nonzero().flatten()
                if positions.numel():
                    prev, env = t[positions] - 1, w[positions]
                    # Both means depend on the current weights, including in the gradient.
                    previous_mean = model.actor(self.observations[prev, env])
                    residual[positions] = self.actions[prev, env, :3] - previous_mean[:, :3]
            dist = self.noise.conditional(base, elapsed, residual)
            return dist.log_prob(self.actions[t, w]).sum(-1)

        return log_prob
