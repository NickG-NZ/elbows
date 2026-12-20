"""Compact PPO for any `VecEnv` (continuous actions, Gaussian policy, GAE, observation normalisation): its
config, the actor-critic and the deployable policy. The training loop is in `training.py`.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
from jaxtyping import Float, Int
from torch import Tensor, nn


@dataclass
class PPOConfig:
    total_steps: int = 1_000_000
    rollout_steps: int = 32  # per env, per iteration
    epochs: int = 5
    minibatches: int = 4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip: float = 0.2
    lr: float = 3e-4
    ent_coef: float = 0.0
    vf_coef: float = 0.5
    max_grad_norm: float = 1.0
    hidden: tuple[int, ...] = (128, 128)
    init_log_std: float = -0.5
    obs_key: str = "policy"
    # Symmetry augmentation: also train on each sample's left-right mirror image (the env's `mirror_observation`
    # and `mirror_action`), with the original's advantage, return and old log-probability, as in Mittal et al.,
    # "Symmetry Considerations for Learning Task Symmetric Robot Policies" (2024). Doubles each update's batch.
    mirror: bool = False
    # Stop an iteration's update epochs once the policy's approximate KL from the rollout policy exceeds this
    # (None: never). Keeps a single iteration from moving the policy too far.
    target_kl: float | None = 0.05
    # Adapt the learning rate after every minibatch to hold the approximate KL near this (None: keep `lr`): times 1.5
    # below half of it, divided by 1.5 above twice it, within [1e-5, 1e-2]. `lr` is the starting rate. The schedule
    # of Rudin et al., "Learning to Walk in Minutes Using Massively Parallel Deep RL" (2021), for large batches.
    desired_kl: float | None = None
    # Stop after this much wall-clock time (None: no limit), e.g. to compare settings on equal time.
    max_minutes: float | None = None
    # Iterations between evaluations (0: none). Each evaluation also checkpoints the latest and best policies.
    eval_every: int = 20
    # Stop after this many evaluations in a row without a better score (None: run to total_steps).
    patience: int | None = None
    # With a motion preview prefix, encode it separately from the following state history.
    motion_dim: int = 0
    # Optional supervised actor initialisation on one horizon of the env's "expert" commands.
    imitation_updates: int = 0
    # Preserve the observation units learned during imitation as the rollout distribution shifts.
    freeze_imitation_norm: bool = False
    # Weight on summed squared error to expert commands during PPO, in normalised action units.
    imitation_coef: float = 0.0
    # Linear fade over this many PPO updates. Zero keeps the weight constant.
    imitation_fade_iterations: int = 0
    # Optional separate critic rate for fine-tuning a pretrained actor.
    critic_lr: float | None = None
    # Clip critic gradients separately, keeping max_grad_norm for the actor and its log std.
    critic_max_grad_norm: float | None = None
    # Adapt just the actor within these bounds, leaving the separate critic rate fixed.
    actor_lr_bounds: tuple[float, float] | None = None

    def imitation_weight(self, iteration: int) -> float:
        """One-based PPO iteration. The first update after the fade uses no expert labels."""
        if self.imitation_fade_iterations == 0:
            return self.imitation_coef
        if self.imitation_fade_iterations < 0:
            raise ValueError("imitation_fade_iterations must be nonnegative")
        return self.imitation_coef * max(0.0, 1.0 - (iteration - 1) / self.imitation_fade_iterations)


class RunningNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-8):
        super().__init__()
        self.eps = eps
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("var", torch.ones(dim))
        self.register_buffer("count", torch.tensor(eps))

    @torch.no_grad()
    def update(self, x: Float[Tensor, "batch dim"]) -> None:
        b_mean, b_var, b_n = x.mean(0), x.var(0, unbiased=False), x.shape[0]
        delta, total = b_mean - self.mean, self.count + b_n
        self.mean += delta * b_n / total
        self.var = (self.var * self.count + b_var * b_n + delta**2 * self.count * b_n / total) / total
        self.count = total

    def forward(self, x: Float[Tensor, "batch dim"], features: slice = slice(None)) -> Float[Tensor, "batch dim"]:
        return ((x - self.mean[features]) / torch.sqrt(self.var[features] + self.eps)).clamp(-10, 10)


def mlp(
    i: int, hidden: tuple[int, ...], o: int, out_gain: float, activation: type[nn.Module] = nn.ELU
) -> nn.Sequential:
    layers, d = [], i
    for h in hidden:
        layers += [nn.Linear(d, h), activation()]
        d = h
    layers.append(nn.Linear(d, o))
    for layer in layers:
        if isinstance(layer, nn.Linear):
            nn.init.orthogonal_(layer.weight, gain=2**0.5)
            nn.init.zeros_(layer.bias)
    nn.init.orthogonal_(layers[-1].weight, gain=out_gain)
    return nn.Sequential(*layers)


class MotionActor(nn.Module):
    """Compress the plan and proprioception separately, then predict all absolute commands."""

    def __init__(self, obs_dim: int, motion_dim: int, hidden: tuple[int, ...], act_dim: int):
        super().__init__()
        if not 0 < motion_dim < obs_dim:
            raise ValueError("motion_dim must leave room for both motion and history")
        self.motion_dim = motion_dim
        self.motion = mlp(motion_dim, (256, 128), 64, 1.0, nn.SiLU)
        self.history = mlp(obs_dim - motion_dim, (128,), 64, 1.0, nn.SiLU)
        self.decoder = mlp(128, hidden, act_dim, 0.01, nn.SiLU)

    def forward(self, x: Tensor) -> Tensor:
        token = self.motion(x[:, : self.motion_dim])
        return self.decode(token, x[:, self.motion_dim :])

    def decode(self, token: Tensor, history: Tensor) -> Tensor:
        return self.decoder(torch.cat([token, self.history(history)], -1))


class ActorCritic(nn.Module):
    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        hidden: tuple[int, ...] = (128, 128),
        init_log_std: float = -0.5,
        motion_dim: int = 0,
    ):
        super().__init__()
        self.hidden, self.motion_dim = hidden, motion_dim
        self.norm = RunningNorm(obs_dim)
        self.actor = (
            MotionActor(obs_dim, motion_dim, hidden, act_dim)
            if motion_dim
            else mlp(obs_dim, hidden, act_dim, out_gain=0.01)
        )
        self.critic = mlp(obs_dim, hidden, 1, out_gain=1.0)
        self.log_std = nn.Parameter(torch.full((act_dim,), init_log_std))

    def dist(self, x: Float[Tensor, "batch obs_dim"]) -> torch.distributions.Normal:
        return torch.distributions.Normal(self.actor(x), self.log_std.exp().expand(x.shape[0], -1))

    def value(self, x: Float[Tensor, "batch obs_dim"]) -> Float[Tensor, " batch"]:
        return self.critic(x).squeeze(-1)


class MLPPolicy:
    """Deterministic inference wrapper implementing the `Policy` protocol."""

    def __init__(self, model: ActorCritic, obs_key: str = "policy"):
        self.model = model.eval()
        self.obs_key = obs_key

    @torch.no_grad()
    def act(self, obs: dict[str, Float[Tensor, "num_envs obs_dim"]]) -> Float[Tensor, "num_envs act_dim"]:
        return self.model.actor(self.model.norm(obs[self.obs_key])).clamp(-1, 1)

    @torch.no_grad()
    def encode_plan(self, plan: Tensor) -> Tensor:
        """Convert the raw motion preview to a continuous token independent of measured state."""
        actor = self.model.actor
        if not isinstance(actor, MotionActor):
            raise TypeError("This policy has no motion encoder")
        return actor.motion(self.model.norm(plan, slice(None, actor.motion_dim)))

    @torch.no_grad()
    def act_from_token(self, token: Tensor, history: Tensor) -> Tensor:
        """Decode a supplied plan token with the latest raw proprioception history."""
        actor = self.model.actor
        if not isinstance(actor, MotionActor):
            raise TypeError("This policy has no motion decoder")
        return actor.decode(token, self.model.norm(history, slice(actor.motion_dim, None))).clamp(-1, 1)

    def reset(self, env_ids: Int[Tensor, " num_ids"] | None = None) -> None:
        pass

    def to(self, device: torch.device | str) -> MLPPolicy:
        self.model.to(device)
        return self

    def save(self, path: str | Path, **meta) -> None:
        m = self.model
        torch.save(
            {
                "state_dict": m.state_dict(),
                "obs_key": self.obs_key,
                "obs_dim": m.norm.mean.shape[0],
                "act_dim": m.log_std.shape[0],
                "hidden": list(m.hidden),
                "motion_dim": m.motion_dim,
                **meta,
            },
            path,
        )

    @classmethod
    def load(cls, path: str | Path, device: str | torch.device = "cpu") -> tuple[MLPPolicy, dict]:
        ckpt = torch.load(path, map_location=device, weights_only=False)
        model = ActorCritic(
            ckpt["obs_dim"], ckpt["act_dim"], tuple(ckpt["hidden"]), motion_dim=ckpt.get("motion_dim", 0)
        )
        model.load_state_dict(ckpt["state_dict"])
        return cls(model.to(device), ckpt["obs_key"]), ckpt
