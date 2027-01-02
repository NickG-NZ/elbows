"""Full-episode PPO for the privileged SO-101 carry actor, with optional fading demonstrations."""

import math

import torch
from arm_exploration import ArmRollout
from carry import SUBSTEPS, transfer
from carry_brake import brake_trials
from carry_choice import reward
from carry_crossing import CASES, crossings, outcomes, run
from carry_mixed_data import early_crossings, lift_crossings
from carry_transfer import CASES as TIP_CASES
from carry_transfer import run as tip_run
from carry_transfer import scenarios
from carry_unified import UnifiedActor
from elbows_learn.rl.ppo import ActorCritic, PPOConfig
from elbows_learn.rl.ppo_training import Rollout, advantages_and_returns
from torch import Tensor, nn

# Every cycle includes late placement after a rescue, matched controls, and tipping.
EVENTS = ("brake", "early_diagonal", "early", "lift", "tip", "roll", "brake", "early_diagonal", "early", "slide")


def worlds(event: str, count: int) -> int:
    return count * len(TIP_CASES if event == "tip" else CASES)


def configuration(lr: float, std: float, fade: int) -> PPOConfig:
    return PPOConfig(
        rollout_steps=len(transfer()),
        lr=lr,
        critic_lr=5e-4,
        critic_max_grad_norm=1.0,
        init_log_std=math.log(std),
        epochs=4,
        minibatches=4,
        gamma=1.0,
        gae_lambda=0.997,
        target_kl=0.015,
        imitation_coef=0.1 if fade else 0.0,
        imitation_fade_iterations=fade,
    )


def learner(
    actor: UnifiedActor, cfg: PPOConfig, *, rotation_lr: float | None = None
) -> tuple[ActorCritic, torch.optim.Optimizer]:
    model = ActorCritic(actor.input_dim, 6, hidden=cfg.hidden, init_log_std=cfg.init_log_std)
    # The clone expects raw observations. Keep the exploration scale fixed during this pilot.
    model.actor = actor
    model.norm = nn.Identity()
    model.log_std.requires_grad_(False)
    nn.init.zeros_(model.critic[-1].weight)
    shared = [p for name, p in actor.named_parameters() if not name.startswith("rotation.")]
    groups = [{"params": shared, "lr": cfg.lr}, {"params": model.critic.parameters(), "lr": cfg.critic_lr}]
    if actor.rotation is not None:
        groups.append({"params": actor.rotation.parameters(), "lr": cfg.lr if rotation_lr is None else rotation_lr})
    optimizer = torch.optim.Adam(groups)
    return model, optimizer


def finish(data: Rollout, metrics: dict[str, Tensor], *, upright: bool = False) -> None:
    """Pay once at the first unsafe action or at the end of the complete transfer."""
    step = metrics["first_unsafe_step"]
    if not torch.equal(step >= 0, metrics["unsafe_release"]):
        raise ValueError("Inconsistent support and termination")
    terminal = torch.where(step >= 0, step // SUBSTEPS, len(data.rewards) - 1)
    if upright:
        # A supported miss beats a drop. Full credit requires a stable, upright block.
        placement = 0.25 * metrics["delivery"].float() + 0.75 * metrics["upright_delivery"].float()
        payoff = torch.where(metrics["unsafe_release"], -2.0, placement + metrics["upright_success"].float())
    else:
        payoff = reward(metrics)
    data.rewards[terminal, torch.arange(len(step))] = payoff
    # The simulator finishes every world. Exclude all samples after the first failure.
    data.dones.copy_(torch.arange(len(data.dones))[:, None] >= terminal)


@torch.no_grad()
def collect(
    model: ActorCritic, event: str, seed: int, count: int, *, upright: bool = False
) -> tuple[Rollout, dict[str, Tensor]]:
    """Store pre-action inputs and the raw Gaussian samples. Only the simulator clips the command."""
    rotation = model.actor.rotation is not None
    data = Rollout.allocate(len(transfer()), worlds(event, count), model.actor.input_dim, 6, torch.device("cpu"))
    tick = 0

    def act(obs: Tensor) -> Tensor:
        nonlocal tick
        dist = model.dist(obs)
        action = dist.sample()
        data.observations[tick] = obs
        data.actions[tick] = action
        data.log_probs[tick] = dist.log_prob(action).sum(-1)
        data.values[tick] = model.value(obs)
        tick += 1
        return action

    if event == "tip":
        metrics, _ = tip_run(*scenarios(seed, count), act, rotation=rotation)
    else:
        if event == "brake":
            batch = brake_trials(seed, count)
        elif event == "lift":
            batch = lift_crossings(seed, count)
        elif event in ("early", "early_diagonal"):
            batch = early_crossings(seed, count, "roll" if event == "early" else "diagonal")
        else:
            batch = crossings(event, seed, count)
        metrics = outcomes(batch, run(batch, act, rotation=rotation))
    if tick != len(data.rewards):
        raise RuntimeError("Incomplete transfer")
    finish(data, metrics, upright=upright)
    return data, metrics


def targets(
    model: ActorCritic, data: Rollout, cfg: PPOConfig, *, starts: Tensor | None = None
) -> tuple[Tensor, Tensor, Tensor]:
    if len(data.rewards) != cfg.rollout_steps or not data.dones[-1].all() or (data.dones.diff(dim=0) < 0).any():
        raise ValueError("Expected one complete episode per world")
    adv, returns = advantages_and_returns(model, data, data.observations[-1], cfg)
    keep = torch.ones_like(data.dones, dtype=torch.bool)
    keep[1:] = ~data.dones[:-1].bool()
    if starts is not None:
        # GAE recurs backwards, so the prefix cannot affect any retained suffix target.
        keep &= torch.arange(len(keep), device=keep.device)[:, None] >= starts.to(keep.device)
    return keep, adv[keep], returns[keep]


def imitation(model: ActorCritic, groups: list[Tensor], rng: torch.Generator) -> Tensor:
    # These offline samples enter only the auxiliary Gaussian negative log likelihood.
    batch = torch.cat([g[torch.randint(len(g), (128,), generator=rng)] for g in groups])
    obs, target = batch.split([batch.size(1) - model.log_std.numel(), model.log_std.numel()], dim=1)
    error = model.actor(obs) - target
    return 0.5 * (error / model.log_std.exp()).square().sum(-1).mean()


def update(
    model: ActorCritic,
    optimizer: torch.optim.Optimizer,
    data: Rollout,
    cfg: PPOConfig,
    weight: float,
    groups: list[Tensor],
    demo_rng: torch.Generator,
    *,
    starts: Tensor | None = None,
) -> dict[str, float]:
    """Clipped PPO on live actions with a separate, balanced sample of expert states."""
    keep, adv, returns = targets(model, data, cfg, starts=starts)
    if not adv.numel():
        return {"samples": 0, "epochs": 0, "kl": 0.0, "demo_weight": 0.0}
    x, action, old = data.observations[keep], data.actions[keep], data.log_probs[keep]

    def independent(idx):
        return model.dist(x[idx]).log_prob(action[idx]).sum(-1)

    log_prob = data.likelihood(model, keep) if isinstance(data, ArmRollout) else independent
    adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)
    totals = torch.zeros(4, device=x.device)
    steps = 0
    for epoch in range(cfg.epochs):
        for idx in torch.randperm(len(x), device=x.device).chunk(cfg.minibatches):
            delta = log_prob(idx) - old[idx]
            ratio = delta.exp()
            clipped = ratio.clamp(1 - cfg.clip, 1 + cfg.clip)
            pg = -torch.minimum(adv[idx] * ratio, adv[idx] * clipped).mean()
            vf = (model.value(x[idx]) - returns[idx]).square().mean()
            bc = imitation(model, groups, demo_rng) if weight else pg.new_zeros(())
            loss = pg + cfg.vf_coef * vf + weight * bc
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite PPO loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.actor.parameters(), cfg.max_grad_norm, error_if_nonfinite=True)
            nn.utils.clip_grad_norm_(model.critic.parameters(), cfg.critic_max_grad_norm, error_if_nonfinite=True)
            optimizer.step()
            with torch.no_grad():
                totals += torch.stack((pg, vf, bc, ((ratio - 1).abs() > cfg.clip).float().mean()))
            steps += 1
        with torch.no_grad():
            delta = log_prob(slice(None)) - old
            kl = (delta.expm1() - delta).mean().item()
        if not math.isfinite(kl):
            raise RuntimeError("Non-finite PPO likelihood ratio")
        if cfg.target_kl is not None and kl > cfg.target_kl:
            break
    stats = dict(
        zip(("policy_loss", "value_loss", "demo_loss", "clip_fraction"), (totals / steps).tolist(), strict=True)
    )
    return dict(stats, kl=kl, epochs=epoch + 1, samples=len(x), demo_weight=weight)
