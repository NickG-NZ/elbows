"""On-policy training and deterministic rollouts for the composition benchmark."""

from collections import defaultdict
from collections.abc import Callable

import torch
from arm_exploration import ArmNoise, ArmRollout
from carry import SUBSTEPS, Trials
from carry_crossing import CASES, Crossing
from composition import FIXTURES, TIP_CASES, Pair, matrix, measure, scenarios, simulate
from composition_policy import STATE_DIM, CompositionActor, Inputs
from elbows_learn.rl.ppo import ActorCritic, PPOConfig
from elbows_learn.rl.ppo_training import Rollout
from elbows_sim.core.sim import Sim
from torch import Tensor, nn


def schedule(fold: int, cycles: int) -> list[Pair]:
    """One batch per training cell per cycle. Rotate subvariants without oversampling interception."""
    groups = defaultdict(list)
    for pair in matrix(fold, "train"):
        groups[pair.task, pair.objective].append(pair)
    return [variants[i % len(variants)] for i in range(cycles) for variants in groups.values()]


def learner(
    actor: CompositionActor, cfg: PPOConfig, *, obs_dim: int = STATE_DIM
) -> tuple[ActorCritic, torch.optim.Optimizer]:
    model = ActorCritic(obs_dim, 6, hidden=cfg.hidden, init_log_std=cfg.init_log_std)
    model.actor = actor
    model.norm = nn.Identity()  # The actor already contains the original tracker's fixed normalisation.
    model.log_std.requires_grad_(False)
    nn.init.zeros_(model.critic[-1].weight)
    model.to(next(actor.parameters()).device)
    optimizer = torch.optim.Adam(
        [
            {"params": actor.feedback.parameters(), "lr": cfg.lr},
            {"params": model.critic.parameters(), "lr": cfg.critic_lr},
        ]
    )
    return model, optimizer


def finish(data: Rollout, metrics: dict[str, Tensor], *, gate_nominal: bool = False) -> None:
    """Full credit needs both jobs. Stop all credit at the first unsupported release."""
    nominal_credit = metrics["joint"] if gate_nominal else metrics["nominal"]
    payoff = 0.5 * nominal_credit.float() + 0.5 * metrics["goal"].float() + metrics["joint"].float()
    terminal = torch.full_like(payoff, len(data.rewards) - 1, dtype=torch.long)
    if "unsafe_release" in metrics:
        unsafe = metrics["unsafe_release"]
        step = metrics["first_unsafe_step"]
        if not torch.equal(unsafe, step >= 0):
            raise ValueError("Inconsistent payload support trace")
        terminal = torch.where(unsafe, step // SUBSTEPS, terminal)
        payoff = torch.where(unsafe, -2.0, payoff)
    device = data.rewards.device
    terminal = terminal.to(device)
    data.rewards[terminal, torch.arange(len(payoff), device=device)] = payoff.to(device)
    data.dones.copy_(torch.arange(len(data.rewards), device=device)[:, None] >= terminal)


@torch.no_grad()
def collect(
    model: ActorCritic,
    pair: Pair,
    seed: int,
    count: int,
    *,
    fold: int,
    overhead: str | None = None,
    resistance: float = 1.0,
    reference: CompositionActor | None = None,
    handoff: int | None = None,
    simulate_fn: Callable = simulate,
    obs_dim: int = STATE_DIM,
    match_draws: bool = False,
    gate_nominal: bool = False,
    exploration: ArmNoise | None = None,
) -> tuple[Rollout, dict[str, Tensor]]:
    if pair not in matrix(fold, "train"):
        raise ValueError("Pair excluded from this training fold")
    batch = scenarios(pair, count, seed, overhead=overhead)
    steps, n, _ = batch[0].shape
    device = model.log_std.device
    if obs_dim < STATE_DIM:
        raise ValueError("The policy must retain the full composition observation")
    data = Rollout.allocate(steps, n, obs_dim, 6, device)
    if exploration is not None:
        if handoff is not None:
            raise ValueError("Arm exploration requires a rollout from reset")
        data = ArmRollout.from_reset(data, exploration)
    starts = torch.zeros_like(batch[1].tick)
    if handoff is not None:
        if reference is None:
            raise ValueError("A prefix requires the frozen initial actor")
        starts = (batch[1].tick + handoff).clamp_min(0)
        first, last = int(starts.min()), int(starts.max())
        if last >= steps:
            raise ValueError("Handoff must leave at least one action")
        starts_device = starts.to(device)

    def sample(tick: int, obs: Tensor) -> Tensor:
        if obs_dim > STATE_DIM:
            obs = nn.functional.pad(obs, (0, obs_dim - STATE_DIM))
        if handoff is not None and tick < first and not match_draws:
            return reference(obs)
        # In a paired run, also draw the masked prefix so suffix noise aligns with the control.
        distribution = model.dist(obs)
        if isinstance(data, ArmRollout):
            action, distribution = data.sample(tick, obs, distribution)
        else:
            action = distribution.sample()
        data.observations[tick] = obs
        data.actions[tick] = action
        data.log_probs[tick] = distribution.log_prob(action).sum(-1)
        data.values[tick] = model.value(obs)
        if handoff is not None and tick < last:
            return torch.where((tick >= starts_device)[:, None], action, reference(obs))
        return action

    metrics = run_policy(pair, batch, seed, sample, resistance=resistance, device=device, simulate_fn=simulate_fn)
    finish(data, metrics, gate_nominal=gate_nominal)
    # Check progress at launch only if that point was still in the frozen prefix.
    if handoff is not None and handoff >= 0 and "in_progress" in metrics:
        starts = torch.where(metrics["in_progress"], starts, steps)
    if "sim_failed" in metrics:
        # A corrupted velocity or sensor may be absent from the task telemetry.
        failed = ~torch.isfinite(data.observations).all(dim=(0, 2))
        failed |= ~torch.isfinite(data.actions).all(dim=(0, 2))
        failed |= ~torch.isfinite(data.log_probs).all(0) | ~torch.isfinite(data.values).all(0)
        metrics["sim_failed"] |= failed.cpu()
        starts = torch.where(metrics["sim_failed"], steps, starts)
    if handoff is not None or "sim_failed" in metrics:
        metrics["policy_start"] = starts
    return data, metrics


@torch.no_grad()
def run_policy(
    pair: Pair,
    batch: tuple[Tensor, Trials, Crossing | None],
    seed: int,
    policy: Callable[[int, Tensor], Tensor],
    *,
    perturb_carry: bool = False,
    resistance: float = 1.0,
    device: torch.device | str = "cpu",
    simulate_fn: Callable = simulate,
) -> dict[str, Tensor]:
    """Apply the same action limits, initial states and sensors in training and evaluation."""
    plan, trials, crossing = batch
    n = plan.size(1)
    count = n // len(cases(pair))
    perturbation = carry_noise(len(plan), count, n // count, seed) if perturb_carry and pair.payload else None
    if perturbation is not None:
        offset, noise = perturbation
        perturbation = offset.to(device), noise.to(device)
    fixture = pair.task in FIXTURES
    initial = None
    if fixture:
        rng = torch.Generator().manual_seed(1_000_000 + seed)
        joint_offset = 0.04 * torch.rand(count, 6, generator=rng) - 0.02
        initial = plan[0] + joint_offset.repeat(n // count, 1)
    device_plan = plan.to(device)
    inputs = Inputs(
        device_plan,
        size=crossing.size if crossing else (0.022, 0.15),
        pass_goal=crossing.pass_goal if crossing else None,
        upright=crossing is None,
        payload=pair.payload,
        handle=fixture,
    )

    def act(tick: int, sim: Sim, support: Tensor) -> tuple[Tensor, Tensor]:
        if tick == 0 and perturbation is not None:
            offset, _ = perturbation
            block = sim.body_state("block").clone()
            block[:, :2] += offset
            sim.set_body_state("block", torch.arange(n, device=device), block)
        obs = inputs.observe(tick, sim, support)
        command = policy(tick, obs).clamp(-1, 1)
        inputs.carry.previous_action = command
        if perturbation is not None:
            _, noise = perturbation
            command = sim.action_of(sim.target_of(command) + noise[tick]).clamp(-1, 1)
        return command, sim.target_of(command)[:, 0] - device_plan[tick, :, 0]

    log = simulate_fn(pair, plan, trials, crossing, act, initial_joints=initial, resistance=resistance)
    metrics = measure(pair, plan, trials, crossing, log)
    if "sim_failed" in log:
        metrics["sim_failed"] = log["sim_failed"]
    return metrics


def carry_noise(steps: int, count: int, repeats: int, seed: int) -> tuple[Tensor, Tensor]:
    """Match ±1 mm payload offsets and 1 mrad command noise across the intervention and controls."""
    rng = torch.Generator().manual_seed(2_000_000 + seed)
    offset = 0.001 * (2 * torch.rand(count, 2, generator=rng) - 1)
    noise = 0.001 * torch.randn(steps, count, 6, generator=rng)
    return offset.repeat(repeats, 1), noise.repeat(1, repeats, 1)


def cases(pair: Pair) -> tuple[str, ...]:
    return TIP_CASES if pair.event == "tip" else CASES


def quiet_replay(
    pair: Pair, seed: int, actions: Tensor, *, overhead: str | None = None, perturb_carry: bool = False
) -> Tensor:
    """Replay each still world's exact commands with the strong disturbance restored."""
    count = actions.size(1)

    def playback(tick: int, obs: Tensor) -> Tensor:
        return actions[tick].repeat(len(cases(pair)), 1)

    passive = run_policy(
        pair, scenarios(pair, count, seed, overhead=overhead), seed, playback, perturb_carry=perturb_carry
    )
    return passive["protected"][:count]


def counts(pair: Pair, metrics: dict[str, Tensor]) -> dict[str, dict[str, int]]:
    names = cases(pair)
    if "sim_failed" in metrics:
        failed = metrics["sim_failed"]
        metrics = {k: v & ~failed for k, v in metrics.items() if v.dtype == torch.bool}
        metrics["sim_failed"] = failed
    return {
        name: {k: int(v.view(len(names), -1)[i].sum()) for k, v in metrics.items() if v.dtype == torch.bool}
        for i, name in enumerate(names)
    }
