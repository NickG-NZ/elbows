"""Collect paired demonstrations with the ordinary transfer as the actor's only plan."""

from pathlib import Path

import torch
from carry import PARAMETERS, CarryPolicy, transfer
from carry_actor import CarryInputs
from carry_crossing import CASES, Crossing, crossings, outcomes, paired_crossings, simulate_crossing
from carry_setdown import LAUNCH, set_down_plan
from carry_transfer import run, scenarios
from elbows_sim.core.sim import Sim
from torch import Tensor

TRAIN_SEED = 52203


def early_crossings(seed: int, count: int, event: str = "roll", *, demonstration: bool = False) -> Crossing:
    """Roll toward the pickup pad just after lift. Jitter onset, lane, and speed."""
    if event not in ("roll", "diagonal"):
        raise ValueError("The early lift curriculum uses rolling cylinders")
    rng = torch.Generator().manual_seed(seed)
    x = 0.216 + 0.024 * torch.rand(count, generator=rng)
    y = 0.274 + 0.008 * torch.rand(count, generator=rng)
    tick = torch.randint(143, 149, (count,), generator=rng)
    speed = 0.38 + 0.04 * torch.rand(count, generator=rng)
    if demonstration:
        # The script is tuned for this onset only. Never start a demonstration before motion.
        tick.fill_(LAUNCH)
        speed -= 0.02
    slow = 0.045 + 0.035 * torch.rand(count, generator=rng)
    return paired_crossings(event, x, y, tick, speed, slow)


def lift_crossings(seed: int, count: int) -> Crossing:
    """Probe the interval between the first few centimetres of lift and the high carry."""
    batch = early_crossings(seed, count)
    tick = torch.randint(150, 230, (count,), generator=torch.Generator().manual_seed(seed + 1))
    batch.trials.tick = tick.repeat(len(CASES))
    return batch


def demonstrations(batch: Crossing, *, interrupt: bool) -> tuple[dict[str, Tensor], Tensor]:
    n = len(batch.pass_goal)
    nominal = transfer()[:, None].repeat(1, n, 1)
    inputs = CarryInputs(nominal, size=batch.size, pass_goal=batch.pass_goal)
    targets = nominal.clone()
    if interrupt:
        if (batch.trials.tick != LAUNCH).any():
            raise ValueError("The set-down demonstration must start at launch")
        diversion = set_down_plan()[:, None]
        targets[:, : n // len(CASES)] = diversion
        if batch.brake_tick is not None:
            # The demonstration follows the same diversion until the roll stops.
            brake = batch.brake_tick
            diverting = (brake >= 0) & (torch.arange(len(targets))[:, None] < brake)
            targets = torch.where(diverting[..., None], diversion, targets)
    tracker = CarryPolicy(torch.zeros(n, PARAMETERS), nominal[0], torch.zeros(n))
    samples = []

    def act(tick: int, sim: Sim, support: Tensor) -> tuple[Tensor, Tensor]:
        obs = inputs.observe(tick, sim, support)
        command, pan = tracker(targets[tick], sim.joint_pos(), sim.body_state("post"), sim.body_state("block")[:, 2])
        action = sim.action_of(command)
        inputs.previous_action = action
        samples.append(torch.cat((obs, action), dim=1))
        return action, pan

    log = simulate_crossing(batch, nominal, act, record=False)
    return outcomes(batch, log), torch.stack(samples)


def collect(output: Path, name: str, count: int, seed: int = TRAIN_SEED) -> None:
    if name == "tip":
        metrics, samples = run(*scenarios(seed, count), None, collect=True)
        assert samples is not None
    else:
        batch = early_crossings(seed, count, demonstration=True) if name == "early" else crossings(name, seed, count)
        metrics, samples = demonstrations(batch, interrupt=name == "early")
    print(name, {k: v.view(-1, count).sum(1).tolist() for k, v in metrics.items() if v.dtype == torch.bool}, flush=True)
    torch.save({"seed": seed, "metrics": metrics, "samples": samples}, output / f"{name}.pt")
