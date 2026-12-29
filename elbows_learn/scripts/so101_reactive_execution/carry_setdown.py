"""One scripted early-lift roll. A physical feasibility check with known timing, separate from policy evaluation."""

import argparse
from pathlib import Path

import torch
from carry import PARAMETERS, CarryPolicy, transfer
from carry_crossing import Crossing, outcomes, paired_crossings, simulate_crossing
from elbows_sim.core.sim import Sim
from torch import Tensor

LAUNCH = 146


def early_roll() -> Crossing:
    return paired_crossings(
        "roll",
        torch.tensor([0.224]),
        torch.tensor([0.282]),
        torch.tensor([LAUNCH]),
        torch.tensor([0.40]),
        torch.tensor([0.06]),
    )


def set_down_plan(*, regrasp_hold: int = 22) -> Tensor:
    """Lower to the pickup pad, open, block with the free jaw, regrasp and resume within the original deadline."""
    nominal = transfer()
    # Reuse the pickup and delivery waypoints of the original transfer.
    pick, closed, lift, middle, over, lower, withdraw = nominal[[80, 124, 194, 335, 512, 577, -1]]
    down = closed.clone()
    down[3] += 0.075
    opened = down.clone()
    opened[5] = 0.5
    intercept = opened.clone()
    intercept[0] -= 0.015
    release = lower.clone()
    release[5] = 0.5
    segments = [nominal[:LAUNCH]]
    for target, duration, hold in (
        (down, 10, 11),
        (opened, 6, 10),
        (intercept, 12, 33),
        (pick, 25, 25),
        (closed, 30, regrasp_hold),
        (lift, 65, 0),
        (middle, 71, 0),
        (over, 81, 0),
        (lower, 60, 12),
        (release, 30, 10),
        (withdraw, 42, 0),
    ):
        u = torch.arange(1, duration + 1)[:, None] / duration
        start = segments[-1][-1]
        segments.append(start + (target - start) * u.square() * (3 - 2 * u))
        if hold:
            segments.append(segments[-1][-1:].expand(hold, -1))
    motion = torch.cat(segments)
    return torch.cat((motion, motion[-1:].expand(len(nominal) - len(motion), -1)))


def scripted_roll(*, record: bool = False, regrasp_hold: int = 22) -> dict[str, Tensor]:
    batch = early_roll()
    n = len(batch.pass_goal)
    plan = transfer()[:, None].repeat(1, n, 1)
    plan[:, 0] = set_down_plan(regrasp_hold=regrasp_hold)
    actions = []
    # Use the existing servo tracker with both learned corrections disabled.
    tracker = CarryPolicy(torch.zeros(n, PARAMETERS), plan[0], torch.zeros(n))

    def act(tick: int, sim: Sim, support: Tensor) -> tuple[Tensor, Tensor]:
        command, pan = tracker(plan[tick], sim.joint_pos(), sim.body_state("post"), sim.body_state("block")[:, 2])
        action = sim.action_of(command)
        if record:
            actions.append(action)
        return action, pan

    log = simulate_crossing(batch, plan, act, record=record)
    if record:
        log["action"] = torch.stack(actions)
    return log


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    trace = scripted_roll(record=True)
    metrics = outcomes(early_roll(), trace)
    print({k: v.tolist() for k, v in metrics.items()})
    args.output.mkdir(exist_ok=True, parents=True)
    torch.save({"metrics": metrics, "trace": trace}, args.output / "scripted.pt")
