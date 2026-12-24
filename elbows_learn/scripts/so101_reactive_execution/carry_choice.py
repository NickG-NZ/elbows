"""Outcome training for a binary motor choice with both returns measured in simulation."""

from dataclasses import replace
from pathlib import Path

import torch
import torch.nn.functional as F
from carry import Trials
from carry_actor import INPUT_DIM
from carry_crossing import CASES, EVENTS, Crossing, crossings, outcomes, run
from carry_mixed import MixedActor, context
from carry_mixed_data import early_crossings, lift_crossings
from carry_mixed_train import load_demos
from carry_setdown import LAUNCH
from torch import Tensor

CHOICE_SEED = 61203
CHOICE_EVENTS = ("early", "early_diagonal", "lift", *EVENTS)


def duplicate(batch: Crossing) -> Crossing:
    """Adjacent worlds start identically. Keep the case-major order required for scoring."""
    return replace(
        batch,
        trials=Trials(batch.trials.tick.repeat_interleave(2), batch.trials.speed.repeat_interleave(2)),
        initial=batch.initial.repeat_interleave(2, dim=0),
        delta=batch.delta.repeat_interleave(2, dim=0),
        pass_goal=batch.pass_goal.repeat_interleave(2),
        brake_tick=None if batch.brake_tick is None else batch.brake_tick.repeat_interleave(2),
    )


def reward(metrics: dict[str, Tensor]) -> Tensor:
    # Even a missed save with delivery beats any loss of support. No tracking or action labels.
    return torch.where(metrics["unsafe_release"], -2.0, metrics["delivery"].float() + metrics["success"].float())


def alternatives(actor: MixedActor, batch: Crossing) -> tuple[Tensor, Tensor]:
    """Intervene on the motor choice at launch for training only. The prefix is the learned carry."""
    paired = duplicate(batch)
    tick = paired.trials.tick
    index = torch.arange(len(tick))
    inputs = []

    def branch(obs: Tensor) -> Tensor:
        start = len(inputs)
        inputs.append(context(obs))
        option = (index % 2) * (start >= tick)
        return actor.motor(obs)[index, option]

    log = run(paired, branch)
    metrics = outcomes(paired, log)
    decision = torch.stack(inputs)[tick, index]
    torch.testing.assert_close(decision[::2], decision[1::2], atol=1e-5, rtol=0)
    values = reward(metrics).view(-1, 2)
    return decision[::2], values


def collect_choices(actor: MixedActor, output: Path, event: str, count: int, seed: int = CHOICE_SEED) -> None:
    if event in ("early", "early_diagonal"):
        batch = early_crossings(seed, count, "roll" if event == "early" else "diagonal")
    elif event == "lift":
        batch = lift_crossings(seed, count)
    else:
        batch = crossings(event, seed, count)
    obs, values = alternatives(actor, batch)
    print(event, "set down minus carry", (values[:, 1] - values[:, 0]).view(len(CASES), -1).tolist(), flush=True)
    torch.save({"obs": obs, "values": values, "seed": seed}, output / f"choices_{event}.pt")


def supervision(data: Path) -> tuple[Tensor, Tensor]:
    """Learn the initial decision from successful scripts and observed continue states."""
    negatives = []
    positive = None
    for name in (*EVENTS, "early"):
        demos, metrics = load_demos(data, name)
        if name == "early":
            save = metrics["success"] & metrics["set_down_and_regrasp"]
            positive = context(demos[LAUNCH, save, :INPUT_DIM])
            keep = torch.arange(demos.shape[1]) >= demos.shape[1] // len(CASES)
            # Include the identical fast pass at launch and all pre-launch frames as negatives.
            negatives.append(context(demos[LAUNCH, keep, :INPUT_DIM]).repeat(100, 1))
            negatives.append(context(demos[:LAUNCH, save, :INPUT_DIM].flatten(0, 1)))
            demos = demos[:, keep]
        # A 4-tick subsample of the whole transfer can miss an entire impact. Include the
        # hard negatives at full control frequency when the object is falling or bouncing.
        frames = context(demos[:, :, :INPUT_DIM].flatten(0, 1))
        negatives.append(frames.view(len(demos), demos.shape[1], -1)[::4].flatten(0, 1))
        negatives.append(frames[frames[:, 8].abs() > 0.1].repeat(4, 1))
    if positive is None or not len(positive):
        raise ValueError("Need a clean set-down demonstration for decision training")
    return positive, torch.cat(negatives)


def fading_weight(step: int, steps: int) -> float:
    """Remove the demonstration objective for the final third of the updates."""
    return max(0.0, 1 - 1.5 * step / (steps - 1))


def expected_return(logits: Tensor, values: Tensor) -> Tensor:
    """Exact expectation under the Bernoulli decision for these paired contexts."""
    return torch.lerp(values[:, 0], values[:, 1], logits.sigmoid()).mean()


def fit_choice(actor: MixedActor, data: Path, output: Path, steps: int = 600) -> None:
    if steps < 2:
        raise ValueError("Need at least two steps to fade supervision")
    torch.manual_seed(101)
    samples = [
        torch.load(output / f"choices_{event}.pt", map_location="cpu", weights_only=True) for event in CHOICE_EVENTS
    ]
    obs = torch.cat([s["obs"] for s in samples])
    values = torch.cat([s["values"] for s in samples])
    positive, negative = supervision(data)
    optimizer = torch.optim.Adam(actor.decision.parameters(), lr=0.007)
    for step in range(steps):
        score = expected_return(actor.decision(obs).flatten(), values)
        loss = -score
        weight = fading_weight(step, steps)
        if weight:
            draws = negative[torch.randint(len(negative), (512,))]
            clone = F.softplus(-actor.decision(positive)).mean() + F.softplus(actor.decision(draws)).mean()
            loss = loss + weight * clone
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step in (0, steps // 3, 2 * steps // 3, steps - 1):
            print("Choice update", step, "imitation", weight, "expected return", float(score.detach()), flush=True)
    if not torch.isfinite(loss):
        raise RuntimeError("Decision training diverged")
    torch.save(actor.state_dict(), output / "mixed.pt")
