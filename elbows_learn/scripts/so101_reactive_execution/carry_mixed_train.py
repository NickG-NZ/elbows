"""Fit the mixed-scene carry motor and assess learned interventions with paired counterfactuals."""

from pathlib import Path

import torch
from carry_actor import INPUT_DIM, OBS_DIM
from carry_crossing import CHECKPOINT, EVENTS
from carry_mixed import MixedActor
from torch import Tensor, nn

FIT_SEED = 550


def load_demos(data: Path, name: str) -> tuple[Tensor, dict[str, Tensor]]:
    record = torch.load(data / f"{name}.pt", map_location="cpu", weights_only=True)
    return record["samples"], record["metrics"]


def warm_start(data: Path, output: Path, steps: int, source: Path = CHECKPOINT, fit_seed: int = FIT_SEED) -> MixedActor:
    torch.manual_seed(fit_seed)
    actor = MixedActor()
    actor.original.load_state_dict(torch.load(source, map_location="cpu", weights_only=True))
    nominal = []
    save = None
    shapes, tip = [], []
    for event in (*EVENTS, "tip", "early"):
        samples, metrics = load_demos(data, event)
        controlled = metrics["delivery"]
        shapes.append(samples[0, controlled, OBS_DIM - 7 : OBS_DIM - 5])
        tip.append(torch.full((int(controlled.sum()), 1), float(event == "tip")))
        if event == "tip":
            continue
        if event == "early":
            safe = controlled & metrics["success"] & metrics["set_down_and_regrasp"]
            save = samples[:, safe].flatten(0, 1)
            controlled = controlled & ~metrics["set_down_and_regrasp"]
        nominal.append(samples[:, controlled].flatten(0, 1))
    regular = torch.cat(nominal)
    if save is None or not len(save) or not len(regular):
        raise RuntimeError("Need safe examples of both motor responses")
    print("Motor samples", len(regular), len(save), flush=True)
    size, brace = torch.cat(shapes), torch.cat(tip)
    routing = torch.optim.Adam(actor.route.parameters(), lr=0.05)
    for _ in range(400):
        loss = nn.functional.binary_cross_entropy_with_logits(actor.route(size), brace)
        routing.zero_grad()
        loss.backward()
        routing.step()
    if not torch.equal((actor.route(size) > 0).float(), brace):
        raise RuntimeError("Could not separate brace geometry")
    # Stage one always continues the transfer. Starting a set-down is trained separately.
    with torch.no_grad():
        actor.decision[-1].weight.zero_()
        actor.decision[-1].bias.fill_(-1.0)
    optimizer = torch.optim.Adam(actor.motor.parameters(), lr=0.002)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=1e-5)
    index = torch.arange(512)
    option = (index >= 256).long()
    for step in range(1, steps + 1):
        batch = torch.cat([d[torch.randint(len(d), (256,))] for d in (regular, save)])
        obs = batch[:, :INPUT_DIM]
        target = batch[:, INPUT_DIM:]
        predicted = actor.motor(obs)[index, option]
        loss = (predicted - target).square().mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        schedule.step()
        if step % 2000 == 0 or step == steps:
            print(step, float(loss.detach().sqrt()), flush=True)
    if not torch.isfinite(loss):
        raise RuntimeError("Motor training diverged")
    torch.save(actor.state_dict(), output / "carry.pt")
    return actor
