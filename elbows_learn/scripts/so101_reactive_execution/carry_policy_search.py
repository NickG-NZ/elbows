"""Outcome-only parameter search in a small subspace of the unified actor's last layer."""

from dataclasses import replace
from pathlib import Path

import torch
from carry import Trials
from carry_actor import INPUT_DIM
from carry_brake import brake_trials, response
from carry_crossing import outcomes, run
from carry_mixed_train import load_demos
from carry_setdown import LAUNCH
from carry_unified import UnifiedActor
from torch import Tensor

SEARCH_SEED = 68011


@torch.no_grad()
def directions(actor: UnifiedActor, data: Path, groups: list[Tensor]) -> Tensor:
    """Project a one-tick change in the approach onto the existing weights. No new actor inputs."""
    samples, metrics = load_demos(data, "early")
    demo = samples[:, metrics["success"] & metrics["set_down_and_regrasp"]]
    # Use demonstrations to choose search coordinates only. The coefficient for each
    # coordinate will be selected from closed-loop outcomes on new starts.
    action = demo[:, :, INPUT_DIM:]
    change = torch.zeros_like(action)
    end = 195  # End of the scripted approach to the cylinder.
    change[LAUNCH:end] = (action[LAUNCH + 1 : end + 1] - action[LAUNCH - 1 : end - 1]) / 2
    other = torch.cat(groups)[::3, :INPUT_DIM]
    x = torch.cat((demo[:, :, :INPUT_DIM].flatten(0, 1), other))
    h = torch.cat([actor.features(part) for part in x.split(1024)]).double()
    h = torch.cat((h, torch.ones_like(h[:, :1])), dim=1)
    y = change.flatten(0, 1).double()
    # Penalize changes on ordinary carries and on the other parts of the transfer.
    basis = torch.linalg.solve(h.T @ h + 0.01 * torch.eye(h.shape[1]), h[: len(y)].T @ y).T.float()
    arm = basis.clone()
    arm[5] = 0
    jaw = basis - arm
    return torch.stack((arm, jaw))


@torch.no_grad()
def compare(actor: UnifiedActor, updates: Tensor, count: int, seed: int) -> dict[str, Tensor]:
    """Run the same four cases per start for every candidate, including the unmodified actor."""
    batch = brake_trials(seed, count)
    assert batch.brake_tick is not None
    k = len(updates)
    ids = torch.arange(count * 4).view(4, count).repeat(1, k).flatten()
    batch = replace(
        batch,
        trials=Trials(batch.trials.tick[ids], batch.trials.speed[ids]),
        initial=batch.initial[ids],
        delta=batch.delta[ids],
        pass_goal=batch.pass_goal[ids],
        brake_tick=batch.brake_tick[ids],
    )
    weight = actor.motor[-1].weight + updates[:, :, :-1]
    bias = actor.motor[-1].bias + updates[:, :, -1]

    def policy(obs: Tensor) -> Tensor:
        h = actor.features(obs).view(4, k, count, -1)
        return (torch.einsum("bknd,kad->bkna", h, weight) + bias[:, None, :]).reshape(-1, 6)

    trace = run(batch, policy, record=True)
    result = outcomes(batch, trace)
    fork = response(batch, trace, result)
    scores = {name: value.view(4, k, count).sum(2).T for name, value in result.items() if value.dtype == torch.bool}
    scores["both"] = fork["stop_and_cancel"].view(k, count).sum(1)
    return scores


def select(coords: Tensor, scores: dict[str, Tensor]) -> int:
    """Prefer safe support, then solving both branches, overall success and small changes."""
    unsafe = scores["unsafe_release"].sum(1)
    success = scores["success"].sum(1)
    norm = coords.square().sum(1)
    return max(
        range(len(coords)), key=lambda i: (-int(unsafe[i]), int(scores["both"][i]), int(success[i]), -float(norm[i]))
    )


@torch.no_grad()
def refine(actor: UnifiedActor, data: Path, groups: list[Tensor], output: Path) -> list[float]:
    basis = directions(actor, data, groups)
    offsets = [[a, b] for a in (0.0, 0.5, 1.0, 1.5, 2.0) for b in (-0.5, 0.0, 0.5, 1.0) if a or b]
    # Limit the number of simultaneous MuJoCo worlds. Re-evaluate the warm start
    # alongside each group so it can win even when all changes degrade performance.
    trials = []
    for i in range(4):
        coords = torch.tensor([[0.0, 0.0], *offsets[i::4]])
        updates = torch.einsum("ij,jab->iab", coords, basis)
        metrics = compare(actor, updates, count=5, seed=SEARCH_SEED)
        trials.append((coords, updates, metrics))
        print("Search group", i + 1, "paired successes", metrics["both"].tolist(), flush=True)
    coords = torch.cat([trial[0] for trial in trials])
    scores = {k: torch.cat([m[k] for _, _, m in trials]) for k in trials[0][2]}
    best = select(coords, scores)
    update = torch.cat([trial[1] for trial in trials])[best]
    actor.motor[-1].weight.add_(update[:, :-1])
    actor.motor[-1].bias.add_(update[:, -1])
    torch.save({"coordinates": coords, "scores": scores, "selected": best, "seed": SEARCH_SEED}, output / "search.pt")
    torch.save(actor.state_dict(), output / "unified.pt")
    return coords[best].tolist()
