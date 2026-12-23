"""Imitation warm start for the payload part of the goal-conditioned actor."""

import torch
from carry_actor import INPUT_DIM, OBS_DIM, TRACK_DIM, PayloadActor
from elbows_sim.tasks.so101_tracking import HISTORY, MOTION_DIM
from torch import Tensor


def perturb(observations: Tensor) -> None:
    """Perturb a private sample in place. Preserve plan, goals, discrete contacts and action labels."""
    history = observations[:, MOTION_DIM:TRACK_DIM].view(-1, HISTORY, 18)
    # Independent joint angle, velocity and previous-command noise plus a constant angle bias.
    noise = history.new_tensor([0.003] * 6 + [0.025] * 6 + [0.002] * 6)
    history.add_(torch.randn_like(history) * noise)
    history[:, :, :6] += torch.randn(len(history), 1, 6) * 0.005
    scene = observations[:, TRACK_DIM:OBS_DIM]
    scene[:, :12] += torch.randn_like(scene[:, :12]) * 0.003
    # Block position, velocity and hand-relative displacement are already scaled.
    observations[:, OBS_DIM : OBS_DIM + 9] += torch.randn(len(history), 9) * 0.01


@torch.no_grad()
def targets(actor: PayloadActor, samples: Tensor) -> tuple[Tensor, Tensor]:
    """Regress the residual against the action taken in the unperturbed teacher rollout."""
    base, features = actor.features(samples[:, :INPUT_DIM])
    return features, samples[:, INPUT_DIM:] - base


def fit_payload(actor: PayloadActor, demos: Tensor, *, steps: int, seed: int, jitter: bool) -> None:
    if demos.ndim != 2 or not len(demos) or demos.size(1) != INPUT_DIM + 6 or not demos.isfinite().all():
        raise ValueError("Expected finite demonstrations with one pre-action observation and six commands per row")
    generator = torch.Generator().manual_seed(seed)
    optimizer = torch.optim.Adam(actor.payload.parameters(), lr=0.001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=1e-5)
    # The reach model stays frozen, so clean features can be computed once.
    clean, labels = targets(actor, demos)
    for _ in range(steps):
        ids = torch.randint(len(demos), (512,), generator=generator)
        if jitter:
            noisy = demos[ids[:256]]
            perturb(noisy[:, :INPUT_DIM])
            features, desired = targets(actor, noisy)
            features = torch.cat((features, clean[ids[256:]]))
            desired = torch.cat((desired, labels[ids[256:]]))
        else:
            features, desired = clean[ids], labels[ids]
        loss = (actor.payload(features) - desired).square().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        schedule.step()
    if not torch.isfinite(loss):
        raise RuntimeError("Payload training diverged")
