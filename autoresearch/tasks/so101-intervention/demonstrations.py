"""Generate a common warm start and goal-paired demonstration data for SO-101 PPO."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import torch
from curriculum import Learner, expert
from elbows_learn.rl import MLPPolicy
from intervention import CACHE, DEVICE, OBS_DIM, TRACK_DIM, Actor, Inputs, make_worlds
from torch import Tensor

from elbows_sim import TaskEnv

CASES = ("save", "pass", "abort", "still", "settle")
PREFIX = 10
CATCH = 75
DATA_SEED = 271828


@torch.no_grad()
def episode(env: TaskEnv, tracker: MLPPolicy, catcher: MLPPolicy, case: str, seed: int) -> tuple[Tensor, Tensor]:
    """Record actions from successful experts. The pass override is never a target before handoff."""
    task = env.task
    task.scenario = "pass" if case == "abort" else case
    raw = env.reset(seed=seed)["policy"]
    plan = Inputs(env)
    launch = task.launch.clone()
    duration = {"save": CATCH, "abort": PREFIX}.get(case, 0)
    # Store pre-action observations until the terminal outcome is known.
    records = torch.empty((task.max_episode_steps, env.num_envs, OBS_DIM + 6), device=env.device)
    failed = torch.zeros_like(launch, dtype=torch.bool)
    for tick in range(task.max_episode_steps):
        x = plan.observe(tick, raw)
        command = tracker.act({"policy": x[:, :TRACK_DIM]})
        if duration:
            intercept = catcher.act({"policy": raw[:, : task.catch_roll_dim]})
            use = (tick >= launch) & (tick < launch + duration)
            command = torch.where(use[:, None], intercept, command)
        records[tick] = torch.cat((x, command), 1)
        step = env.step(command)
        failed |= step.truncated
        raw = step.obs["policy"]
    ep = step.info["episode"]
    # TaskEnv resets a failed world immediately. It is absent from the last episode summary.
    success = torch.zeros_like(failed)
    active = step.terminated | step.truncated
    success[active] = ep["success"].bool() & (ep["touched"].bool() == (case == "save"))
    success &= ~failed
    # Per family keep 48 examples per start, with extra resolution at the first decision.
    times = torch.arange(48, device=env.device)[:, None]
    if case in ("save", "pass", "abort"):
        first = PREFIX if case == "abort" else 0
        offsets = torch.where(times < 20, times + first, 20 + first + (times - 20) * 4)
        indices = launch + offsets
    else:
        indices = torch.where(times < 16, launch + times, (times - 16) * task.max_episode_steps // 32)
    return records[indices, torch.arange(env.num_envs, device=env.device)], success


def paired_examples(env: TaskEnv, tracker: MLPPolicy, catcher: MLPPolicy, seed: int) -> tuple[Tensor, int]:
    previous = env.task.scenario
    try:
        results = [episode(env, tracker, catcher, case, seed) for case in CASES]
    finally:
        env.task.scenario = previous
    eligible = torch.stack([ok for _, ok in results]).all(0)
    n = int(eligible.sum())
    if not n:
        raise ValueError("No starts with five successful demonstrations")
    examples = torch.stack([rows[:, eligible] for rows, _ in results])
    if not examples.isfinite().all():
        raise ValueError("Invalid demonstration")
    return examples.flatten(0, 2), n


def imitation_loss(actor: Actor, examples: Tensor, count: int, generator: torch.Generator) -> Tensor:
    """Fixed-variance Gaussian mean regression. Exploration variance is learned by PPO alone."""
    ids = torch.randint(len(examples), (count,), generator=generator, device=examples.device)
    sample = examples[ids]
    return (actor(sample[:, :OBS_DIM]) - sample[:, OBS_DIM:]).square().sum(-1).mean()


def prepare(destination: Path, worlds: int = 1024, steps: int = 5000) -> None:
    torch.set_num_threads(1)
    torch.manual_seed(DATA_SEED)
    tracker, catcher = expert("tracker"), expert("catcher")
    env = make_worlds(worlds)
    try:
        demos, pairs = paired_examples(env, tracker, catcher, DATA_SEED)
    finally:
        env.close()
    print("matched starts", pairs, "of", worlds, "demonstration ticks", len(demos), flush=True)
    if pairs < worlds // 2:
        raise RuntimeError("Too few successful paired demonstrations")
    actor = Learner(tracker, 0.08).to(DEVICE).actor
    actor.track.requires_grad_(False)
    optimizer = torch.optim.Adam(actor.scene.parameters(), lr=0.001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps, eta_min=0.00005)
    generator = torch.Generator(device=DEVICE).manual_seed(DATA_SEED)
    for step in range(steps):
        loss = imitation_loss(actor, demos, 2048, generator)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(actor.scene.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        schedule.step()
        if (step + 1) % 500 == 0:
            print("BC step", step + 1, "action MSE", loss.item() / 6, flush=True)
    destination.mkdir(parents=True, exist_ok=False)
    torch.save(actor.state_dict(), destination / "warm.pt")
    torch.save(demos, destination / "examples.pt")
    for path in (destination / "warm.pt", destination / "examples.pt"):
        with path.open("rb") as stream:
            print(path.name, hashlib.file_digest(stream, "sha256").hexdigest(), flush=True)


def load_data(directory: str, warm_hash: str, data_hash: str, actor: Actor) -> Tensor:
    """Use exactly the same checkpoint and examples for every candidate."""
    root = CACHE / directory if "AR_CACHE_DIR" in os.environ else Path(directory)

    def verified(name: str, digest: str):
        with (root / name).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError(f"Unexpected demonstration artifact {name}")
            stream.seek(0)
            return torch.load(stream, map_location=DEVICE, weights_only=True)

    actor.load_state_dict(verified("warm.pt", warm_hash))
    return verified("examples.pt", data_hash)
