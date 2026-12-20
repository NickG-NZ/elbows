"""Fixed-update intervention study. Edit the schedule or PPO settings for a new trial."""

import json
import os
import time
from pathlib import Path
from uuid import uuid4

import torch
from curriculum import Learner, collect_episode, expert, learn, optimizer_for
from elbows_learn.rl import PPOConfig
from intervention import CACHE, DEVICE, make_worlds

METHOD = "plain"
FOCUSED = False
BATCHES = 40
WORLDS = 2048
FADE = 28


def strength_at(method: str, batch: int, focused: bool) -> float:
    """Amount of training help for this zero-based batch."""
    if method == "plain":
        return 0.0
    if not focused:
        return max(0.0, 1 - batch / FADE)
    # Concentrate the first 21 updates where the initialized actor begins missing.
    start, knee = {"reverse": (0.5875, 0.25), "residual": (0.82, 0.45)}[method]
    if batch < 21:
        return start + (knee - start) * batch / 21
    return knee * max(0.0, (FADE - batch) / (FADE - 21))


def train(seed: int, out: Path, budget_s: float) -> None:
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    tracker, catcher = expert("tracker"), expert("catcher")
    env = make_worlds(WORLDS)
    model = Learner(tracker, std=0.08).to(DEVICE)
    cfg = PPOConfig(
        epochs=3,
        minibatches=48,
        lr=1e-4,
        critic_lr=5e-4,
        critic_max_grad_norm=1.0,
        gamma=0.995,
        gae_lambda=0.97,
        target_kl=0.015,
    )
    opt = optimizer_for(model, cfg, tracker_lr=1e-7)
    try:
        # Compile kernels before timing the matched training batches.
        env.reset(seed=seed)
        for _ in range(3):
            env.step(env.task.previous_action)
        start = time.monotonic()
        learner_steps = 0
        for i in range(BATCHES):
            strength = strength_at(METHOD, i, FOCUSED)
            data, valid, stats = collect_episode(
                env, model, tracker, catcher, METHOD, strength, seed * 10000 + 1000 + i
            )
            stats.update(learn(model, opt, data, valid, cfg))
            learner_steps += stats["learner_steps"]
            del data, valid
            elapsed = time.monotonic() - start
            print(
                json.dumps(dict(batch=i + 1, method=METHOD, strength=strength, seconds=round(elapsed, 1), **stats)),
                flush=True,
            )
            if elapsed > budget_s and i + 1 < BATCHES:
                raise RuntimeError("Incomplete fixed-update trial")
        if strength != 0 or FADE > BATCHES - 10:
            raise ValueError("Require at least ten final batches without assistance")
        state = model.actor.state_dict()
        torch.save(state, out / "policy.pt")
        if DEVICE.type == "cuda":
            # The default runner removes temporary artifacts after scoring.
            path = CACHE / "actors" / f"{METHOD}-s{seed}-{uuid4().hex[:10]}.pt"
            path.parent.mkdir(exist_ok=True, parents=True)
            torch.save(state, path)
            print("saved", path, "learner_steps", learner_steps, flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    train(int(os.environ["AR_SEED"]), Path(os.environ["AR_OUT_DIR"]), float(os.environ["AR_TIME_BUDGET"]))
