"""Train the cord shutter actor with full, on-policy CPU MuJoCo episodes."""

import argparse
import json
import math
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import torch
from cord_policy import OBS, ShutterActor, episode
from cord_shutter import nominal
from cord_trials import demonstration, pair
from elbows_learn.rl.ppo import ActorCritic, PPOConfig
from elbows_learn.rl.ppo_training import Rollout, advantages_and_returns, update
from torch import nn

DEMO_SEEDS = range(31000, 31032)
TRAIN_START = 100000
STEPS = len(nominal())


def example(seed):
    demo = demonstration(seed)
    return None if demo is None else tuple(t.numpy() for t in demo)


def samples(job):
    """Send arrays between CPU workers to avoid a shared-memory dependency."""
    weights, seed, soft, noise = job
    actor = ShutterActor()
    actor.load_state_dict({k: torch.from_numpy(v) for k, v in weights.items()})
    x, u, result = episode(pair(seed)[soft], actor, torch.from_numpy(noise))
    return x.numpy(), u.numpy(), result


def learner(cfg: PPOConfig):
    model = ActorCritic(OBS, 6, hidden=cfg.hidden, init_log_std=cfg.init_log_std)
    model.actor = ShutterActor()
    model.norm = nn.Identity()
    model.log_std.requires_grad_(False)
    nn.init.zeros_(model.critic[-1].weight)
    optim = torch.optim.Adam(
        [
            {"params": [model.actor.kernel, *model.actor.feedback.parameters()], "lr": cfg.lr},
            {"params": [model.actor.center], "lr": 0.1 * cfg.lr},
            {"params": model.critic.parameters(), "lr": cfg.critic_lr},
        ]
    )
    return model, optim


@torch.no_grad()
def collect(model, pool, start: int, pairs: int):
    """All actions are sampled from the current policy. Only the simulator clips them."""
    weights = {k: v.numpy() for k, v in model.actor.state_dict().items()}
    noise = torch.randn(pairs * 2, STEPS, 6) * model.log_std.exp()
    jobs = [(weights, start + i // 2, i % 2, draw.numpy()) for i, draw in enumerate(noise)]
    data = Rollout.allocate(STEPS, len(jobs), OBS, 6, torch.device("cpu"))
    metrics = []
    for i, (x, u, outcome) in enumerate(pool.map(samples, jobs)):
        data.observations[:, i] = torch.from_numpy(x)
        data.actions[:, i] = torch.from_numpy(u)
        data.rewards[-1, i] = outcome["reward"]
        metrics.append(outcome)
    data.dones[-1] = 1
    obs = data.observations.flatten(0, 1)
    old = model.dist(obs)
    data.log_probs.copy_(old.log_prob(data.actions.flatten(0, 1)).sum(-1).view(STEPS, -1))
    data.values.copy_(model.value(obs).view(STEPS, -1))
    if not torch.allclose(old.mean.view_as(data.actions) + noise.transpose(0, 1), data.actions, atol=2e-6):
        raise RuntimeError("Worker and learner disagree about the acting policy")
    if not all(torch.isfinite(t).all() for t in vars(data).values() if t is not None):
        raise RuntimeError("Non-finite shutter rollout")
    return data, metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--examples", type=Path, help="Reuse verified examples from this demonstration split")
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=24)
    parser.add_argument("--pairs", type=int, default=8)
    parser.add_argument("--seed", type=int, default=202)
    args = parser.parse_args()
    if min(args.workers, args.iterations, args.pairs) < 1:
        parser.error("Workers, iterations and pairs must be positive")
    cfg = PPOConfig(
        total_steps=STEPS * 2 * args.pairs * args.iterations,
        rollout_steps=STEPS,
        hidden=(64, 64),
        gamma=1.0,
        gae_lambda=0.997,
        lr=0.00005,
        critic_lr=0.0005,
        critic_max_grad_norm=1.0,
        init_log_std=math.log(0.003),
        epochs=4,
        minibatches=4,
        target_kl=0.015,
    )
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    model, optim = learner(cfg)
    with ProcessPoolExecutor(args.workers, initializer=torch.set_num_threads, initargs=(1,)) as pool:
        if args.examples:
            examples = torch.load(args.examples, map_location="cpu", weights_only=True)
            if not set(examples).issubset(DEMO_SEEDS):
                raise ValueError("Expected only training demonstration seeds")
        else:
            examples = {
                seed: tuple(torch.from_numpy(a) for a in row)
                for seed, row in zip(DEMO_SEEDS, pool.map(example, DEMO_SEEDS), strict=True)
                if row is not None
            }
        torch.save(examples, out / "examples.pt")
        error = model.actor.fit(examples)
        metadata = {"args": vars(args), "config": asdict(cfg), "examples": list(examples), "rms_rad": error}
        (out / "config.json").write_text(json.dumps(metadata, indent=2, default=str) + "\n")
        print(f"{len(examples)} demonstrations, fit RMS {error:.6f} rad", flush=True)
        torch.save(model.actor.state_dict(), out / "warm.pt")
        with (out / "train.jsonl").open("x") as log:
            for i in range(args.iterations):
                start = TRAIN_START + i * args.pairs
                data, metrics = collect(model, pool, start, args.pairs)
                adv, returns = advantages_and_returns(model, data, data.observations[-1], cfg)
                stats = update(model, optim, data, adv, returns, cfg, imitation_weight=0.0)
                if stats is None or not all(torch.isfinite(p).all() for p in model.parameters()):
                    raise RuntimeError("Non-finite PPO update")
                row = dict(
                    iteration=i + 1,
                    start=start,
                    center=model.actor.center.item(),
                    reward=data.rewards[-1].mean().item(),
                    **stats,
                )
                for name, group in (("ordinary", metrics[::2]), ("soft", metrics[1::2])):
                    row[name] = sum(m["success"] for m in group)
                print(json.dumps(dict(row, outcomes=metrics), allow_nan=False), file=log, flush=True)
                print(i + 1, row["ordinary"], row["soft"], round(row["reward"], 3), row["approx_kl"], flush=True)
                if (i + 1) % 6 == 0:
                    torch.save(model.actor.state_dict(), out / f"actor-{i + 1}.pt")
        torch.save(model.actor.state_dict(), out / "final.pt")
        torch.save({"model": model.state_dict(), "optimizer": optim.state_dict()}, out / "training.pt")


if __name__ == "__main__":
    main()
