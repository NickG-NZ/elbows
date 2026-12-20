"""Calibrate the handoff or measure how far a trained actor diverts unaided.

uv run python autoresearch/tasks/so101-intervention/probe.py --episodes 64 --seed 31
uv run python autoresearch/tasks/so101-intervention/probe.py --seed 71 --actors runs/.../plain.pt
uv run python autoresearch/tasks/so101-intervention/probe.py --handoff 25 --actors runs/.../plain.pt
"""

import argparse
from pathlib import Path

import torch
from curriculum import Learner, expert
from elbows_sim.tasks.pose import GRIPPER_FRAME
from intervention import DEVICE, Actor, Inputs, make_worlds


@torch.no_grad()
def probe(episodes: int, seed: int) -> None:
    torch.set_num_threads(1)
    tracker, catcher = expert("tracker"), expert("catcher")
    actor = Learner(tracker, 0.08).to(DEVICE).actor.eval()
    env = make_worlds(episodes)
    task = env.task
    task.scenario = "save"
    conditions = [(n, 1.0) for n in (0, 10, 25, 50, 75, 100)] + [(100, a) for a in (0.2, 0.4, 0.6, 0.8, 0.9)]
    print("ticks strength touched stopped reach success")
    try:
        for duration, strength in conditions:
            raw = env.reset(seed=seed)["policy"]
            launch = task.launch.clone()
            plan = Inputs(env)
            for tick in range(task.max_episode_steps):
                x = plan.observe(tick, raw)
                mean = actor(x)
                command = mean.clamp(-1, 1)
                if duration:
                    active = (tick >= launch) & (tick < launch + duration)
                    intercept = catcher.act({"policy": raw[:, : task.catch_roll_dim]})
                    assisted = command.lerp(intercept, strength)
                    command = torch.where(active[:, None], assisted, command)
                result = env.step(command)
                if result.truncated.any():
                    raise RuntimeError("Simulation failed during probe")
                raw = result.obs["policy"]
            ep = result.info["episode"]
            counts = [int(ep[k].sum()) for k in ("touched", "object_goal", "reach", "success")]
            print(duration, strength, *counts, flush=True)
    finally:
        env.close()


@torch.no_grad()
def handoff(episodes: int, seed: int, ticks: int, checkpoints: list[Path]) -> None:
    """Compare learners from identical assisted starts. Split by contact before takeover."""
    torch.set_num_threads(1)
    tracker, catcher = expert("tracker"), expert("catcher")
    initial = Learner(tracker, 0.08).to(DEVICE).actor.eval()
    actor = Actor().to(DEVICE).eval()
    env = make_worlds(episodes)
    task = env.task
    task.scenario = "save"
    try:
        for checkpoint in [None, *checkpoints]:
            if checkpoint is not None:
                actor.load_state_dict(torch.load(checkpoint, map_location=DEVICE, weights_only=True))
            learner = initial if checkpoint is None else actor
            raw = env.reset(seed=seed)["policy"]
            launch = task.launch.clone()
            plan = Inputs(env)
            prior = torch.zeros_like(launch, dtype=torch.bool)
            for tick in range(task.max_episode_steps):
                x = plan.observe(tick, raw)
                prior |= (tick == launch + ticks) & task.touched
                intercept = catcher.act({"policy": raw[:, : task.catch_roll_dim]})
                prefix = torch.where((tick < launch)[:, None], initial(x).clamp(-1, 1), intercept)
                command = torch.where((tick < launch + ticks)[:, None], prefix, learner(x).clamp(-1, 1))
                result = env.step(command)
                if result.truncated.any():
                    raise RuntimeError("Simulation failed during handoff")
                raw = result.obs["policy"]
            ep = result.info["episode"]
            success = ep["success"].bool()
            print(
                checkpoint or "initial",
                "prior contacts",
                int(prior.sum()),
                "new contacts",
                int((ep["touched"].bool() & ~prior).sum()),
                "new saves",
                int((success & ~prior).sum()),
                "total saves",
                int(success.sum()),
                flush=True,
            )
    finally:
        env.close()


@torch.no_grad()
def diversion(episodes: int, seed: int, checkpoints: list[Path]) -> None:
    """Keep the plan and intent fixed across still/save, then flip only intent at launch."""
    torch.set_num_threads(1)
    actor = Actor().to(DEVICE).eval()
    env = make_worlds(episodes)
    task = env.task
    try:
        for checkpoint in checkpoints:
            actor.load_state_dict(torch.load(checkpoint, map_location=DEVICE, weights_only=True))
            print(checkpoint)
            paths = {}
            goal_effect = []
            for case in ("still", "save", "pass", "settle"):
                task.scenario = case
                raw = env.reset(seed=seed)["policy"]
                launch = task.launch.clone()
                plan = Inputs(env)
                path = []
                for tick in range(task.max_episode_steps):
                    x = plan.observe(tick, raw)
                    action = actor(x).clamp(-1, 1)
                    if case == "save":
                        now = launch == tick
                        if now.any():
                            flipped = x[now].clone()
                            flipped[:, -1] = 1
                            delta = action[now] - actor(flipped).clamp(-1, 1)
                            goal_effect.append(delta.abs().amax(1))
                    path.append(env.sim.frame_pos(GRIPPER_FRAME).clone())
                    result = env.step(action)
                    if result.truncated.any():
                        raise RuntimeError("Simulation failed during probe")
                    raw = result.obs["policy"]
                ep = result.info["episode"]
                print(case, "success", int(ep["success"].sum()), "touched", int(ep["touched"].sum()))
                if case in ("still", "save"):
                    paths[case] = torch.stack(path)
            peak = (paths["save"] - paths["still"]).norm(dim=2).amax(0) * 1000
            print("peak hand deviation (mm) median/max", peak.median().item(), peak.max().item())
            print("median max command change from flipping intent at launch", torch.cat(goal_effect).median().item())
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=64)
    parser.add_argument("--seed", type=int, default=31)
    parser.add_argument("--actors", nargs="+", type=Path, help="Compare saved actors")
    parser.add_argument("--handoff", type=int, help="Use a common prefix with this many catcher ticks after launch")
    args = parser.parse_args()
    if args.handoff is not None:
        if not args.actors or not 0 <= args.handoff <= 100:
            parser.error("--handoff requires --actors and a duration between 0 and 100 ticks")
        handoff(args.episodes, args.seed, args.handoff, args.actors)
    elif args.actors:
        diversion(args.episodes, args.seed, args.actors)
    else:
        probe(args.episodes, args.seed)
