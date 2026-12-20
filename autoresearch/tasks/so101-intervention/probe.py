"""Calibrate the handoff or measure how far a trained actor diverts unaided.

uv run python autoresearch/tasks/so101-intervention/probe.py --episodes 64 --seed 31
uv run python autoresearch/tasks/so101-intervention/probe.py --seed 71 --actors runs/.../plain.pt
uv run python autoresearch/tasks/so101-intervention/probe.py --handoff 25 --actors runs/.../plain.pt
"""

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import torch
from curriculum import Learner, expert
from elbows_learn.rl import MLPPolicy
from elbows_sim.tasks.pose import GRIPPER_FRAME
from intervention import DEVICE, TRACK_DIM, Actor, Inputs, make_worlds

from elbows_sim import TaskEnv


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


class HandoffSimulationError(RuntimeError):
    """An early simulator reset invalidated this paired check."""


@dataclass
class Handoff:
    prior: torch.Tensor
    touched: torch.Tensor
    success: torch.Tensor

    @property
    def new_saves(self) -> torch.Tensor:
        return ~self.prior & self.touched & self.success


@torch.no_grad()
def replay_handoff(
    env: TaskEnv,
    tracker: MLPPolicy,
    catcher: MLPPolicy,
    actor: Actor | None,
    seed: int,
    ticks: int,
    *,
    command_std: float = 0.0,
    scenario: Literal["save", "pass"] = "save",
) -> Handoff:
    """Replay a goal-blind prefix. Gate checks always use deterministic save trials."""
    task = env.task
    previous = task.scenario
    task.scenario = scenario
    try:
        raw = env.reset(seed=seed)["policy"]
        launch = task.launch.clone()
        cut = launch + ticks
        last_cut = int(cut.max())
        plan = Inputs(env)
        prior = torch.zeros_like(launch, dtype=torch.bool)
        for tick in range(task.max_episode_steps):
            x = plan.observe(tick, raw)
            if actor is None:
                command = tracker.act({"policy": x[:, :TRACK_DIM]})
            else:
                command = actor(x)
                if command_std:
                    command = command + command_std * torch.randn_like(command)
                command = command.clamp(-1, 1)
            if tick <= last_cut:
                prior |= (tick == cut) & task.touched
            if tick < last_cut:
                base = command if actor is None else tracker.act({"policy": x[:, :TRACK_DIM]})
                intercept = catcher.act({"policy": raw[:, : task.catch_roll_dim]})
                prefix = torch.where((tick < launch)[:, None], base, intercept)
                command = torch.where((tick < cut)[:, None], prefix, command)
            result = env.step(command)
            if result.truncated.any():
                raise HandoffSimulationError(f"{int(result.truncated.sum())} worlds truncated at tick {tick}")
            raw = result.obs["policy"]
        ep = result.info["episode"]
        return Handoff(prior, ep["touched"].bool(), ep["success"].bool())
    finally:
        task.scenario = previous


@torch.no_grad()
def handoff(episodes: int, seed: int, ticks: int, checkpoints: list[Path], noise: list[float], paired: bool) -> None:
    """Compare learners from identical assisted starts. Split by contact before takeover."""
    torch.set_num_threads(1)
    tracker, catcher = expert("tracker"), expert("catcher")
    actor = Learner(tracker, 0.08).to(DEVICE).actor.eval()
    env = make_worlds(episodes)
    try:
        # Probe the initial weights before loading any trained actor.
        trials = [(None, std) for std in [0.0, *noise]] + [(path, 0.0) for path in checkpoints]
        tracker_pass = None
        for checkpoint, std in trials:
            if checkpoint is not None:
                actor.load_state_dict(torch.load(checkpoint, map_location=DEVICE, weights_only=True))
            torch.manual_seed(seed)
            outcome = replay_handoff(env, tracker, catcher, actor, seed, ticks, command_std=std)
            print(
                checkpoint or "initial",
                "std",
                std,
                "prior contacts",
                int(outcome.prior.sum()),
                "new contacts",
                int((outcome.touched & ~outcome.prior).sum()),
                "new saves",
                int(outcome.new_saves.sum()),
                "total saves",
                int(outcome.success.sum()),
                flush=True,
            )
            if paired and not std:
                other = replay_handoff(env, tracker, catcher, actor, seed, ticks, scenario="pass")
                valid = ~(outcome.prior | other.prior)
                # A clean pass by the initial tracker establishes that avoiding contact was possible.
                clean_pass = valid & ~other.touched & other.success
                if checkpoint is None:
                    tracker_pass = clean_pass
                assert tracker_pass is not None
                print(
                    "eligible",
                    int(valid.sum()),
                    "pass touches",
                    int((valid & other.touched).sum()),
                    "keep only touches",
                    int((valid & outcome.touched & ~other.touched).sum()),
                    "pass only touches",
                    int((valid & ~outcome.touched & other.touched).sum()),
                    "save and clean pass",
                    int((outcome.new_saves & clean_pass).sum()),
                    "saves where tracker could pass",
                    int((outcome.new_saves & tracker_pass).sum()),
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
    parser.add_argument("--noise", nargs="+", type=float, help="Test command noise on the initial actor after handoff")
    parser.add_argument("--paired", action="store_true", help="Replay the same prefix with opposite intent")
    args = parser.parse_args()
    if args.handoff is not None:
        if not 0 <= args.handoff <= 100 or any(std < 0 for std in args.noise or []):
            parser.error("Use a handoff between 0 and 100 ticks and nonnegative noise")
        handoff(args.episodes, args.seed, args.handoff, args.actors or [], args.noise or [], args.paired)
    elif args.noise or args.paired:
        parser.error("--noise and --paired require --handoff")
    elif args.actors:
        diversion(args.episodes, args.seed, args.actors)
    else:
        probe(args.episodes, args.seed)
