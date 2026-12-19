"""`elbows-learn` command line: list / train <recipe> / eval <checkpoint> / deploy-sim <run> / latency <recording>."""

from __future__ import annotations

import argparse
import dataclasses
import functools
import json
from pathlib import Path

import torch
from elbows_sim.backends import BACKENDS
from elbows_sim.evaluate import evaluate, save_video

from elbows_sim import TaskEnv, make_sim

from .deploy import latency
from .deploy.so101_pose import sim as deploy_sim
from .plots import plot_training
from .rl import MLPPolicy, PPOConfig, train_ppo
from .rl.recipes import RECIPES, Recipe
from .rl.wrappers import build_task


def resolve(args: argparse.Namespace) -> Recipe:
    """The named recipe with any command-line overrides applied."""
    recipe = RECIPES[args.recipe]
    overrides = {"backend": args.backend, "num_envs": args.num_envs}
    overrides = {key: value for key, value in overrides.items() if value is not None}
    ppo = dataclasses.replace(recipe.ppo, total_steps=args.steps) if args.steps else recipe.ppo
    ppo = dataclasses.replace(ppo, **dict(parse_ppo_arg(kv) for kv in args.ppo))
    task_kwargs = {**recipe.task_kwargs, **dict(parse_task_arg(kv) for kv in args.task_arg)}
    return dataclasses.replace(recipe, ppo=ppo, task_kwargs=task_kwargs, **overrides)


def parse_ppo_arg(kv: str) -> tuple[str, object]:
    """KEY=VALUE for a `PPOConfig` field, with VALUE parsed as JSON (null for None)."""
    key, sep, raw = kv.partition("=")
    if not sep or key not in {f.name for f in dataclasses.fields(PPOConfig)}:
        raise SystemExit(f"--ppo expects FIELD=VALUE with a PPOConfig field, got {kv!r}")
    try:
        return key, json.loads(raw)
    except json.JSONDecodeError:
        raise SystemExit(f"--ppo {key}: {raw!r} is not a JSON value (numbers, true/false, null)") from None


def parse_task_arg(kv: str) -> tuple[str, object]:
    """KEY=VALUE, with VALUE parsed as JSON when possible (numbers, lists, true/false), else a string.
    Paths in `urdf` and `actuators` are made absolute so the saved recipe still works from another directory."""
    key, sep, raw = kv.partition("=")
    if not sep:
        raise SystemExit(f"--task-arg expects KEY=VALUE, got {kv!r}")
    try:
        value = json.loads(raw)
    except json.JSONDecodeError:
        value = raw
    if key in ("urdf", "actuators"):
        value = str(Path(value).expanduser().resolve())
    return key, value


def cmd_list(_: argparse.Namespace) -> None:
    for r in RECIPES.values():
        print(f"{r.name:<24} task={r.task:<12} {r.description}")


def cmd_train(args: argparse.Namespace) -> None:
    recipe = resolve(args)
    out = Path(args.out or f"runs/{recipe.name}-{recipe.backend}-s{args.seed}")
    out.mkdir(parents=True, exist_ok=True)
    (out / "recipe.json").write_text(json.dumps(recipe.to_dict(), indent=2))
    torch.manual_seed(args.seed)
    task = recipe.make_task()
    env = TaskEnv(task, make_sim(recipe.backend, task.scene, recipe.num_envs, args.device), seed=args.seed)
    log_path = out / "train.jsonl"
    log_file = log_path.open("w")

    def log(row: dict) -> None:
        log_file.write(json.dumps(row) + "\n")
        log_file.flush()
        if row["iter"] % args.log_every == 0 or "eval_return" in row or "stop" in row:
            print(" ".join(f"{key}={value}" for key, value in row.items()), flush=True)

    def checkpoint(policy: MLPPolicy, name: str) -> None:
        # The best checkpoint is policy.pt, which eval and deploy load.
        filename = "policy.pt" if name == "best" else f"policy_{name}.pt"
        policy.save(out / filename, **recipe.checkpoint_metadata())

    eval_env = None
    evaluate_policy = None
    if recipe.eval_episodes:
        eval_task = recipe.make_task()
        eval_num_envs = min(recipe.num_envs, recipe.eval_episodes)
        eval_sim = make_sim(recipe.backend, eval_task.scene, eval_num_envs, args.device)
        eval_env = TaskEnv(eval_task, eval_sim, seed=args.seed + 1)
        evaluate_policy = functools.partial(evaluate_stats, eval_env, recipe.eval_episodes, args.seed + 1)

    stop_reason = "interrupted"
    try:
        result = train_ppo(env, recipe.ppo, log, evaluate=evaluate_policy, checkpoint=checkpoint)
        stop_reason = result.stop_reason
        if result.best_eval is None:
            result.policy.save(out / "policy.pt", **recipe.checkpoint_metadata())
        print(f"stopped: {stop_reason} after {result.iterations} iterations; best eval {result.best_eval}")
    finally:
        log_file.close()
        env.close()
        if eval_env is not None:
            eval_env.close()
        print(f"saved {plot_training(log_path, out / 'reward.png', stop_reason)}")
    print(f"saved {out / 'policy.pt'}")
    if recipe.eval_episodes:
        run_eval(
            out / "policy.pt",
            backend=recipe.backend,
            episodes=recipe.eval_episodes,
            num_envs=min(recipe.num_envs, recipe.eval_episodes),
            device=args.device,
            seed=args.seed,
            video=out / "eval.mp4",
        )


def evaluate_stats(env: TaskEnv, episodes: int, seed: int, policy: MLPPolicy) -> dict[str, float]:
    """Deterministic episodes' mean stats, for training's periodic evaluation."""
    stats, _ = evaluate(env, policy, episodes, seed=seed)
    return stats


def run_eval(
    checkpoint: Path,
    backend: str | None,
    episodes: int,
    num_envs: int,
    device: str | None,
    seed: int,
    video: Path | None,
    wrapper: str | None = None,
) -> None:
    """`wrapper`: evaluate under this task wrapper ("none" for none) instead of the checkpoint's own."""
    policy, ckpt = MLPPolicy.load(checkpoint)
    r = ckpt["recipe"]
    wrapper_kwargs = r.get("wrapper_kwargs") if wrapper is None else {}
    wrapper = r.get("wrapper") if wrapper is None else None if wrapper == "none" else wrapper
    task = build_task(r["task"], r["task_kwargs"], wrapper, wrapper_kwargs)
    env = TaskEnv(task, make_sim(backend or r["backend"], task.scene, num_envs, device), seed=seed)
    policy.to(env.device)
    stats, frames = evaluate(env, policy, episodes, video_env=0 if video else None)
    print("eval", json.dumps({k: round(v, 4) for k, v in stats.items()}))
    if video and frames:
        save_video(frames, video, fps=1 / env.spec.control_dt)
        print(f"saved {video}")
    env.close()


def cmd_eval(args: argparse.Namespace) -> None:
    run_eval(
        Path(args.checkpoint),
        args.backend,
        args.episodes,
        args.num_envs,
        args.device,
        args.seed,
        Path(args.video) if args.video else None,
        args.wrapper,
    )


def main() -> None:
    parser = argparse.ArgumentParser(prog="elbows-learn")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list", help="list recipes").set_defaults(fn=cmd_list)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--backend", default=None, choices=sorted(BACKENDS), help="override the recipe's backend")
    common.add_argument("--device", default=None)
    common.add_argument("--seed", type=int, default=0)

    t = sub.add_parser("train", parents=[common], help="train with a recipe")
    t.add_argument("recipe", choices=sorted(RECIPES))
    t.add_argument("--num-envs", type=int, default=None, help="override the recipe's num_envs")
    t.add_argument("--steps", type=int, default=None, help="override the recipe's total_steps")
    t.add_argument("--out", default=None, help="default: runs/<recipe>-<backend>-s<seed>")
    t.add_argument("--log-every", type=int, default=10)
    t.add_argument(
        "--task-arg", action="append", default=[], metavar="KEY=VALUE", help="task kwarg, e.g. urdf=arm.urdf"
    )
    t.add_argument(
        "--ppo", action="append", default=[], metavar="FIELD=VALUE", help="PPOConfig override, e.g. desired_kl=0.01"
    )
    t.set_defaults(fn=cmd_train)

    e = sub.add_parser("eval", parents=[common], help="evaluate a checkpoint, optionally with video")
    e.add_argument("checkpoint")
    e.add_argument("--num-envs", type=int, default=16)
    e.add_argument("--episodes", type=int, default=32)
    e.add_argument("--video", default=None)
    e.add_argument("--wrapper", default=None, help="evaluate under this task wrapper instead of the checkpoint's")
    e.set_defaults(fn=cmd_eval)

    deploy_sim.add_parser(sub)
    latency.add_parser(sub)

    args = parser.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
