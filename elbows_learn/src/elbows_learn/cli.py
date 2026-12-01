"""`elbows-learn` command line: list / train <recipe> / eval <checkpoint> / deploy-sim <run> (see `deploy`)."""

from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path

import torch
from elbows_sim.backends import BACKENDS
from elbows_sim.evaluate import evaluate, save_video

from elbows_sim import make

from .deploy import sim as deploy_sim
from .recipes import RECIPES, Recipe
from .rl import MLPPolicy, train


def resolve(args: argparse.Namespace) -> Recipe:
    """The named recipe with any command-line overrides applied."""
    recipe = RECIPES[args.recipe]
    overrides = {"backend": args.backend, "num_envs": args.num_envs}
    overrides = {key: value for key, value in overrides.items() if value is not None}
    ppo = dataclasses.replace(recipe.ppo, total_steps=args.steps) if args.steps else recipe.ppo
    task_kwargs = {**recipe.task_kwargs, **dict(parse_task_arg(kv) for kv in args.task_arg)}
    return dataclasses.replace(recipe, ppo=ppo, task_kwargs=task_kwargs, **overrides)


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
    r = resolve(args)
    out = Path(args.out or f"runs/{r.name}-{r.backend}-s{args.seed}")
    out.mkdir(parents=True, exist_ok=True)
    (out / "recipe.json").write_text(json.dumps(r.to_dict(), indent=2))
    torch.manual_seed(args.seed)
    env = make(r.task, backend=r.backend, num_envs=r.num_envs, device=args.device, seed=args.seed, **r.task_kwargs)
    log_f = (out / "train.jsonl").open("w")

    def log(row: dict) -> None:
        log_f.write(json.dumps(row) + "\n")
        log_f.flush()
        if row["iter"] % args.log_every == 0:
            print(" ".join(f"{k}={v}" for k, v in row.items()), flush=True)

    policy = train(env, r.ppo, log)
    env.close()
    policy.save(out / "policy.pt", recipe=r.to_dict())
    print(f"saved {out / 'policy.pt'}")
    if r.eval_episodes:
        run_eval(
            out / "policy.pt",
            backend=r.backend,
            episodes=r.eval_episodes,
            num_envs=min(r.num_envs, r.eval_episodes),
            device=args.device,
            seed=args.seed,
            video=out / "eval.mp4",
        )


def run_eval(
    checkpoint: Path,
    backend: str | None,
    episodes: int,
    num_envs: int,
    device: str | None,
    seed: int,
    video: Path | None,
) -> None:
    policy, ckpt = MLPPolicy.load(checkpoint)
    r = ckpt["recipe"]
    env = make(
        r["task"], backend=backend or r["backend"], num_envs=num_envs, device=device, seed=seed, **r["task_kwargs"]
    )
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
    t.set_defaults(fn=cmd_train)

    e = sub.add_parser("eval", parents=[common], help="evaluate a checkpoint, optionally with video")
    e.add_argument("checkpoint")
    e.add_argument("--num-envs", type=int, default=16)
    e.add_argument("--episodes", type=int, default=32)
    e.add_argument("--video", default=None)
    e.set_defaults(fn=cmd_eval)

    deploy_sim.add_parser(sub)

    args = parser.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
