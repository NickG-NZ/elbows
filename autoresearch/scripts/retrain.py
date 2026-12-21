"""Retrain one seed of an autoresearch run on Modal and download its policy, since `ar run` keeps only scores.

    uv run python scripts/retrain.py <task> <commit> <out_dir> [--seed 0] [--budget-s 2400]

Takes the task directory as it was at `commit` (a lane's kept run, from the ledger), trains and evaluates it in one L4
container as the harness does, and writes `<out_dir>/policy.pt` (plus `train.log`). The run uses the task's Modal
cache volume but no held-out salt, so it prints only the visible evaluation.
"""

from __future__ import annotations

import argparse
import io
import subprocess
import tarfile
from pathlib import Path

import modal
from autoresearch.task import REPO_ROOT, Task

PACKAGES_DIR = "/opt/packages"
CACHE_VOLUME = "autoresearch-cache"


def task_archive(task_name: str, commit: str, *, overlay_frozen: list[str] = ()) -> bytes:
    """The task directory at `commit`, as a gzipped tar rooted at the task directory."""
    archive = subprocess.run(
        ["git", "archive", "--format=tar", f"{commit}:autoresearch/tasks/{task_name}"],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
    ).stdout
    task_dir = REPO_ROOT / "autoresearch" / "tasks" / task_name
    overrides = set(overlay_frozen)
    buffer = io.BytesIO()
    with tarfile.open(fileobj=io.BytesIO(archive)) as source, tarfile.open(fileobj=buffer, mode="w:gz") as target:
        for member in source.getmembers():
            if member.name in overrides:
                continue
            target.addfile(member, source.extractfile(member) if member.isfile() else None)
        for rel in sorted(overrides):
            path = task_dir / rel
            if path.is_file():
                target.add(path, arcname=rel)
    return buffer.getvalue()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("task")
    parser.add_argument("commit")
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--budget-s", type=int, default=2400)
    parser.add_argument(
        "--use-current-eval",
        action="store_true",
        help="overlay current working tree's frozen files (e.g. eval.py/env.py) when retraining older commits",
    )
    args = parser.parse_args()

    task = Task.load(args.task)
    image = (
        modal.Image.debian_slim(python_version=task.compute.python)
        .pip_install(*task.dependencies())
        .env({"PYTHONPATH": PACKAGES_DIR})
    )
    for package in task.compute.packages:
        name = package.rstrip("/").split("/")[-1]
        image = image.add_local_dir(REPO_ROOT / package, f"{PACKAGES_DIR}/{name}", ignore=["**/__pycache__/**"])
    app = modal.App(f"autoresearch-retrain-{task.name}")
    volume = modal.Volume.from_name(CACHE_VOLUME, create_if_missing=True)

    @app.function(
        image=image, gpu=task.compute.gpu, timeout=args.budget_s + 1800, volumes={"/cache": volume}, serialized=True
    )
    def train(
        payload: bytes, train_cmd: str, eval_cmd: str, seed: int, budget_s: int
    ) -> tuple[bytes, bytes | None, str]:
        import os

        os.makedirs("/root/task/artifacts", exist_ok=True)
        with tarfile.open(fileobj=io.BytesIO(payload), mode="r:gz") as tar:
            tar.extractall("/root/task", filter="data")
        env = {
            **os.environ,
            "AR_SEED": str(seed),
            "AR_TIME_BUDGET": str(budget_s),
            "AR_CACHE_DIR": "/cache",
            "AR_OUT_DIR": "/root/task/artifacts",
            "PYTHONUNBUFFERED": "1",
        }
        log = ""
        for cmd in (train_cmd, eval_cmd):
            step = subprocess.run(
                ["bash", "-c", cmd], check=False, cwd="/root/task", env=env, capture_output=True, text=True
            )
            log += step.stdout + step.stderr
            if step.returncode:
                raise RuntimeError(f"{cmd} failed:\n{log[-4000:]}")
        volume.commit()
        examples_path = Path("/root/task/artifacts/examples.json")
        examples = examples_path.read_bytes() if examples_path.is_file() else None
        return Path("/root/task/artifacts/policy.pt").read_bytes(), examples, log

    overlay = task.frozen if args.use_current_eval else ()
    payload = task_archive(args.task, args.commit, overlay_frozen=overlay)
    with modal.enable_output(), app.run(detach=True):
        policy, examples, log = train.remote(payload, task.train_cmd, task.eval_cmd, args.seed, args.budget_s)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "policy.pt").write_bytes(policy)
    if examples is not None:
        (args.out_dir / "examples.json").write_bytes(examples)
    (args.out_dir / "train.log").write_text(log)
    print(log[-2000:])
    print(f"wrote {args.out_dir / 'policy.pt'}")
    if examples is not None:
        print(f"wrote {args.out_dir / 'examples.json'}")


if __name__ == "__main__":
    main()
