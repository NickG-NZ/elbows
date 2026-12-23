"""Launch a standalone `catch_righting` training + eval prototype run on Modal (1x L4 GPU) and download
`policy.pt`, `examples.json`, `eval.json`, and `train.log` to `runs/catch_righting/<tag>/`.

Reuses the `autoresearch-cache` Modal volume so MuJoCo Warp kernels for `righting_tabletop.xml` load from cache.

    uv run python elbows_learn/scripts/so101_reactive/catch_righting/modal_run.py \
        --warm-start runs/righting/afcae951/policy.pt --budget-s 1800 --out runs/catch_righting/v1-warm-s0
"""

from __future__ import annotations

import argparse
import io
import json
import tarfile
import tomllib
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[3]
RIGHTING_TASK = REPO_ROOT / "autoresearch" / "tasks" / "so101-righting"
PACKAGES_DIR = "/opt/packages"
CACHE_VOLUME = "autoresearch-cache"


def _dependencies() -> list[str]:
    return tomllib.loads((RIGHTING_TASK / "pyproject.toml").read_text())["project"]["dependencies"]


def _bundle(warm_start: Path | None) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for name in ("task.py", "train.py", "eval_and_examples.py"):
            tar.add(HERE / name, arcname=name)
        tar.add(RIGHTING_TASK / "righting_tabletop.xml", arcname="righting_tabletop.xml")
        if warm_start is not None:
            if not warm_start.is_file():
                raise FileNotFoundError(f"warm-start checkpoint not found: {warm_start}")
            tar.add(warm_start, arcname="warm_start.pt")
    return buf.getvalue()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--budget-s", type=int, default=1800)
    parser.add_argument("--episodes", type=int, default=2048)
    parser.add_argument("--warm-start", type=Path, default=REPO_ROOT / "runs" / "righting" / "afcae951" / "policy.pt")
    parser.add_argument("--scratch", action="store_true", help="train from scratch without warm-starting")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "runs" / "catch_righting" / "v1-warm-s0")
    args = parser.parse_args()

    import modal

    warm_path = None if args.scratch else args.warm_start
    payload = _bundle(warm_path)

    image = (
        modal.Image.debian_slim(python_version="3.12")
        .pip_install(*_dependencies())
        .env({"PYTHONPATH": PACKAGES_DIR})
        .add_local_dir(
            REPO_ROOT / "elbows_sim/src/elbows_sim", f"{PACKAGES_DIR}/elbows_sim", ignore=["**/__pycache__/**"]
        )
    )
    app = modal.App("so101-catch-righting")
    volume = modal.Volume.from_name(CACHE_VOLUME, create_if_missing=True)

    @app.function(image=image, gpu="L4", timeout=args.budget_s + 1800, volumes={"/cache": volume}, serialized=True)
    def run_remote(payload: bytes, seed: int, budget_s: int, episodes: int) -> dict:
        import os
        import subprocess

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
        for cmd in (
            ["python", "train.py", "--seed", str(seed), "--budget-s", str(budget_s)],
            ["python", "eval_and_examples.py", "--episodes", str(episodes)],
        ):
            p = subprocess.run(
                cmd, check=False, cwd="/root/task", env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
            )
            log += p.stdout
            if p.returncode != 0:
                volume.commit()
                raise RuntimeError(f"{cmd} failed (exit {p.returncode}):\n{log[-4000:]}")
        volume.commit()
        result_line = next(line for line in reversed(log.splitlines()) if line.startswith("RESULT "))
        metrics = json.loads(result_line[len("RESULT ") :])
        policy = Path("/root/task/artifacts/policy.pt").read_bytes()
        examples_path = Path("/root/task/artifacts/examples.json")
        examples = examples_path.read_bytes() if examples_path.is_file() else None
        return {"metrics": metrics, "policy": policy, "examples": examples, "log": log}

    with modal.enable_output(), app.run(detach=True):
        out = run_remote.remote(payload, args.seed, args.budget_s, args.episodes)

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "policy.pt").write_bytes(out["policy"])
    if out["examples"] is not None:
        (args.out / "examples.json").write_bytes(out["examples"])
    (args.out / "eval.json").write_text(json.dumps(out["metrics"], indent=2) + "\n")
    (args.out / "train.log").write_text(out["log"])
    print(out["log"][-2500:])
    print(f"\nwrote {args.out / 'policy.pt'} and {args.out / 'examples.json'}")


if __name__ == "__main__":
    main()
