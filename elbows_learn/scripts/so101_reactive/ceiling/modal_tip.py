"""Train and evaluate tip-only PPO teachers at each tip-ceiling actuator level on Modal: the so101-reactive critic
lane's best train.py (commit 12f34e2f, unchanged) on the frozen task's settings with only the tip scenario, then
eval_tip.py on 4096 fresh tip starts. One L4 container per (level, seed), in parallel, detached. Results (eval JSON,
training log, policy) go to --out/<level>-s<seed>/.

    uv run python elbows_learn/scripts/so101_reactive/ceiling/modal_tip.py --levels stock fast3 ideal --seeds 0 1
        [--budget-s 4800] [--out runs/reactive/tip_ceiling]
    uv run python .../modal_tip.py --bundle-only DIR   # write the bundle for a local smoke test
"""

from __future__ import annotations

import argparse
import io
import json
import shutil
import tarfile
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[3]
AR_TASK = REPO_ROOT / "autoresearch" / "tasks" / "so101-reactive"
PACKAGES_DIR = "/opt/packages"
CACHE_VOLUME = "tip-ceiling-cache"


def write_bundle(out: Path) -> None:
    """The task directory shipped to each container: rl/*.py, levels.py, the actuator files and ar_env.py."""
    out.mkdir(parents=True, exist_ok=True)
    for path in [*(HERE / "rl").glob("*.py"), HERE / "levels.py", *HERE.glob("actuators_*.toml")]:
        shutil.copy(path, out / path.name)
    shutil.copy(AR_TASK / "env.py", out / "ar_env.py")


def bundle_bytes() -> bytes:
    with tempfile.TemporaryDirectory() as tmp:
        write_bundle(Path(tmp))
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w:gz") as tar:
            for path in sorted(Path(tmp).iterdir()):
                tar.add(path, arcname=path.name)
        return buf.getvalue()


def dependencies() -> list[str]:
    import tomllib

    return tomllib.loads((AR_TASK / "pyproject.toml").read_text())["project"]["dependencies"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--levels", nargs="+", default=["stock", "fast3", "ideal"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1])
    parser.add_argument("--budget-s", type=int, default=4800)
    parser.add_argument("--episodes", type=int, default=4096)
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "runs" / "reactive" / "tip_ceiling")
    parser.add_argument("--init-log-std", type=float, default=-1.0, help="train.py's initial action log std")
    parser.add_argument("--constraint-rows", type=int, default=0, help="solver rows per world (0: the task's)")
    parser.add_argument("--ready-bias", action="store_true", help="start the actor at the ready pose's action")
    parser.add_argument("--tag", default="", help="suffix for the run directories")
    parser.add_argument("--bundle-only", type=Path)
    args = parser.parse_args()
    if args.bundle_only:
        write_bundle(args.bundle_only)
        return

    import modal

    image = (
        modal.Image.debian_slim(python_version="3.12")
        .pip_install(*dependencies())
        .env({"PYTHONPATH": PACKAGES_DIR})
        .add_local_dir(
            REPO_ROOT / "elbows_sim/src/elbows_sim", f"{PACKAGES_DIR}/elbows_sim", ignore=["**/__pycache__/**"]
        )
    )
    app = modal.App("tip-ceiling")
    volume = modal.Volume.from_name(CACHE_VOLUME, create_if_missing=True)

    @app.function(image=image, gpu="L4", timeout=args.budget_s + 3000, volumes={"/cache": volume}, serialized=True)
    def remote(payload: bytes, level: str, seed: int, budget_s: int, episodes: int, overrides: dict) -> dict:
        import os
        import subprocess

        os.makedirs("/root/task", exist_ok=True)
        with tarfile.open(fileobj=io.BytesIO(payload), mode="r:gz") as tar:
            tar.extractall("/root/task", filter="data")
        env = {
            **os.environ,
            "CEILING_LEVEL": level,
            "AR_SEED": str(seed),
            "AR_TIME_BUDGET": str(budget_s),
            "AR_CACHE_DIR": "/cache",
            "AR_OUT_DIR": "/root/task/artifacts",
            "PYTHONUNBUFFERED": "1",
            **overrides,
        }
        os.makedirs(env["AR_OUT_DIR"], exist_ok=True)
        logs = {}
        for name, cmd in (
            ("train", ["python", "train.py"]),
            ("eval", ["python", "eval_tip.py", "--episodes", str(episodes)]),
        ):
            p = subprocess.run(
                cmd, cwd="/root/task", env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=False
            )
            logs[name] = p.stdout
            if p.returncode != 0:
                volume.commit()
                return {"status": f"{name} exited {p.returncode}", "logs": logs}
        volume.commit()
        result = next(line for line in logs["eval"].splitlines() if line.startswith("RESULT "))
        with open(os.path.join(env["AR_OUT_DIR"], "policy.pt"), "rb") as f:
            policy = f.read()
        return {"status": "ok", "logs": logs, "result": json.loads(result[len("RESULT ") :]), "policy": policy}

    payload = bundle_bytes()
    overrides = {
        "CEILING_INIT_LOG_STD": str(args.init_log_std),
        "CEILING_CONSTRAINT_ROWS": str(args.constraint_rows),
        "CEILING_READY_BIAS": "1" if args.ready_bias else "0",
    }
    jobs = [(level, seed) for level in args.levels for seed in args.seeds]
    with app.run(detach=True):
        calls = {job: remote.spawn(payload, job[0], job[1], args.budget_s, args.episodes, overrides) for job in jobs}
        print(f"spawned {len(calls)} runs: {jobs}", flush=True)
        for (level, seed), call in calls.items():
            out = wait_for(call)
            run_dir = args.out / f"{level}{args.tag}-s{seed}"
            run_dir.mkdir(parents=True, exist_ok=True)
            for name, text in out["logs"].items():
                (run_dir / f"{name}.log").write_text(text)
            if out["status"] != "ok":
                print(f"{level} seed {seed}: {out['status']} (logs in {run_dir})", flush=True)
                continue
            (run_dir / "policy.pt").write_bytes(out["policy"])
            (run_dir / "result.json").write_text(json.dumps(out["result"], indent=1))
            everyone = out["result"]["policy"]["all"]
            print(
                f"{level} seed {seed}: tip success {everyone['success']:.1f}% fell {everyone['fell']:.1f}%", flush=True
            )


def wait_for(call) -> dict:
    """The call's result, polling through dropped connections."""
    import time

    import modal

    while True:
        try:
            return call.get(timeout=60)
        except modal.exception.FunctionTimeoutError:
            raise
        except (TimeoutError, modal.exception.TimeoutError):
            continue
        except (ConnectionError, OSError, modal.exception.ConnectionError):
            time.sleep(30)


if __name__ == "__main__":
    main()
