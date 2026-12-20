"""Train and evaluate the YAM tip teachers on Modal (one L4 container per actuator set and seed, in parallel).

Each container runs `run/train.py` for the budget, then `run/eval.py` (the trained policy, and with seed 0 the held
arm too), and writes the log, metrics, policy and per-episode records to the `autoresearch-cache` volume under
ceiling-yam/<tag>/<actuators>-s<seed>/, and returns them; this script saves them under runs/ceiling/yam/<tag>/.

    uv run python elbows_learn/scripts/so101_reactive/ceiling/yam/launch.py --tag v1 --budget 4800 --seeds 2
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[4] if modal.is_local() else HERE  # the container imports this file from /root
OUT = REPO / "runs" / "ceiling" / "yam"
DEPENDENCIES = [
    "torch==2.15.0",
    "numpy==2.2.6",
    "jaxtyping==0.3.11",
    "mujoco==4.0.1",
    "mujoco-warp==4.0.1",
    "warp-lang==1.20.1",
]
PACKAGES = "/opt/packages"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(*DEPENDENCIES)
    .env({"PYTHONPATH": PACKAGES})
    .add_local_dir(REPO / "elbows_sim" / "src" / "elbows_sim", f"{PACKAGES}/elbows_sim", ignore=["**/__pycache__/**"])
    .add_local_dir(HERE / "yam_tip", f"{PACKAGES}/yam_tip", ignore=["**/__pycache__/**"])
    .add_local_dir(HERE / "run", "/root/run", ignore=["**/__pycache__/**", "artifacts/**"])
)
app = modal.App("ceiling-yam")


def checkpoint_names(budget_s: int, checkpoint_min: float) -> list[str]:
    """eval.py's names for the checkpoints train.py saves before the budget ends."""
    if not checkpoint_min:
        return []
    count = int((budget_s / 60 - 1e-6) // checkpoint_min)
    return [f"trained_t{round(checkpoint_min * (i + 1)):03d}" for i in range(count)]


volume = modal.Volume.from_name("autoresearch-cache", create_if_missing=True)


@app.function(image=image, gpu="L4", timeout=6 * 3600, volumes={"/cache": volume})
def run(
    tag: str,
    actuators: str,
    seed: int,
    budget_s: int,
    eval_episodes: int,
    held: bool,
    still_arm: bool,
    init_at_ready: bool,
    init_log_std: float,
    checkpoint_min: float,
    ready_x: float,
) -> dict:
    import os
    import re
    import subprocess

    out = f"/cache/ceiling-yam/{tag}/{actuators}-s{seed}"
    os.makedirs(out, exist_ok=True)
    env = {
        **os.environ,
        "AR_SEED": str(seed),
        "AR_TIME_BUDGET": str(budget_s),
        "AR_CACHE_DIR": "/cache",
        "AR_OUT_DIR": out,
        "YAM_ACTUATORS": actuators,
        "EVAL_EPISODES": str(eval_episodes),
        "EVAL_POLICY": ",".join(["trained", *checkpoint_names(budget_s, checkpoint_min), *(["held"] if held else [])]),
        "YAM_CHECKPOINT_MIN": str(checkpoint_min),
        "YAM_READY_X": str(ready_x),
        "PYTHONUNBUFFERED": "1",
        "YAM_TRAIN_STILL_ARM": "1" if still_arm else "0",
        "YAM_INIT_AT_READY": "1" if init_at_ready else "0",
        "YAM_INIT_LOG_STD": str(init_log_std),
    }
    log = ""
    status = "ok"
    for step in ("train.py", "eval.py"):
        result = subprocess.run(
            ["python", step],
            check=False,
            cwd="/root/run",
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        log += f"===== {step}\n{result.stdout}"
        if result.returncode != 0:
            status = f"{step} exited {result.returncode}"
            break
    metrics = {k: float(v) for k, v in re.findall(r"^METRIC (\S+)=(\S+)$", log, re.MULTILINE)}
    with open(f"{out}/run.log", "w") as f:
        f.write(log)
    with open(f"{out}/metrics.json", "w") as f:
        json.dump({"status": status, **metrics}, f, indent=1)
    volume.commit()
    files = {}
    for name in os.listdir(out):
        if name.endswith((".pt", ".npz")):
            with open(f"{out}/{name}", "rb") as f:
                files[name] = f.read()
    return {"status": status, "metrics": metrics, "log": log, "files": files}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", required=True)
    parser.add_argument("--actuators", default="real,ideal")
    parser.add_argument("--seeds", type=int, default=2)
    parser.add_argument("--budget", type=int, default=4800)
    parser.add_argument("--eval-episodes", type=int, default=4096)
    parser.add_argument("--checkpoint-min", type=float, default=0, help="save and evaluate a checkpoint this often")
    parser.add_argument("--ready-x", type=float, default=0.2258, help="the ready gripper's distance out (yam_tip)")
    parser.add_argument("--init-log-std", type=float, default=-1.0, help="the actor's initial log action std")
    parser.add_argument("--init-at-ready", action="store_true", help="start the actor's mean at the ready pose")
    parser.add_argument(
        "--no-train-still-arm", action="store_true", help="train without the rest reward's arm-stillness gate"
    )
    args = parser.parse_args()
    with modal.enable_output(), app.run(detach=True):
        calls = {
            (actuators, seed): run.spawn(
                args.tag,
                actuators,
                seed,
                args.budget,
                args.eval_episodes,
                seed == 0,
                not args.no_train_still_arm,
                args.init_at_ready,
                args.init_log_std,
                args.checkpoint_min,
                args.ready_x,
            )
            for actuators in args.actuators.split(",")
            for seed in range(args.seeds)
        }
        for (actuators, seed), call in calls.items():
            while True:
                try:
                    result = call.get(timeout=60)
                    break
                except (TimeoutError, modal.exception.TimeoutError):
                    continue
                except (ConnectionError, OSError, modal.exception.ConnectionError):
                    time.sleep(30)
            run_dir = OUT / args.tag / f"{actuators}-s{seed}"
            run_dir.mkdir(parents=True, exist_ok=True)
            (run_dir / "run.log").write_text(result["log"])
            (run_dir / "metrics.json").write_text(
                json.dumps({"status": result["status"], **result["metrics"]}, indent=1)
            )
            for name, data in result["files"].items():
                (run_dir / name).write_bytes(data)
            print(f"{actuators} seed {seed}: {result['status']} {json.dumps(result['metrics'])}", flush=True)


if __name__ == "__main__":
    main()
