"""Benchmark batched rollouts or run PPO on a Modal L4.

    uv run modal run elbows_learn/scripts/mjwarp_modal.py --recipe reach_ppo --num-envs 4096
    uv run modal run elbows_learn/scripts/mjwarp_modal.py --recipe reach_ppo --num-envs 4096 --train \
        --name reach-4k --train-args "--ppo desired_kl=0.01 --ppo max_minutes=30"

Training writes to the elbows-rl-runs volume, under --name if given. `--train-args` passes more `elbows-learn train`
options. Warp's compiled kernels persist on the elbows-warp-cache volume, so later containers skip the ~4 min compile;
each run copies them to local disk first, since Warp crashed compiling into the volume's network filesystem.
The default benchmark never updates a policy.
"""

import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path
from uuid import uuid4

import modal

ROOT = Path(__file__).resolve().parent.parent.parent
LOCAL_CACHE = "/tmp/warp-cache"
app = modal.App("elbows-mjwarp")
runs = modal.Volume.from_name("elbows-rl-runs", create_if_missing=True)
kernel_cache = modal.Volume.from_name("elbows-warp-cache", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libosmesa6", "libgl1")
    .uv_pip_install(
        "torch==2.15.0",
        "mujoco==4.0.1",
        "mujoco-warp==4.0.1",
        "warp-lang==1.20.1",
        "numpy==2.2.6",
        "jaxtyping",
        "matplotlib",
        "imageio[ffmpeg]",
    )
    .env(
        {
            "PYTHONPATH": "/opt/elbows",
            "MUJOCO_GL": "osmesa",
            "PYOPENGL_PLATFORM": "osmesa",
            "WARP_CACHE_PATH": LOCAL_CACHE,
        }
    )
    .add_local_dir(ROOT / "elbows_sim/src/elbows_sim", "/opt/elbows/elbows_sim", ignore=["**/__pycache__/**"])
    .add_local_dir(ROOT / "elbows_learn/src/elbows_learn", "/opt/elbows/elbows_learn", ignore=["**/__pycache__/**"])
)


@app.function(image=image, gpu="L4", timeout=3600 * 4, volumes={"/runs": runs, "/cache": kernel_cache})
def run(recipe: str, num_envs: int, seed: int, train: bool, steps: int, name: str, train_args: list[str]) -> None:
    if train:
        out = f"/runs/{name or f'{recipe}-mjwarp-s{seed}-{uuid4().hex[:8]}'}"
        print(f"Saving to {out}", flush=True)
        args = [sys.executable, "-X", "faulthandler", "-m", "elbows_learn.cli", "train", recipe]
        args += ["--backend", "mjwarp", "--device", "cuda"]
        args += ["--num-envs", str(num_envs), "--seed", str(seed), "--out", out, *train_args]
        if steps:
            args += ["--steps", str(steps)]
        if Path("/cache/kernels").exists():
            shutil.copytree("/cache/kernels", LOCAL_CACHE, dirs_exist_ok=True)
        try:
            subprocess.run(args, check=True)
        finally:
            runs.commit()
            shutil.copytree(LOCAL_CACHE, "/cache/kernels", dirs_exist_ok=True)
            kernel_cache.commit()
        return

    import torch
    from elbows_learn.rl.recipes import RECIPES

    from elbows_sim import TASKS, TaskEnv, make_sim

    torch.manual_seed(seed)
    config = RECIPES[recipe]
    task = TASKS[config.task](**config.task_kwargs)
    env = TaskEnv(task, make_sim("mjwarp", task.scene, num_envs, "cuda"), seed=seed)
    try:
        env.reset()
        action = torch.empty(num_envs, env.spec.action_dim, device=env.device)
        for _ in range(5):
            env.step(action.uniform_(-1, 1))
        torch.cuda.synchronize()
        start = time.perf_counter()
        count = steps or 256
        finite = torch.tensor(True, device=env.device)
        for _ in range(count):
            result = env.step(action.uniform_(-1, 1))
            finite &= result.reward.isfinite().all() & result.obs["policy"].isfinite().all()
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        if not finite.item():
            raise ValueError("nonfinite observation or reward")
        rate = count * num_envs / elapsed
        print(f"{recipe}, {num_envs} worlds on {torch.cuda.get_device_name()}: {rate:,.0f} env steps/s")
    finally:
        env.close()


@app.local_entrypoint()
def main(
    recipe: str = "reach_ppo",
    num_envs: int = 4096,
    seed: int = 0,
    train: bool = False,
    steps: int = 0,
    name: str = "",
    train_args: str = "",
):
    """Steps counts control ticks in a benchmark and total environment transitions for PPO."""
    if num_envs < 1 or steps < 0:
        raise ValueError("num_envs must be positive and steps nonnegative")
    run.remote(recipe, num_envs, seed, train, steps, name, shlex.split(train_args))
