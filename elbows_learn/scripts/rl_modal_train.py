"""Train an RL recipe on Modal CPU containers, one per seed, and download the runs as they finish.

    uv run modal run elbows_learn/scripts/rl_modal_train.py --recipe so101_catch_roll_ppo_v7 --seeds 0,1,2

Each seed lands in runs/<recipe>-s<seed>/ with its log in runs/<recipe>-s<seed>.log, as local training writes them.
`--train-args` passes extra `elbows-learn train` options (e.g. "--steps 60000 --num-envs 32"). The runs also stay on
the `elbows-rl-runs` volume. Modal's cores step MuJoCo at about half an M-series Mac's speed, and threading the
stepping (ELBOWS_SIM_THREADS) made it slower there (3.4k env steps/s on 1 thread, 2.6k on 4), so containers use one.
"""

import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import modal

REPO = Path(__file__).resolve().parent.parent.parent  # the repo locally; unused in the container
RUNS = Path("/runs")

app = modal.App("elbows-rl-train")
runs_volume = modal.Volume.from_name("elbows-rl-runs", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libosmesa6", "libgl1")  # offscreen rendering for the run's eval video
    .uv_pip_install("torch==2.15.0", extra_options="--index-url https://download.pytorch.org/whl/cpu")
    .uv_pip_install(
        "mujoco==4.0.1", "numpy==2.2.6", "jaxtyping==0.3.11", "matplotlib==3.11.2", "imageio[ffmpeg]==2.38.1"
    )
    .env({"MUJOCO_GL": "osmesa", "PYOPENGL_PLATFORM": "osmesa", "PYTHONPATH": "/opt/elbows", "ELBOWS_SIM_THREADS": "1"})
    .add_local_dir(REPO / "elbows_sim/src/elbows_sim", "/opt/elbows/elbows_sim", ignore=["**/__pycache__/**"])
    .add_local_dir(REPO / "elbows_learn/src/elbows_learn", "/opt/elbows/elbows_learn", ignore=["**/__pycache__/**"])
)


@app.function(image=image, volumes={str(RUNS): runs_volume}, cpu=4.0, memory=8192, timeout=8 * 3600)
def train(recipe: str, seed: int, train_args: list[str]) -> tuple[int, int, str]:
    """Train one seed into the volume; returns the seed, the exit code and the end of the log."""
    name = f"{recipe}-s{seed}"
    run_dir = RUNS / name
    log_path = RUNS / f"{name}.log"
    shutil.rmtree(run_dir, ignore_errors=True)
    command = [sys.executable, "-m", "elbows_learn.cli", "train", recipe, "--seed", str(seed), "--out", str(run_dir)]
    with log_path.open("w") as log_file:
        arguments = [*command, "--log-every", "50", *train_args]
        result = subprocess.run(arguments, check=False, stdout=log_file, stderr=subprocess.STDOUT)
    runs_volume.commit()
    log_tail = "\n".join(log_path.read_text().splitlines()[-3:])
    return seed, result.returncode, log_tail


def download(name: str, destination: Path) -> None:
    """Copy runs/<name>/ and runs/<name>.log from the volume into `destination`."""
    paths = [
        entry.path
        for entry in runs_volume.listdir(name, recursive=True)
        if entry.type == modal.volume.FileEntryType.FILE
    ]
    for path in [*paths, f"{name}.log"]:
        local_path = destination / path
        local_path.parent.mkdir(parents=True, exist_ok=True)
        with local_path.open("wb") as local_file:
            for chunk in runs_volume.read_file(path):
                local_file.write(chunk)


@app.local_entrypoint()
def main(recipe: str, seeds: str = "0,1,2", train_args: str = "", out: str = "runs") -> None:
    seed_list = [int(seed) for seed in seeds.split(",")]
    extra_args = shlex.split(train_args)
    jobs = [(recipe, seed, extra_args) for seed in seed_list]
    failed = []
    for seed, returncode, log_tail in train.starmap(jobs, order_outputs=False):
        name = f"{recipe}-s{seed}"
        print(f"{name}: exit {returncode}\n{log_tail}", flush=True)
        download(name, Path(out))
        print(f"{name}: downloaded to {Path(out) / name}", flush=True)
        if returncode != 0:
            failed.append(name)
    if failed:
        raise SystemExit(f"failed: {', '.join(failed)}")
