"""Profile FastWAM training with a frozen video expert on the LEGO pickup recordings.

Run with modal run elbows_learn/scripts/fastwam_so101/modal_app.py --output runs/fastwam-lego-profile.

The LEGO set is too small for a meaningful FastWAM policy; this run only measures training throughput and
memory on one H100 (stage 1, option 1 in .notes/research/wam-post-training.md).
"""

import json
import os
import re
import subprocess
import threading
from pathlib import Path

import modal

DATASET = "sandhyavs/lego-pickup-clean-100"
DATASET_REVISION = "064c9e2bcf9e5730aa919d724710a00cfd0e165d"  # Tagged v2.1 upstream.
TASK_TEST_EPISODES = (3, 27, 59, 91)  # Same held-out split as the latent video-action experiments.
TASK_VALIDATION_EPISODES = (4, 18, 29, 42, 54, 67, 81, 96)
TRAIN_EPISODES = [episode for episode in range(102) if episode not in (*TASK_TEST_EPISODES, *TASK_VALIDATION_EPISODES)]
DATASET_ROOT = "/data/lego-pickup-clean-100"
HF_HOME = "/weights/hf"
# Only the files LeRobot's FastWAM loader reads (lerobot/policies/fastwam/wan/components.py in 0.7.0).
WEIGHT_FILES = {
    "lerobot/fastwam_base": None,
    "Wan-AI/Wan2.2-TI2V-5B": ["diffusion_pytorch_model*.safetensors", "*.json"],
    "Wan-AI/Wan2.2-TI2V-5B-Diffusers": ["vae/*", "text_encoder/*", "model_index.json"],
    "google/umt5-xxl": ["*.json", "*.model", "*.txt"],
}

app = modal.App("elbows-fastwam-so101")
data_volume = modal.Volume.from_name("elbows-fastwam-data", create_if_missing=True)
weights_volume = modal.Volume.from_name("elbows-fastwam-weights", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("ffmpeg", "git")
    .uv_pip_install("lerobot[fastwam,dataset]==0.7.0")
    .env({"HF_HOME": HF_HOME})
)
runs_volume = modal.Volume.from_name("elbows-fastwam-runs", create_if_missing=True)


@app.function(image=image, volumes={"/data": data_volume}, cpu=8, memory=32768, timeout=3600)
def convert_dataset() -> None:
    """Download the pinned v2.1 recording and convert it to LeRobot v3.0 on the volume (never pushed)."""
    from huggingface_hub import snapshot_download
    from lerobot.scripts.convert_dataset_v21_to_v30 import convert_dataset as convert_to_v30

    data_volume.reload()
    root = Path(DATASET_ROOT)
    if (root / "meta/info.json").exists() and json.loads((root / "meta/info.json").read_text())[
        "codebase_version"
    ] == "v3.0":
        print(f"{root} is already converted")
        return
    snapshot_download(DATASET, repo_type="dataset", revision=DATASET_REVISION, local_dir=root)
    convert_to_v30(repo_id=DATASET, root=root, push_to_hub=False)
    data_volume.commit()


@app.function(image=image, volumes={"/weights": weights_volume}, cpu=4, memory=16384, timeout=3 * 3600)
def download_weights() -> None:
    """Fill the Hugging Face cache on a CPU container so the GPU never waits on downloads."""
    from huggingface_hub import snapshot_download

    weights_volume.reload()
    for repo, patterns in WEIGHT_FILES.items():
        path = snapshot_download(repo, allow_patterns=patterns)
        print(f"{repo}: {path}")
        weights_volume.commit()


@app.function(
    image=image,
    gpu="H100",
    cpu=8,
    memory=131072,
    volumes={"/data": data_volume, "/weights": weights_volume, "/runs": runs_volume},
    timeout=40 * 60,
    retries=0,
    max_containers=1,
)
def profile_frozen_video(run_name: str, steps: int, batch_size: int) -> dict:
    """Train briefly with the video expert frozen and the video loss off; return timing and memory."""
    data_volume.reload()
    weights_volume.reload()
    output_dir = Path("/runs") / run_name
    episodes = json.dumps(TRAIN_EPISODES)
    command = [
        "lerobot-train",
        f"--dataset.repo_id={DATASET}",
        f"--dataset.root={DATASET_ROOT}",
        f"--dataset.episodes={episodes}",
        "--policy.type=fastwam",
        "--policy.action_dim=6",
        "--policy.proprio_dim=6",
        "--policy.image_size=[224,448]",
        "--policy.freeze_video_expert=true",
        '--policy.loss={"lambda_video": 0.0, "lambda_action": 1.0}',
        "--policy.device=cuda",
        "--policy.push_to_hub=false",
        f"--batch_size={batch_size}",
        f"--steps={steps}",
        "--log_freq=5",
        "--save_checkpoint=false",
        "--eval_freq=0",
        "--num_workers=8",
        "--wandb.enable=false",
        f"--output_dir={output_dir}",
        f"--job_name={run_name}",
    ]
    print(" ".join(command), flush=True)
    # Offline: every weight and the dataset must already be on the volumes, so the GPU never idles on downloads.
    process = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        env={**os.environ, "HF_HUB_OFFLINE": "1"},
    )
    peak_memory = {"used_mib": 0, "total_mib": 0}
    sampler = threading.Thread(target=sample_peak_gpu_memory, args=(process, peak_memory), daemon=True)
    sampler.start()
    log_lines = []
    for line in process.stdout:
        print(line, end="", flush=True)
        log_lines.append(line)
    process.wait()
    sampler.join(timeout=5)
    return {"returncode": process.returncode, "log": "".join(log_lines[-400:]), "peak_gpu_memory": peak_memory}


def sample_peak_gpu_memory(process: subprocess.Popen, peak_memory: dict) -> None:
    """Poll nvidia-smi every two seconds while training runs and keep the highest reading."""
    while process.poll() is None:
        query = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
            check=False,
            capture_output=True,
            text=True,
        )
        fields = query.stdout.strip().split(",")
        if len(fields) == 2:
            peak_memory["used_mib"] = max(peak_memory["used_mib"], int(fields[0]))
            peak_memory["total_mib"] = int(fields[1])
        threading.Event().wait(2)


def summarize_step_timings(log: str) -> dict:
    """Average LeRobot's per-log-window update and data times, skipping the first (warm-up) window."""
    update_seconds = [float(value) for value in re.findall(r"updt_s:([0-9.]+)", log)]
    data_seconds = [float(value) for value in re.findall(r"data_s:([0-9.]+)", log)]
    steady_update = update_seconds[1:] or update_seconds
    steady_data = data_seconds[1:] or data_seconds
    return {
        "logged_windows": len(update_seconds),
        "mean_update_seconds": sum(steady_update) / len(steady_update) if steady_update else None,
        "mean_data_seconds": sum(steady_data) / len(steady_data) if steady_data else None,
    }


@app.local_entrypoint()
def main(output: str = "runs/fastwam-lego-profile", steps: int = 60, batch_size: int = 8):
    destination = Path(output)
    if destination.exists():
        raise FileExistsError(f"Choose a new output directory: {destination}")
    convert_dataset.remote()
    download_weights.remote()
    result = profile_frozen_video.remote(destination.name, steps, batch_size)
    timings = summarize_step_timings(result["log"])
    if timings["mean_update_seconds"]:
        step_seconds = timings["mean_update_seconds"] + (timings["mean_data_seconds"] or 0.0)
        timings["samples_per_second"] = batch_size / step_seconds
    summary = {
        "steps": steps,
        "batch_size": batch_size,
        "returncode": result["returncode"],
        "peak_gpu_memory": result["peak_gpu_memory"],
        **timings,
    }
    destination.mkdir(parents=True)
    (destination / "train.log").write_text(result["log"])
    (destination / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
