"""Train FastWAM with a frozen video expert on the LEGO pickup recordings, and score it in MuJoCo.

Profile LeRobot's own trainer (both cameras):
modal run elbows_learn/scripts/fastwam_so101/modal_app.py --output runs/fastwam-lego-profile
Train from cached side-camera latents (encodes once, keeps the cache on the data volume), select the checkpoint
on validation episodes and score it on test episodes:
modal run elbows_learn/scripts/fastwam_so101/modal_app.py::cached --output runs/fastwam-lego-side --epochs 10
Run that checkpoint in the MuJoCo LEGO scene (needs the local hardware/setups/so101 calibration):
modal run elbows_learn/scripts/fastwam_so101/modal_app.py::rollout --run fastwam-lego-side --output runs/fastwam-lego-side-sim

The LEGO set is too small for a meaningful FastWAM policy; these runs test the pipeline (stage 1, option 1 in
.notes/research/wam-post-training.md).
"""

import hashlib
import json
import os
import re
import subprocess
import tempfile
import threading
import tomllib
from pathlib import Path

import modal

DATASET = "sandhyavs/lego-pickup-clean-100"
DATASET_REVISION = "064c9e2bcf9e5730aa919d724710a00cfd0e165d"  # Tagged v2.1 upstream.
TASK_TEST_EPISODES = (3, 27, 59, 91)  # Same held-out split as the latent video-action experiments.
TASK_VALIDATION_EPISODES = (4, 18, 29, 42, 54, 67, 81, 96)
TRAIN_EPISODES = [episode for episode in range(102) if episode not in (*TASK_TEST_EPISODES, *TASK_VALIDATION_EPISODES)]
DATASET_ROOT = "/data/lego-pickup-clean-100"
# The side camera is the view the MuJoCo LEGO scene's camera was fitted to. 288x384 keeps its 4:3 aspect.
CAMERA_KEYS = ["observation.images.side"]
IMAGE_SIZE = [288, 384]
# Keyed by dataset revision, VAE, cameras and input size; kept indefinitely on the data volume. An earlier
# two-camera cache (front|side at 224x448) is at .../wan22-ti2v-5b-vae-224x448.
LATENT_CACHE = "/data/latent-cache/lego-pickup-clean-100@064c9e2/wan22-ti2v-5b-vae-side-288x384"
POLICY_OVERRIDES = {
    "action_dim": 6,
    "proprio_dim": 6,
    "image_size": IMAGE_SIZE,
    "freeze_video_expert": True,
    "loss": {"lambda_video": 0.0, "lambda_action": 1.0},
    "device": "cuda",
    "push_to_hub": False,
}
HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent.parent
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
    .uv_pip_install("lerobot[fastwam,dataset,training]==0.7.0")
    .env({"HF_HOME": HF_HOME})
)
runs_volume = modal.Volume.from_name("elbows-fastwam-runs", create_if_missing=True)
cached_image = (
    image.add_local_file(HERE / "policy.py", "/opt/fastwam/policy.py")
    .add_local_file(HERE / "latent_cache.py", "/opt/fastwam/latent_cache.py")
    .add_local_file(HERE / "train_cached.py", "/opt/fastwam/train_cached.py")
)
# MuJoCo with offscreen rendering, plus the LEGO scene from the latent video-action rollout.
rollout_image = (
    image.apt_install("libosmesa6", "libgl1")
    .uv_pip_install("mujoco==4.0.1", "imageio[ffmpeg]>=2.34", "jaxtyping>=0.2.36")
    .env({"MUJOCO_GL": "osmesa", "PYOPENGL_PLATFORM": "osmesa", "PYTHONPATH": "/opt/elbows"})
    .add_local_dir(REPO / "elbows_sim/src/elbows_sim", "/opt/elbows/elbows_sim", ignore=["**/__pycache__/**"])
    .add_local_dir(REPO / "elbows_learn/src/elbows_learn", "/opt/elbows/elbows_learn", ignore=["**/__pycache__/**"])
    .add_local_file(HERE.parent / "so101_latent_head/rollout.py", "/opt/fastwam/rollout.py")
    .add_local_file(HERE / "policy.py", "/opt/fastwam/policy.py")
    .add_local_file(HERE / "sim_rollout.py", "/opt/fastwam/sim_rollout.py")
)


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
        "--num_workers=8",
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


@app.function(
    image=cached_image,
    gpu="H100",
    cpu=8,
    memory=65536,
    volumes={"/data": data_volume, "/weights": weights_volume},
    timeout=60 * 60,
    retries=0,
    max_containers=1,
)
def build_latent_cache() -> dict:
    """Encode every frame's first-frame latent once; skipped when the cache manifest already exists."""
    data_volume.reload()
    manifest = Path(LATENT_CACHE) / "manifest.json"
    if not manifest.exists():
        arguments = {
            "repo_id": DATASET,
            "dataset_root": DATASET_ROOT,
            "cache_dir": LATENT_CACHE,
            "policy_overrides": POLICY_OVERRIDES,
            "camera_keys": CAMERA_KEYS,
        }
        subprocess.run(
            ["python", "/opt/fastwam/latent_cache.py", json.dumps(arguments)],
            env={**os.environ, "HF_HUB_OFFLINE": "1"},
            cwd="/opt/fastwam",
            check=True,
        )
        data_volume.commit()
    content = json.loads(manifest.read_text())
    return {key: value for key, value in content.items() if key != "stats"}


TRAIN_TIME_LIMIT_SECONDS = 3.5 * 3600  # Stops training early and still scores, inside the 4 h function timeout.


@app.function(
    image=cached_image,
    gpu="H100",
    cpu=8,
    memory=65536,
    volumes={"/data": data_volume, "/weights": weights_volume, "/runs": runs_volume},
    timeout=4 * 60 * 60,
    retries=0,
    max_containers=1,
)
def train_cached(run_name: str, epochs: float, batch_size: int, validation_every: int, fp32_attention: bool) -> dict:
    """Check equivalence with LeRobot's training path, train from the cache, select on validation, score test."""
    data_volume.reload()
    output_dir = f"/runs/{run_name}"
    arguments = {
        "cache_dir": LATENT_CACHE,
        "repo_id": DATASET,
        "dataset_root": DATASET_ROOT,
        "policy_overrides": {**POLICY_OVERRIDES, "fp32_attention": fp32_attention},
        "camera_keys": CAMERA_KEYS,
        "train_episodes": TRAIN_EPISODES,
        "validation_episodes": list(TASK_VALIDATION_EPISODES),
        "test_episodes": list(TASK_TEST_EPISODES),
        "epochs": epochs,
        "batch_size": batch_size,
        "validation_every": validation_every,
        "output_dir": output_dir,
        "time_limit_seconds": TRAIN_TIME_LIMIT_SECONDS,
    }
    try:
        subprocess.run(
            ["python", "/opt/fastwam/train_cached.py", json.dumps(arguments)],
            env={**os.environ, "HF_HUB_OFFLINE": "1"},
            cwd="/opt/fastwam",
            check=True,
        )
    finally:
        runs_volume.commit()
    output = Path(output_dir)
    return {
        "summary": json.loads((output / "summary.json").read_text()),
        "history": json.loads((output / "history.json").read_text()),
    }


@app.local_entrypoint()
def cached(
    output: str = "runs/fastwam-lego-side",
    epochs: float = 10.0,
    batch_size: int = 32,
    validation_every: int = 500,
    fp32_attention: bool = True,
):
    destination = Path(output)
    if destination.exists():
        raise FileExistsError(f"Choose a new output directory: {destination}")
    convert_dataset.remote()
    download_weights.remote()
    print(json.dumps(build_latent_cache.remote(), indent=2))
    result = train_cached.remote(destination.name, epochs, batch_size, validation_every, fp32_attention)
    destination.mkdir(parents=True)
    for name, content in result.items():
        (destination / f"{name}.json").write_text(json.dumps(content, indent=2) + "\n")
    print(json.dumps(result["summary"], indent=2))


@app.function(
    image=rollout_image,
    gpu="H100",
    cpu=8,
    memory=65536,
    volumes={"/data": data_volume, "/weights": weights_volume, "/runs": runs_volume},
    timeout=60 * 60,
    retries=0,
    max_containers=1,
)
def simulate(run_name: str, checkpoint_name: str, settings: dict, replan_ticks: int) -> dict[str, bytes]:
    """Drive the MuJoCo LEGO scene with a trained checkpoint; return the result, traces and videos."""
    runs_volume.reload()
    arguments = {
        "repo_id": DATASET,
        "dataset_root": DATASET_ROOT,
        "cache_dir": LATENT_CACHE,
        "policy_overrides": POLICY_OVERRIDES,
        "camera_keys": CAMERA_KEYS,
        "checkpoint": f"/runs/{run_name}/{checkpoint_name}",
        "replan_ticks": replan_ticks,
    }
    with tempfile.TemporaryDirectory() as work:
        subprocess.run(
            ["python", "/opt/fastwam/sim_rollout.py", work, json.dumps(arguments), json.dumps(settings)],
            env={**os.environ, "HF_HUB_OFFLINE": "1"},
            cwd="/opt/fastwam",
            check=True,
        )
        return {path.name: path.read_bytes() for path in (Path(work) / "out").iterdir()}


def rollout_settings(setup: Path, seconds: int) -> dict:
    """Native-to-simulator joint mapping and safety limits, as in so101_latent_head/rollout_modal.py."""
    import numpy as np

    rig = tomllib.loads((setup / "setup.toml").read_text())["robotd"]
    calibration = tomllib.loads((setup / "calibration/motor_bus_calib.toml").read_text())["data"]
    if rig["joints"] != calibration["joints"]:
        raise ValueError("Calibration joint order differs from robotd")
    # LeRobot's normalized follower ranges: arm -100..100 and gripper 0..100.
    lower, upper, center, direction = (np.array(calibration[k]) for k in ("min", "max", "sim_center", "direction"))
    span = np.array([200.0] * 5 + [100.0])
    scale = span * calibration["ticks_per_rev"] / (2 * np.pi * direction * (upper - lower))
    offset = (center - lower) * span / (upper - lower) - np.array([100.0] * 5 + [0.0])
    return {
        "scale": scale.tolist(),
        "offset": offset.tolist(),
        "lower": rig["plan"]["q_min"],
        "upper": rig["plan"]["q_max"],
        "speed": rig["safety"]["max_speed_rad_s"],
        "tracking_error_deg": rig["safety"]["max_tracking_error_deg"],
        "tracking_error_s": rig["safety"]["tracking_error_s"],
        "joints": rig["joints"],
        "seconds": seconds,
    }


@app.local_entrypoint()
def rollout(
    run: str,
    output: str,
    checkpoint: str = "best.pt",
    replan_ticks: int = 8,
    seconds: int = 20,
    setup: str = "hardware/setups/so101",
):
    destination = Path(output)
    if destination.exists():
        raise FileExistsError(f"Choose a new output directory: {destination}")
    settings = rollout_settings(Path(setup), seconds)
    settings["calibration_sha256"] = hashlib.sha256(
        (Path(setup) / "calibration/motor_bus_calib.toml").read_bytes()
    ).hexdigest()
    files = simulate.remote(run, checkpoint, settings, replan_ticks)
    destination.mkdir(parents=True)
    for name, content in files.items():
        (destination / name).write_bytes(content)
    print((destination / "result.json").read_text())
