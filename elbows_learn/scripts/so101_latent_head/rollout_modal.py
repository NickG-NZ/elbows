"""Run the frozen checkpoint in MuJoCo, or score synchronized real camera and joint windows."""

import hashlib
import json
import subprocess
import tempfile
import tomllib
from pathlib import Path

import modal
from elbows_learn.deploy.flux.server import ROOT, base_image, volume

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent.parent
app = modal.App("elbows-lego-closed-loop")
dataset = modal.Volume.from_name("elbows-so101-lego-data")
runtime = (
    base_image.apt_install("libosmesa6", "libgl1", "ffmpeg")
    .run_commands(
        f"uv pip install --python {ROOT}/.venv/bin/python 'mujoco==4.0.1' 'imageio[ffmpeg]>=2.34' 'pillow>=10' "
        "'jaxtyping>=0.2.36'"
    )
    .env({"MUJOCO_GL": "osmesa", "PYOPENGL_PLATFORM": "osmesa", "HF_HUB_OFFLINE": "1", "LP_NUM_THREADS": "3"})
)
image = (
    runtime.add_local_python_source("elbows_learn")
    .add_local_dir(REPO / "elbows_sim/src/elbows_sim", "/opt/elbows/elbows_sim", ignore=["**/__pycache__/**"])
    .add_local_file(
        HERE.parent.parent / "src/elbows_learn/reactive/latent_head.py",
        "/opt/elbows/elbows_learn/reactive/latent_head.py",
    )
    .add_local_file(HERE / "rollout.py", "/opt/pilot/rollout.py")
)


@app.function(
    image=image,
    gpu="H100",
    volumes={"/models": volume, "/data": dataset},
    memory=32768,
    cpu=4,
    timeout=1800,
    scaledown_window=2,
)
def evaluate(weights: bytes, settings: dict, live: bytes, simulate: bool):
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        (work / "head.pt").write_bytes(weights)
        (work / "settings.json").write_text(json.dumps(settings, allow_nan=False))
        if live:
            (work / "live.npz").write_bytes(live)
        subprocess.run(
            [f"{ROOT}/.venv/bin/python", "/opt/pilot/rollout.py", tmp, "sim" if simulate else "live"], check=True
        )
        return {p.name: p.read_bytes() for p in (work / "out").iterdir()}


@app.local_entrypoint()
def main(
    output: str,
    checkpoint: str = "runs/so101-lego-dense/eight_ticks_90.pt",
    live_window: str = "",
    simulate: bool = True,
    seconds: int = 20,
    setup: str = "hardware/setups/so101",
):
    import numpy as np

    dest = Path(output)
    if dest.exists():
        raise FileExistsError(f"Choose a new output directory: {dest}")
    if seconds < 1 or (not simulate and not live_window):
        raise ValueError("Specify a positive simulation duration and a camera recording for shadow-only mode")
    setup_path = Path(setup)
    rig = tomllib.loads((setup_path / "setup.toml").read_text())["robotd"]
    cal = tomllib.loads((setup_path / "calibration/motor_bus_calib.toml").read_text())["data"]
    if rig["joints"] != cal["joints"]:
        raise ValueError("Calibration joint order differs from robotd")
    # LeRobot's normalized follower ranges: arm -100..100 and gripper 0..100.
    lower, upper, center, direction = (np.array(cal[k]) for k in ("min", "max", "sim_center", "direction"))
    span = np.array([200.0] * 5 + [100.0])
    scale = span * cal["ticks_per_rev"] / (2 * np.pi * direction * (upper - lower))
    offset = (center - lower) * span / (upper - lower) - np.array([100.0] * 5 + [0.0])
    weights = Path(checkpoint).read_bytes()
    settings = {
        "scale": scale.tolist(),
        "offset": offset.tolist(),
        "lower": rig["plan"]["q_min"],
        "upper": rig["plan"]["q_max"],
        "speed": rig["safety"]["max_speed_rad_s"],
        "tracking_error_deg": rig["safety"]["max_tracking_error_deg"],
        "tracking_error_s": rig["safety"]["tracking_error_s"],
        "joints": rig["joints"],
        "seconds": seconds,
        "checkpoint": checkpoint,
        "sha256": hashlib.sha256(weights).hexdigest(),
    }
    result = evaluate.remote(weights, settings, Path(live_window).read_bytes() if live_window else b"", simulate)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        staged = Path(tmp) / "outputs"
        staged.mkdir()
        for name, data in result.items():
            (staged / name).write_bytes(data)
        staged.rename(dest)
    print((dest / "result.json").read_text())
