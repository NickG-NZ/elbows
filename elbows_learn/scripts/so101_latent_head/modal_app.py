"""Run with modal run elbows_learn/scripts/so101_latent_head/modal_app.py --output runs/so101-lego-head."""

import os
import subprocess
import sys
import tempfile
from pathlib import Path

import modal
from elbows_learn.deploy.flux.server import ROOT as FLUX_ROOT
from elbows_learn.deploy.flux.server import image as flux_image
from elbows_learn.deploy.flux.server import volume as weights

HERE = Path(__file__).resolve().parent
DATA = "/data/lego-064c9e2-side256-v1"
app = modal.App("elbows-so101-lego-head")
data_volume = modal.Volume.from_name("elbows-so101-lego-data", create_if_missing=True)
cpu = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("ffmpeg")
    .uv_pip_install("numpy==2.2.6", "pyarrow==22.0.0", "huggingface_hub==0.36.0")
    .add_local_python_source("elbows_learn")
    .add_local_file(HERE / "lego_data.py", "/opt/pilot/lego_data.py")
)
gpu = (
    flux_image.run_commands(f"uv pip install --python {FLUX_ROOT}/.venv/bin/python 'jaxtyping>=0.2.36'")
    .add_local_python_source("elbows_learn")
    .add_local_file(HERE / "lego_data.py", "/opt/pilot/lego_data.py")
    .add_local_file(HERE / "experiment.py", "/opt/pilot/experiment.py")
    .add_local_file(HERE / "adequacy.py", "/opt/pilot/adequacy.py")
    .add_local_file(HERE / "dense_data.py", "/opt/pilot/dense_data.py")
    .add_local_file(HERE / "dense_experiment.py", "/opt/pilot/dense_experiment.py")
    .add_local_file(
        HERE.parent.parent / "src/elbows_learn/reactive/latent_head.py",
        "/opt/elbows/elbows_learn/reactive/latent_head.py",
    )
)


@app.function(image=cpu, volumes={"/data": data_volume}, timeout=1200, max_containers=1)
def prepare(adequacy: bool = False, all_episodes: bool = False):
    sys.path.insert(0, "/opt/pilot")
    from lego_data import TEST, TRAIN, VALIDATION, fetch_and_prepare

    episodes = tuple(range(102)) if all_episodes else (*TRAIN, *TEST, *(VALIDATION if adequacy else ()))
    fetch_and_prepare(Path(DATA), episodes)
    data_volume.commit()


@app.function(image=gpu, volumes={"/models": weights, "/data": data_volume}, gpu="H100", timeout=3600, memory=32768)
def encode_frames():
    data_volume.reload()
    subprocess.run(
        [f"{FLUX_ROOT}/.venv/bin/python", "/opt/pilot/dense_data.py", DATA],
        env={**os.environ, "HF_HUB_OFFLINE": "1"},
        check=True,
    )
    data_volume.commit()


@app.function(
    image=gpu,
    volumes={"/models": weights, "/data": data_volume},
    gpu="H100",
    memory=65536,
    cpu=4,
    timeout=26 * 60,
    startup_timeout=120,
    retries=0,
    max_containers=1,
    scaledown_window=2,
)
def pilot(adequacy: bool = False, dense: bool = False):
    data_volume.reload()
    with tempfile.TemporaryDirectory() as tmp:
        script = "dense_experiment" if dense else "adequacy" if adequacy else "experiment"
        subprocess.run(
            [
                f"{FLUX_ROOT}/.venv/bin/python",
                f"/opt/pilot/{script}.py",
                DATA,
                tmp,
            ],
            env={**os.environ, "HF_HUB_OFFLINE": "1"},
            check=True,
        )
        return {p.name: p.read_bytes() for p in Path(tmp).iterdir() if p.suffix in (".json", ".pt")}


@app.local_entrypoint()
def main(output: str = "", adequacy: bool = False, dense: bool = False):
    if dense and adequacy:
        raise ValueError("Select one experiment")
    recipe = "dense" if dense else "adequacy" if adequacy else "head"
    dest = Path(output or f"runs/so101-lego-{recipe}")
    if dest.exists():
        raise FileExistsError(f"Choose a new output directory: {dest}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    prepare.remote(adequacy, all_episodes=dense)
    if dense:
        encode_frames.remote()
    job = pilot.with_options(timeout=15 * 60) if adequacy else pilot
    outputs = job.remote(adequacy, dense)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        staged = Path(tmp) / "outputs"
        staged.mkdir()
        for name, content in outputs.items():
            (staged / name).write_bytes(content)
        staged.rename(dest)
    if adequacy or dense:
        print(f"Saved training curves, metrics, and validation-selected checkpoints to {dest}")
    else:
        print((dest / "metrics.json").read_text())
