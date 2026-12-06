"""Pinned upstream G0.5 SO-101 inference on Modal (no robot hardware access).

Build/check: doppler run -- uv run modal run .../g05/server.py --check-only
Download:    doppler run -- uv run modal run .../g05/server.py --download-only
Deploy:      doppler run -- uv run modal deploy .../g05/server.py
The WebSocket endpoint requires Modal proxy authentication.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import modal

SOURCE_REVISION = "89f2322b4ad016e192437adc1a2c253b05bab246"
MODEL_REVISION = "e312be81e90c56a55bcb26b57429bd39a335b449"
ROOT = Path("/opt/GalaxeaVLA")
CACHE = Path("/models")
CHECKPOINTS = CACHE / MODEL_REVISION
PYTHON = str(ROOT / ".venv/bin/python")
PORT = 8765
# Minutes the GPU container stays up after its last request. A cold start costs about a minute (boot,
# model load, first-inference warm-up), so keep it warm through a testing session; idle minutes are
# billed. Set at deploy time: G05_IDLE_MINUTES=5 ... modal deploy ...
IDLE_MINUTES = int(os.environ.get("G05_IDLE_MINUTES", "20"))
# Modal GPU type, set at deploy time: G05_GPU=L40S ... modal deploy ...
GPU = os.environ.get("G05_GPU", "A100-80GB")
ACTION_STEPS = 32

image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu22.04", add_python="3.11")
    .apt_install("git", "build-essential", "libgl1", "libglib2.0-0", "ffmpeg")
    .apt_install("cmake", "libegl1-mesa-dev")
    .uv_pip_install("uv==0.9.13")
    .run_commands(
        f"git clone https://github.com/OpenGalaxea/GalaxeaVLA.git {ROOT}",
        f"cd {ROOT} && git checkout {SOURCE_REVISION}",
        # Keep the upstream Python 3.10 environment separate from Modal's Python 3.11.
        f"cd {ROOT} && uv sync --frozen --no-dev --python 3.10.16",
        f"cd {ROOT} && PYTHONPATH={ROOT / 'src'} .venv/bin/python scripts/serve_policy.py --help",
    )
    .env({"PYTHONPATH": str(ROOT / "src"), "PYTHONUNBUFFERED": "1", "HF_HOME": "/models/hf"})
    .add_local_file(Path(__file__).parent.parent / "transport.py", "/opt/elbows/transport.py")
    .add_local_file(Path(__file__).with_name("upstream.py"), "/opt/elbows/upstream.py")
    .add_local_file(Path(__file__).with_name("cuda_graphs.py"), "/opt/elbows/cuda_graphs.py")
)
app = modal.App("elbows-g05", image=image)
volume = modal.Volume.from_name("elbows-g05-checkpoints", create_if_missing=True)
# Doppler supplies the token locally; Modal transports it as a Secret, never in image layers.
download_secrets = [modal.Secret.from_dict({"HF_TOKEN": os.environ["HF_TOKEN"]})] if os.environ.get("HF_TOKEN") else []


@app.function(volumes={str(CACHE): volume}, secrets=download_secrets, timeout=1800)
def download() -> None:
    if not os.environ.get("HF_TOKEN"):
        raise RuntimeError("Add HF_TOKEN with OpenGalaxea/G05 access to Doppler elbows/dev before downloading")
    subprocess.run(
        [
            PYTHON,
            "-c",
            (
                "from huggingface_hub import snapshot_download; "
                f"snapshot_download('OpenGalaxea/G05', revision='{MODEL_REVISION}', "
                f"local_dir='{CHECKPOINTS}', allow_patterns=['g05-so101/**', "
                "'action_tokenizer.pt', 'qwen3_5_2b_base_processor/**'])"
            ),
        ],
        check=True,
    )
    volume.commit()
    print(f"SO-101 checkpoint cached at revision {MODEL_REVISION}")


@app.function(timeout=300)
def check_environment() -> None:
    subprocess.run([PYTHON, str(ROOT / "scripts/serve_policy.py"), "--help"], cwd=ROOT, check=True)


def start_server() -> subprocess.Popen:
    weights = CHECKPOINTS / "g05-so101/checkpoints/model_state_dict.pt"
    if not weights.is_file():
        raise FileNotFoundError("Checkpoint not cached; run g05/server.py --download-only first")
    link = ROOT / "checkpoints"
    if not link.exists():
        link.symlink_to(CHECKPOINTS, target_is_directory=True)
    return subprocess.Popen(
        [
            PYTHON,
            "/opt/elbows/upstream.py",
            "--ckpt_path",
            str(weights),
            "--host",
            "0.0.0.0",
            "--port",
            str(PORT),
            "--device",
            "cuda",
            "--action_steps",
            str(ACTION_STEPS),
            "eval_embodiment=so100",
            "model.model_weights_to_bf16=true",
            "model.use_torch_compile=true",
            "model.model_arch.attn_implementation=sdpa",
        ],
        cwd=ROOT,
    )


@app.function(
    gpu=GPU,
    volumes={str(CACHE): volume},
    timeout=3600,
    scaledown_window=IDLE_MINUTES * 60,
    max_containers=1,
)
@modal.concurrent(max_inputs=1)
@modal.web_server(PORT, startup_timeout=600, requires_proxy_auth=True)
def serve() -> None:
    start_server()


@app.local_entrypoint()
def main(check_only: bool = False, download_only: bool = False) -> None:
    if check_only:
        check_environment.remote()
        return
    download.remote()
    if not download_only:
        print("Checkpoint ready. Deploy with: uv run modal deploy elbows_learn/src/elbows_learn/deploy/g05/server.py")
