"""Pinned upstream GR00T N1.7 SO-101 inference on Modal (no robot hardware access).

Checkpoint: robocurve/gr00t-n1.7-so101-molmoact2, a community fine-tune of nvidia/GR00T-N1.7-3B on
39 SO-101 datasets (front + wrist cameras, LeRobot so101_follower joint order and degrees).

Build/check: doppler run -- uv run modal run .../groot/server.py --check-only
Download:    doppler run -- uv run modal run .../groot/server.py --download-only
Deploy:      doppler run -- uv run modal deploy .../groot/server.py
The WebSocket endpoint requires Modal proxy authentication.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import modal

SOURCE_REVISION = "708617f5716c63fc0a327391492ea2b91977ae90"  # NVIDIA/Isaac-GR00T main, 2026-11-17
CHECKPOINT = "robocurve/gr00t-n1.7-so101-molmoact2"
CHECKPOINT_REVISION = "c75cdabb3c09c1e4c82c295b4784351016a7573c"
# The processor loads its tokenizer from the VLM backbone; gated, requires accepting its terms.
BACKBONE = "nvidia/Cosmos-Reason2-2B"
# Upstream loads it by name with the hub offline, which resolves the cached `main` ref; record the
# commit the download resolved to (9ce19a1 on 2026-12-06) when it changes.
ROOT = Path("/opt/Isaac-GR00T")
CACHE = Path("/models")
CHECKPOINT_DIR = CACHE / "checkpoints" / CHECKPOINT_REVISION
PYTHON = str(ROOT / ".venv/bin/python")
PORT = 8765
DEPLOY = Path(__file__).parent

image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu22.04", add_python="3.12")
    .apt_install("git", "git-lfs", "build-essential", "ffmpeg", "libgl1", "libglib2.0-0")
    .uv_pip_install("uv==0.9.13")
    .run_commands(
        f"git clone https://github.com/NVIDIA/Isaac-GR00T.git {ROOT}",
        f"cd {ROOT} && git checkout {SOURCE_REVISION}",
        # Keep upstream's frozen environment separate from Modal's Python.
        f"cd {ROOT} && uv sync --frozen --no-dev --python 3.12",
        f"cd {ROOT} && uv pip install --python .venv/bin/python websockets==15.0.1",
        f"cd {ROOT} && .venv/bin/python -c 'import gr00t.policy.gr00t_policy, websockets'",
    )
    .env({"PYTHONUNBUFFERED": "1", "HF_HOME": str(CACHE / "hf")})
    .add_local_file(DEPLOY.parent / "g05" / "transport.py", "/opt/elbows/transport.py")
    .add_local_file(DEPLOY / "policy_server.py", "/opt/elbows/policy_server.py")
)
app = modal.App("elbows-groot", image=image)
volume = modal.Volume.from_name("elbows-groot-checkpoints", create_if_missing=True)
# Doppler supplies the token locally; Modal transports it as a Secret, never in image layers.
download_secrets = [modal.Secret.from_dict({"HF_TOKEN": os.environ["HF_TOKEN"]})] if os.environ.get("HF_TOKEN") else []


@app.function(volumes={str(CACHE): volume}, secrets=download_secrets, timeout=3600)
def download() -> None:
    if not os.environ.get("HF_TOKEN"):
        raise RuntimeError(f"Add HF_TOKEN with {BACKBONE} access to Doppler elbows/dev before downloading")
    script = (
        "from huggingface_hub import snapshot_download; "
        f"snapshot_download('{CHECKPOINT}', revision='{CHECKPOINT_REVISION}', local_dir='{CHECKPOINT_DIR}', "
        "ignore_patterns=['adapters/**']); "
        f"print('backbone', snapshot_download('{BACKBONE}'))"
    )
    subprocess.run([PYTHON, "-c", script], check=True)
    volume.commit()
    print(f"Cached {CHECKPOINT}@{CHECKPOINT_REVISION} and {BACKBONE}")


@app.function(timeout=300)
def check_environment() -> None:
    subprocess.run([PYTHON, "/opt/elbows/policy_server.py", "--help"], cwd="/opt/elbows", check=True)


@app.function(
    gpu="L40S",
    volumes={str(CACHE): volume},
    timeout=3600,
    scaledown_window=300,
    max_containers=1,
)
@modal.concurrent(max_inputs=1)
@modal.web_server(PORT, startup_timeout=600, requires_proxy_auth=True)
def serve() -> None:
    if not (CHECKPOINT_DIR / "config.json").is_file():
        raise FileNotFoundError("Checkpoint not cached; run groot/server.py --download-only first")
    # Upstream resolves the backbone by name; serve it from the volume cache only.
    # GROOT_PATCH_MISTRAL skips transformers' Hub lookup for Mistral tokenizers, which fails offline.
    environment = {**os.environ, "PYTHONPATH": str(ROOT), "HF_HUB_OFFLINE": "1", "GROOT_PATCH_MISTRAL": "1"}
    subprocess.Popen(
        [PYTHON, "/opt/elbows/policy_server.py", "--model-path", str(CHECKPOINT_DIR), "--port", str(PORT)],
        cwd="/opt/elbows",
        env=environment,
    )


@app.local_entrypoint()
def main(check_only: bool = False, download_only: bool = False) -> None:
    if check_only:
        check_environment.remote()
        return
    download.remote()
    if not download_only:
        print("Checkpoint ready. Deploy with: uv run modal deploy elbows_learn/src/elbows_learn/deploy/groot/server.py")
