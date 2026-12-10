"""Modal FLUX 3 Action server. Run with modal deploy, then exercise the endpoint with flux.client."""

import os
import subprocess
from pathlib import Path

import modal

ROOT = "/opt/flux-action"
SOURCE = "aea7863fbbbda1e282fa7bde2054e290bf09b3f8"
DEPLOY = Path(__file__).resolve().parent.parent
MODULE = "/opt/elbows/elbows_learn/deploy"
base_image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu22.04", add_python="3.12")
    .apt_install("git", "build-essential")
    .uv_pip_install("uv==0.9.13")
    .run_commands(
        f"git clone https://github.com/black-forest-labs/flux-action.git {ROOT} && cd {ROOT} && git checkout {SOURCE}",
        f"cd {ROOT} && uv sync --frozen --no-dev --extra encoders --extra serve --python 3.12",
        f"uv pip install --python {ROOT}/.venv/bin/python 'natten==0.21.6+torch2100cu128' -f https://whl.natten.org/",
    )
    .env({"HF_HOME": "/models/hf", "PYTHONPATH": "/opt/elbows", "PYTHONUNBUFFERED": "1"})
)
image = base_image
for file in ("protocol.py", "transport.py", "flux/client.py", "flux/policy_server.py"):
    image = image.add_local_file(DEPLOY / file, f"{MODULE}/{file}")
app = modal.App("elbows-flux", image=image)
volume = modal.Volume.from_name("elbows-flux-checkpoints", create_if_missing=True)


@app.function(volumes={"/models": volume}, timeout=3600)
def download():
    # Download the pinned encoders first, so a missing grant fails before fetching the policy.
    script = """
from huggingface_hub import snapshot_download
from elbows_learn.deploy.flux.client import MODEL, REVISION
snapshot_download("black-forest-labs/flux-3-action-base", revision="62878e2925e59b7a89ec14463ce89932624c490d",
                  allow_patterns=["text_encoder/*", "video_vae.safetensors"])
snapshot_download(MODEL, revision=REVISION, allow_patterns=["*.json", "*.safetensors"])
"""
    subprocess.run([f"{ROOT}/.venv/bin/python", "-c", script], check=True)
    volume.commit()


@app.function(
    gpu="H100", memory=65536, volumes={"/models": volume}, timeout=3600, scaledown_window=1200, max_containers=1
)
@modal.concurrent(max_inputs=1)
@modal.web_server(8765, startup_timeout=1200, requires_proxy_auth=True)
def serve():
    subprocess.Popen(
        [f"{ROOT}/.venv/bin/python", "-m", "elbows_learn.deploy.flux.policy_server"],
        env={**os.environ, "HF_HUB_OFFLINE": "1"},
    )


@app.local_entrypoint()
def main():
    token = os.environ.get("HF_TOKEN", "").strip()
    if not token:
        raise RuntimeError("HF_TOKEN is required to cache the gated FLUX policy and encoders")
    download.with_options(secrets=[modal.Secret.from_dict({"HF_TOKEN": token})]).remote()
