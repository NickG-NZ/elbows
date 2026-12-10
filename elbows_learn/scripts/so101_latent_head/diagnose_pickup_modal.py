"""Run frozen-policy diagnostics using the original rollout image and weights."""

import hashlib
import io
import json
import subprocess
import tempfile
from pathlib import Path
from zipfile import ZipFile

import modal
from rollout_modal import HERE, ROOT, dataset, image, volume

app = modal.App("elbows-lego-failure-diagnosis")
diagnostic_image = (
    image.add_local_file(HERE / "rollout_modal.py", "/root/rollout_modal.py")
    .add_local_file(HERE / "diagnose_pickup.py", "/opt/pilot/diagnose_pickup.py")
    .add_local_file(HERE / "diagnose_chunk.py", "/opt/pilot/diagnose_chunk.py")
)


@app.function(
    image=diagnostic_image,
    gpu="H100",
    cpu=4,
    memory=32768,
    timeout=1800,
    scaledown_window=2,
    volumes={"/models": volume, "/data": dataset},
)
def diagnose(bundle: bytes, chunk: bool):
    with tempfile.TemporaryDirectory() as tmp:
        with ZipFile(io.BytesIO(bundle)) as inputs:
            required = ("chunk.pt",) if chunk else ("starts.json", "a.jsonl", "b.jsonl")
            for name in ("head.pt", "settings.json", *required):
                (Path(tmp) / name).write_bytes(inputs.read(name))
        script = "diagnose_chunk.py" if chunk else "diagnose_pickup.py"
        subprocess.run([f"{ROOT}/.venv/bin/python", f"/opt/pilot/{script}", tmp], check=True)
        return (Path(tmp) / "diagnosis.json").read_bytes()


@app.local_entrypoint()
def main(output: str, runs: str = "runs/so101-lego-rollout", chunk: bool = False):

    root = Path(runs)
    output_path = Path(output)
    if output_path.exists():
        raise FileExistsError(output_path)
    run = json.loads((root / "base-35mm-inference/result.json").read_text())
    cfg = run["settings"]
    weights = Path(cfg["checkpoint"]).read_bytes()
    if hashlib.sha256(weights).hexdigest() != cfg["sha256"]:
        raise ValueError("Checkpoint differs from the closed-loop evaluation")
    bundle = io.BytesIO()
    with ZipFile(bundle, "w") as inputs:
        inputs.writestr("head.pt", weights)
        inputs.writestr("settings.json", json.dumps(cfg))
        if chunk:
            inputs.write(Path(cfg["checkpoint"]).with_name("eight_ticks_chunk_90.pt"), "chunk.pt")
        else:
            for layout in "ab":
                inputs.write(root / f"scripted-expert-35mm/start-{layout}.jsonl", f"{layout}.jsonl")
            inputs.writestr(
                "starts.json",
                json.dumps({k: run["trials"][f"demo-pose-{k}"]["initial_q"] for k in "ab"}),
            )
    result = diagnose.remote(bundle.getvalue(), chunk)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(result)
    print(output_path)
