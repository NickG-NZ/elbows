"""Parallel CPU generation and GPU training of the verified full-placement set on Modal."""

import json
import subprocess
import tempfile
from pathlib import Path

import modal
from elbows_learn.deploy.flux.server import ROOT
from rollout_modal import runtime

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent.parent
PROJECT = "/opt/placement-project"
SCRIPTS = f"{PROJECT}/elbows_learn/scripts/so101_latent_head"
app = modal.App("elbows-so101-varied-expert")
volume = modal.Volume.from_name("elbows-so101-varied-placements", create_if_missing=True)
image = (
    runtime.env(
        {"LP_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "PYTHONPATH": "/opt/elbows"}
    )
    .add_local_python_source("elbows_learn", "rollout_modal")
    .add_local_dir(REPO / "elbows_sim/src/elbows_sim", "/opt/elbows/elbows_sim", ignore=["**/__pycache__/**"])
    .add_local_file(
        REPO / "elbows_learn/src/elbows_learn/reactive/latent_head.py",
        "/opt/elbows/elbows_learn/reactive/latent_head.py",
    )
    .add_local_file(REPO / "hardware/setups/so101/setup.toml", f"{PROJECT}/hardware/setups/so101/setup.toml")
)
for name in ("varied_pickup", "varied_bc", "rollout", "scripted_expert", "placement", "placement_replay"):
    image = image.add_local_file(HERE / f"{name}.py", f"{SCRIPTS}/{name}.py")


@app.function(
    image=image,
    volumes={"/data": volume},
    cpu=2,
    memory=4096,
    max_containers=20,
    timeout=5400,
    retries=1,
    scaledown_window=2,
)
def generate(dataset, split, count, quota, shard, shards):
    code = "from varied_pickup import collect; import json,sys; job,shard,shards=json.loads(sys.argv[1]); collect(job,shard,shards,400000000)"
    args = [(split, count, f"/data/{dataset}", quota), shard, shards]
    subprocess.run([f"{ROOT}/.venv/bin/python", "-c", code, json.dumps(args)], cwd=SCRIPTS, check=True)
    volume.commit()


@app.function(image=image, volumes={"/data": volume}, gpu="H100", cpu=4, memory=32768, timeout=3600, scaledown_window=2)
def train(dataset, existing=False, wrist=False, include_recoveries=False, max_train_penetration_mm=None, goal_cue=None):
    root = Path("/data") / dataset
    volume.reload()
    if not existing:
        cases = [json.loads(l) for f in sorted(root.glob("*/*.jsonl")) for l in f.read_text().splitlines()]
        success = [r for r in cases if r["status"] == "placed"]
        if len(success) != 250 or len({r["seed"] for r in cases}) != len(cases):
            raise ValueError("Incomplete or duplicated scene collection")
        (root / "manifest.json").write_text(json.dumps(cases, indent=2, allow_nan=False) + "\n")
        volume.commit()
    with tempfile.TemporaryDirectory() as dest:
        args = [f"{ROOT}/.venv/bin/python", f"{SCRIPTS}/varied_bc.py", str(root), dest]
        if wrist:
            args.append("--wrist")
        if include_recoveries:
            args.append("--include-recoveries")
        if goal_cue is not None:
            args.extend(["--goal-cue", goal_cue])
        if max_train_penetration_mm is not None:
            args.extend(["--max-train-penetration-mm", str(max_train_penetration_mm)])
        subprocess.run(args, check=True)
        return {p.name: p.read_bytes() for p in Path(dest).iterdir()}


@app.local_entrypoint()
def main(
    dataset: str = "so101-varied-placements-cloud-v1",
    output: str = "runs/so101-varied-bc-v1",
    train_existing: bool = False,
    wrist: bool = False,
    include_recoveries: bool = False,
    max_train_penetration_mm: float | None = None,
    goal_cue: str | None = None,
):
    dest = Path(output)
    if dest.exists():
        raise FileExistsError(dest)
    jobs = [
        (dataset, split, count, quota, shard, shards)
        for split, quota, shards in [("train", 7, 6), ("validation", 4, 1), ("test", 4, 1)]
        for count in range(1, 6)
        for shard in range(shards)
    ]
    if not train_existing:
        list(generate.starmap(jobs))
    result = train.remote(dataset, train_existing, wrist, include_recoveries, max_train_penetration_mm, goal_cue)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        staged = Path(tmp) / "checkpoint"
        staged.mkdir()
        for name, data in result.items():
            (staged / name).write_bytes(data)
        staged.rename(dest)
