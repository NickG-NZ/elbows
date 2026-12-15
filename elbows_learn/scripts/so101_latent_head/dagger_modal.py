"""Collect verified learner-state and ordinary expert windows for the SO-101 comparison."""

import hashlib
import json
import random
import subprocess
import tempfile
from pathlib import Path

import modal
from elbows_learn.deploy.flux.server import ROOT
from varied_cloud import HERE, SCRIPTS, image, volume

app = modal.App("elbows-so101-dagger")
runtime = image.add_local_python_source("varied_cloud")
for name in ("varied_eval", "dagger_collect"):
    runtime = runtime.add_local_file(HERE / f"{name}.py", f"{SCRIPTS}/{name}.py")
DATASET = "so101-varied-placements-cloud-v1"
BASE = "runs/so101-varied-bc-v1/policy.pt"
RUN = "so101-dagger-v1"
PYTHON = f"{ROOT}/.venv/bin/python"


@app.function(image=runtime, volumes={"/data": volume}, cpu=2, memory=4096, max_containers=20, timeout=5400, retries=1)
def generate(run, checkpoint, parents, shard, quota):
    dest = Path("/data") / run / "pairs" / f"{shard:02d}"
    dest.mkdir(parents=True, exist_ok=True)
    config = json.dumps(
        {"sha256": hashlib.sha256(checkpoint).hexdigest(), "parents": [p["seed"] for p in parents], "quota": quota},
        sort_keys=True,
    )
    meta = dest / "config.json"
    if meta.exists() and meta.read_text() != config:
        raise ValueError("Existing shard belongs to a different run")
    meta.write_text(config)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        (tmp / "base.pt").write_bytes(checkpoint)
        (tmp / "parents.json").write_text(json.dumps(parents))
        subprocess.run(
            [
                PYTHON,
                f"{SCRIPTS}/dagger_collect.py",
                str(tmp / "parents.json"),
                str(tmp / "base.pt"),
                str(shard),
                str(dest),
                str(quota),
            ],
            check=True,
        )
    volume.commit()
    return [json.loads(l) for l in (dest / "attempts.jsonl").read_text().splitlines()]


@app.local_entrypoint()
def main(run: str = RUN, base: str = BASE, pairs_per_shard: int = 2):
    if not 1 <= pairs_per_shard <= 10:
        raise ValueError("Choose 1 to 10 pairs per shard")
    root = Path("runs") / run
    root.mkdir(exist_ok=True, parents=True)
    source = json.loads((Path("runs") / DATASET / "manifest.json").read_text())
    weights = Path(base).read_bytes()
    rng = random.Random(20261214)
    jobs = []
    for n in range(1, 6):
        parents = sorted(
            (r for r in source if r["split"] == "train" and r["status"] == "placed" and len(r["objects"]) == n),
            key=lambda r: r["seed"],
        )
        rng.shuffle(parents)
        for i in range(4):
            jobs.append((run, weights, parents[i::4], 4 * (n - 1) + i, pairs_per_shard))
    records = [r for batch in generate.starmap(jobs) for r in batch]
    accepted = [r for r in records if r["status"] == "accepted"]
    if len(accepted) != len(jobs) * pairs_per_shard or len({r["seed"] for r in records}) != len(records):
        raise ValueError("Incomplete or overlapping DAgger shards")
    (root / "collection.json").write_text(json.dumps(records, indent=2) + "\n")
    print("Verified pairs", len(accepted), "from", len(records), "attempts", flush=True)
