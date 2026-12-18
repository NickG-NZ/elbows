"""Generate matched two-target demonstrations and evaluate policies trained by varied_cloud."""

import json
import subprocess
import tempfile
from pathlib import Path

import modal
from elbows_learn.deploy.flux.server import ROOT
from varied_cloud import HERE, SCRIPTS, image, volume

app = modal.App("elbows-so101-target-conditioning")
runtime = image.add_local_python_source("varied_cloud")
for module in ("target_pairs", "target_pair_eval", "varied_eval"):
    runtime = runtime.add_local_file(HERE / f"{module}.py", f"{SCRIPTS}/{module}.py")
DATASET = "so101-target-pairs-cloud-v1"


@app.function(
    image=runtime,
    volumes={"/data": volume},
    cpu=2,
    memory=3072,
    max_containers=44,
    retries=1,
    timeout=2400,
    scaledown_window=5,
)
def generate(dataset, source, split, slot):
    volume.reload()
    root = Path("/data") / dataset
    subprocess.run(
        [
            f"{ROOT}/.venv/bin/python",
            f"{SCRIPTS}/target_pairs.py",
            str(Path("/data") / source),
            str(root),
            "--split",
            split,
            "--slot",
            str(slot),
        ],
        cwd=SCRIPTS,
        check=True,
    )
    volume.commit()
    rows = json.loads((root / split / f"pair-{slot}.json").read_text())
    return rows, [(root / split / r["file"]).read_bytes() for r in rows]


@app.function(image=runtime, volumes={"/data": volume}, cpu=1, timeout=600)
def publish(dataset, rows):
    volume.reload()
    root = Path("/data") / dataset
    for r in rows:
        if not (root / r["split"] / r["file"]).is_file():
            raise FileNotFoundError(r["file"])
    (root / "manifest.json").write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")
    volume.commit()


@app.function(image=runtime, cpu=2, memory=3072, max_containers=36, timeout=1800, retries=1, scaledown_window=3)
def evaluate(weights, pair):
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        ckpt = folder / "policy.pt"
        ckpt.write_bytes(weights)
        (folder / "pair.json").write_text(json.dumps(pair))
        subprocess.run(
            [f"{ROOT}/.venv/bin/python", f"{SCRIPTS}/target_pair_eval.py", "--one-pair", str(folder)],
            cwd=SCRIPTS,
            check=True,
        )
        return json.loads((folder / "scores.json").read_text()), {f.name: f.read_bytes() for f in folder.glob("*.mp4")}


@app.local_entrypoint()
def main(
    phase: str = "collect",
    dataset: str = DATASET,
    source: str = "so101-soft-fin-dual-v1",
    output: str = "runs/so101-target-cue-bc-v1",
):
    from target_pairs import QUOTAS
    from varied_bc import GOAL_CUES

    dest = Path("runs") / dataset
    runs = Path(output)
    if phase == "collect":
        import numpy as np

        jobs = [(dataset, source, s, i) for s, n in QUOTAS.items() for i in range(n)]
        np.random.default_rng(42).shuffle(jobs)
        all_rows = []
        for rows, clips in generate.starmap(jobs, order_outputs=False):
            for r, clip in zip(rows, clips, strict=True):
                path = dest / r["split"] / r["file"]
                path.parent.mkdir(exist_ok=True, parents=True)
                tmp = path.with_suffix(".tmp")
                tmp.write_bytes(clip)
                tmp.replace(path)
            all_rows.extend(rows)
            print(f"{len(all_rows) // 2}/{len(jobs)} verified pairs", flush=True)
        all_rows.sort(key=lambda r: (r["split"], r["pair_slot"], r["target"]))
        if len(all_rows) != 2 * len(jobs) or len({r["seed"] for r in all_rows}) != len(jobs):
            raise ValueError("Incomplete or duplicate paired scenes")
        publish.remote(dataset, all_rows)
        (dest / "manifest.json").write_text(json.dumps(all_rows, indent=2, allow_nan=False) + "\n")
    elif phase == "eval":
        from collections import defaultdict

        from target_pair_eval import summarize

        pairs = defaultdict(list)
        for r in json.loads((dest / "manifest.json").read_text()):
            if r["split"] == "test":
                pairs[r["seed"]].append(r)
        weights = {m: (runs / m / "policy.pt").read_bytes() for m in GOAL_CUES}
        results = defaultdict(list)
        jobs = [(weights[m], pair) for pair in pairs.values() for m in GOAL_CUES]
        for i, ((m, rows), clips) in enumerate(evaluate.starmap(jobs, order_outputs=False), start=1):
            results[m].extend(rows)
            for name, clip in clips.items():
                (runs / m / name).write_bytes(clip)
            print(f"{i}/{len(jobs)} paired rollouts", flush=True)
        summary = {}
        for m, rows in results.items():
            if len({(r["seed"], r["target"]) for r in rows}) != 2 * len(pairs):
                raise ValueError("Incomplete paired evaluation")
            rows.sort(key=lambda r: (r["seed"], r["target"]))
            (runs / m / "closed-loop-test.json").write_text(json.dumps(rows, indent=2) + "\n")
            summary[m] = summarize(rows)
        (runs / "comparison.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(json.dumps(summary, indent=2), flush=True)
    else:
        raise ValueError("Choose collect or eval")
