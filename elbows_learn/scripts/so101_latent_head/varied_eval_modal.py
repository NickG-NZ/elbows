"""Evaluate the trained camera controller against held-out scenes and paired target edits."""

import json
import subprocess
import tempfile
from pathlib import Path

import modal
from elbows_learn.deploy.flux.server import ROOT
from varied_cloud import HERE, SCRIPTS, image, volume

app = modal.App("elbows-so101-varied-placement-eval")
runtime = image.add_local_python_source("varied_cloud").add_local_file(
    HERE / "varied_eval.py", f"{SCRIPTS}/varied_eval.py"
)


@app.function(
    image=runtime, volumes={"/data": volume}, cpu=2, memory=4096, max_containers=10, timeout=1200, scaledown_window=2
)
def evaluate(dataset, seed, checkpoint, paired, clip, stride, handoff):
    records = json.loads((Path("/data") / dataset / "manifest.json").read_text())
    case = next(r for r in records if r["seed"] == seed)
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        (out / "case.json").write_text(json.dumps(case))
        (out / "model.pt").write_bytes(checkpoint)
        subprocess.run(
            [
                f"{ROOT}/.venv/bin/python",
                f"{SCRIPTS}/varied_eval.py",
                str(out / "case.json"),
                str(out / "model.pt"),
                tmp,
                str(int(paired)),
                str(int(clip)),
                str(stride),
                str(Path("/data") / dataset / case["split"] / case["file"]),
                handoff,
            ],
            check=True,
        )
        return (out / "scores.json").read_text(), (out / "rollout.mp4").read_bytes() if clip else None


@app.local_entrypoint()
def main(
    dataset: str = "so101-varied-placements-cloud-v1",
    policy: str = "runs/so101-varied-bc-v1",
    manifest: str = "runs/so101-varied-placements-cloud-v1/manifest.json",
    split: str = "test",
    stride: int = 4,
    handoff: str = "start",
    originals_only: bool = False,
):
    if split not in ("validation", "test") or stride not in (1, 4, 8):
        raise ValueError("Choose validation/test scenes and a stride of 1, 4, or 8")
    if handoff not in ("start", "grasp", "lift", "open") or (handoff != "start" and split != "validation"):
        raise ValueError("Use validation for expert-prefix diagnostics at grasp, lift, or open")
    root = Path(policy)
    records = json.loads(Path(manifest).read_text())
    seeds = sorted(r["seed"] for r in records if r["split"] == split and r["status"] == "placed")
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Expected distinct verified scenes in the selected split")
    if not originals_only and len(seeds) != 20:
        raise ValueError("The paired benchmark expects 20 scenes. Use --originals-only to score a full dataset split.")
    weights = (root / "policy.pt").read_bytes()
    # Two preselected paired scenes per object count; retain every original test result.
    jobs = [
        (
            dataset,
            seed,
            weights,
            split == "test" and not originals_only and i % 4 < 2,
            split == "test" and i in (0, 8),
            stride,
            handoff,
        )
        for i, seed in enumerate(seeds)
    ]
    reports = []
    for raw, video in evaluate.starmap(jobs):
        report = json.loads(raw)
        reports.append(report)
        placed = report["results"]["original"]["policy"]["placed"]
        print(f"{len(reports)}/{len(jobs)} scenes scored, scene {report['seed']} placed={placed}", flush=True)
        if video:
            (root / f"policy-{report['seed']}.mp4").write_bytes(video)
    suffix = "" if handoff == "start" else f"-from-{handoff}"
    if originals_only:
        suffix += "-originals"
    (root / f"closed-loop-{split}-stride{stride}{suffix}.json").write_text(
        json.dumps(reports, indent=2, allow_nan=False) + "\n"
    )
