"""Generate geometric correction labels and run the mask-conditioned servo experiment on Modal."""

import json
import os
import subprocess
from pathlib import Path

import modal
from elbows_learn.deploy.flux.server import ROOT
from varied_cloud import HERE, SCRIPTS, image, volume

app = modal.App("elbows-so101-grasp-correction")
runtime = image.add_local_python_source("varied_cloud").add_local_file(
    HERE / "grasp_correction.py", f"{SCRIPTS}/grasp_correction.py"
)
train_runtime = runtime.add_local_file(HERE / "grasp_correction_train.py", f"{SCRIPTS}/grasp_correction_train.py")
eval_runtime = train_runtime.add_local_file(HERE / "grasp_correction_eval.py", f"{SCRIPTS}/grasp_correction_eval.py")
eval_runtime = eval_runtime.add_local_file(HERE / "varied_eval.py", f"{SCRIPTS}/varied_eval.py")
shift_runtime = eval_runtime.add_local_file(HERE / "grasp_correction_shift.py", f"{SCRIPTS}/grasp_correction_shift.py")
DATA = "/data/so101-target-pairs-cloud-v1"
OUT = "/data/so101-grasp-correction-v1"
SHARDS = 16


def launch(script, *args):
    subprocess.run(
        [f"{ROOT}/.venv/bin/python", f"{SCRIPTS}/{script}.py", *map(str, args)],
        cwd=SCRIPTS,
        env={**os.environ, "HF_HUB_OFFLINE": "0", "HF_HUB_DISABLE_XET": "1", "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1"},
        check=True,
    )


@app.function(
    image=runtime, volumes={"/data": volume}, cpu=2, memory=3072, max_containers=16, timeout=1800, scaledown_window=2
)
def collect(shard):
    volume.reload()
    launch("grasp_correction", DATA, OUT, shard, SHARDS)
    volume.commit()
    return shard


@app.function(
    image=train_runtime, volumes={"/data": volume}, gpu="L40S", cpu=4, memory=16384, timeout=1800, scaledown_window=2
)
def fit():
    volume.reload()
    launch("grasp_correction_train", OUT)
    volume.commit()
    return {p.name: p.read_bytes() for p in Path(OUT).iterdir() if p.suffix == ".pt" or p.name == "training.json"}


@app.function(
    image=eval_runtime,
    volumes={"/data": volume},
    gpu="L40S",
    cpu=2,
    memory=8192,
    timeout=1800,
    max_containers=4,
    scaledown_window=2,
)
def score(shard, approach_weights):
    volume.reload()
    # Container-local checkpoint avoids races on the shared data volume.
    ckpt = Path("/tmp/so101-approach.pt")
    ckpt.write_bytes(approach_weights)
    launch("grasp_correction_eval", DATA, OUT, shard, 4)
    f = Path(OUT) / f"rollout-{shard:02d}.json"
    volume.commit()
    return json.loads(f.read_text())


@app.function(
    image=shift_runtime, volumes={"/data": volume}, gpu="L40S", cpu=2, memory=8192, timeout=1800, scaledown_window=2
)
def shift():
    volume.reload()
    launch("grasp_correction_shift", DATA, OUT)
    volume.commit()
    return (Path(OUT) / "shifted.json").read_bytes()


@app.local_entrypoint()
def main(phase: str = "all"):
    if phase not in {"collect", "train", "eval", "shift", "all"}:
        raise ValueError("Use collect, train, eval, shift or all")
    dest = Path("runs") / Path(OUT).name
    dest.mkdir(exist_ok=True, parents=True)
    if phase in ("all", "collect"):
        for shard in collect.map(range(SHARDS), order_outputs=False):
            print(f"Completed data shard {shard}", flush=True)
    if phase in ("all", "train"):
        for name, data in fit.remote().items():
            (dest / name).write_bytes(data)
    if phase in ("all", "eval"):
        from collections import defaultdict

        import numpy as np
        from grasp_correction_eval import summarize

        modes = defaultdict(list)
        latency = []
        integration = defaultdict(list)
        weights = Path("runs/so101-target-cue-bc-v1/mask/policy.pt").read_bytes()
        for result in score.starmap([(i, weights) for i in range(4)], order_outputs=False):
            for trial in result["full_approach"]:
                integration[trial["mode"]].append(trial)
            for r in result["rows"]:
                modes[r["mode"]].append(r)
            latency.extend(result["forward_ms"])
        summary = {}
        liftrates = {}
        starts = {}
        for name, rows in modes.items():
            rows.sort(key=lambda r: (r["seed"], r["target"], r["perturbation"]))
            keys = {(r["seed"], r["target"], r["perturbation"]) for r in rows}
            if len(keys) != 96 or len(rows) != 96:
                raise ValueError("Incomplete closed-loop evaluation")
            starts[name] = [(r["seed"], r["target"], r["perturbation"], r["before"]) for r in rows]
            summary[name] = summarize(rows)
            by_layout = defaultdict(list)
            for r in rows:
                by_layout[r["seed"]].append(float(r["lifted"]))
            liftrates[name] = np.array([np.mean(v) for _, v in sorted(by_layout.items())])
        if len(modes) != 5 or any(s != starts["hold"] for s in starts.values()):
            raise ValueError("Unmatched evaluation starts")
        sampled = np.random.default_rng(42).integers(0, 12, size=(5000, 12))
        comparisons = {}
        for other in ("hold", "cue_and_joints", "dino_96", "oracle"):
            delta = liftrates["dino_192"] - liftrates[other]
            comparisons[other] = [float(delta.mean()), *np.quantile(delta[sampled].mean(1), [0.025, 0.975]).tolist()]
        (dest / "rollouts.json").write_text(json.dumps(modes, allow_nan=False) + "\n")
        report = {
            "modes": summary,
            "full_approach": {
                mode: {
                    "requests": len(trials),
                    "closed": sum(t["handoff_tick"] is not None for t in trials),
                    "lifts": sum(t["lifted"] for t in trials),
                }
                for mode, trials in integration.items()
            },
            "large_head_paired_lift_difference_and_layout_bootstrap_95pct": comparisons,
            "two_camera_forward_l40s_ms": {
                "median": float(np.median(latency)),
                "p95": float(np.percentile(latency, 95)),
            },
        }
        for trials in integration.values():
            if len({(r["seed"], r["target"]) for r in trials}) != 24:
                raise ValueError("Incomplete from-reset evaluation")
        (dest / "full-approach.json").write_text(json.dumps(integration, allow_nan=False) + "\n")
        (dest / "evaluation.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        print(json.dumps(report), flush=True)
    if phase in ("all", "shift"):
        (dest / "shifted.json").write_bytes(shift.remote())
