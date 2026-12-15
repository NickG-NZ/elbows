"""Train a matched DAgger-style comparison, then evaluate each frozen policy at 30 Hz."""

import hashlib
import json
import random
import subprocess
import tempfile
from pathlib import Path

import modal
from elbows_learn.deploy.flux.server import ROOT
from varied_cloud import HERE, SCRIPTS, image, volume

app = modal.App("elbows-so101-dagger-comparison")
runtime = image.add_local_python_source("varied_cloud")
for name in ("varied_eval", "dagger_collect", "dagger_score", "dagger_fit"):
    runtime = runtime.add_local_file(HERE / f"{name}.py", f"{SCRIPTS}/{name}.py")
DATASET = "so101-varied-placements-cloud-v1"
PYTHON = f"{ROOT}/.venv/bin/python"


@app.function(image=runtime, cpu=2, memory=4096, max_containers=20, timeout=1800, retries=1)
def heldout(shard):
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run([PYTHON, f"{SCRIPTS}/dagger_score.py", "fresh", str(shard)], cwd=tmp, check=True)
        return json.loads((Path(tmp) / "result.json").read_text())


@app.function(image=runtime, volumes={"/data": volume}, gpu="H100", cpu=4, memory=32768, timeout=3600)
def fit(run, weights):
    volume.reload()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "base.pt").write_bytes(weights)
        dest = root / "models"
        subprocess.run(
            [PYTHON, f"{SCRIPTS}/dagger_fit.py", f"/data/{run}", f"/data/{DATASET}", str(root / "base.pt"), str(dest)],
            check=True,
        )
        return {p.name: p.read_bytes() for p in dest.iterdir()}


@app.function(image=runtime, cpu=2, memory=4096, max_containers=20, timeout=1800, retries=1)
def assess(scene, weights, method):
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "scene.json").write_text(json.dumps(scene))
        for name, data in weights.items():
            (root / f"{name}.pt").write_bytes(data)
        subprocess.run([PYTHON, f"{SCRIPTS}/dagger_score.py", method], cwd=tmp, check=True)
        result = json.loads((root / "result.json").read_text())
        clip = root / "rollout.mp4"
        video = clip.read_bytes() if clip.exists() and result["correction"]["policy"]["placed"] else None
        return result, video


def write_json(path, obj):
    partial = path.with_suffix(".partial")
    partial.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    partial.replace(path)


@app.local_entrypoint()
def main(mode: str = "baseline", run: str = "so101-dagger-v1", base: str = "runs/so101-varied-bc-v1/policy.pt"):
    if mode not in ("baseline", "compare", "recovery", "training-recovery", "clip"):
        raise ValueError("Choose baseline, compare, recovery, training-recovery or clip")
    root = Path("runs") / run
    root.mkdir(exist_ok=True, parents=True)
    old = Path(base).read_bytes()
    manifest = json.loads((Path("runs") / DATASET / "manifest.json").read_text())
    val = [r for r in manifest if r["split"] == "validation" and r["status"] == "placed"]
    path = root / "fresh-scenes.json"
    if not path.is_file():
        if mode != "baseline":
            raise ValueError("Freeze the fresh benchmark before training")
        write_json(path, list(heldout.map(range(20))))
    fresh = json.loads(path.read_text())
    if (
        len(fresh) != 20
        or len({r["seed"] for r in fresh}) != 20
        or {r["seed"] for r in fresh} & {r["seed"] for r in manifest}
    ):
        raise ValueError("Fresh scene overlap")
    if mode == "clip":
        records = json.loads((root / "closed-loop-fresh-correction.json").read_text())
        clips = [root / f"correction-fresh-{r['seed']}.mp4" for r in records if r["policy"]["placed"]]
        if any(not p.is_file() for p in clips):
            raise FileNotFoundError("Scored success video is missing")
        print(clips[0] if clips else "No complete fresh placement")
        return
    if mode in ("recovery", "training-recovery"):
        weights = {
            "base": old,
            **{arm: (root / "models" / f"{arm}.pt").read_bytes() for arm in ("ordinary", "correction")},
        }
        scenes = fresh
        split = "fresh"
        if mode == "training-recovery":
            import numpy as np

            split = "train"
            scenes = []
            rng = random.Random(20261214)
            rows = [r for r in json.loads((root / "collection.json").read_text()) if r["status"] == "accepted"]
            for count in range(1, 6):
                stratum = sorted((r for r in rows if r["count"] == count), key=lambda r: r["seed"])
                for r in rng.sample(stratum, min(4, len(stratum))):
                    [path] = (root / "pairs").glob(f"*/{r['seed']}-correction.npz")
                    with np.load(path) as data:
                        ref = {"tick": r["tick"], "xy_mm": r["xy_mm"], "q": data["robot"][0, -1, :6].tolist()}
                    scenes.append({**r["scene"], "recorded_handoff": ref})
        reports = [record for record, _ in assess.starmap((scene, weights, "recovery") for scene in scenes)]
        write_json(root / f"matched-recovery-{split}.json", reports)
        return
    weights = {"base": old}
    if mode == "compare":
        if not (root / "collection.json").is_file():
            raise ValueError("Finish paired collection before fitting")
        dest = root / "models"
        if not dest.is_dir():
            trained = fit.remote(run, old)
            with tempfile.TemporaryDirectory(dir=root) as tmp:
                staged = Path(tmp) / "models"
                staged.mkdir()
                for name, content in trained.items():
                    (staged / name).write_bytes(content)
                staged.rename(dest)
        expected_seeds = {
            r["seed"] for r in json.loads((root / "collection.json").read_text()) if r["status"] == "accepted"
        }
        for arm in ("ordinary", "correction"):
            report = json.loads((dest / f"{arm}-fit.json").read_text())
            if (
                report["source_sha256"] != hashlib.sha256(old).hexdigest()
                or set(report["scene_seeds"]) != expected_seeds
            ):
                raise ValueError("Saved model belongs to a different checkpoint or paired collection")
        weights = {"base-repeat": old, **{arm: (dest / f"{arm}.pt").read_bytes() for arm in ("ordinary", "correction")}}
    hashes = {name: hashlib.sha256(content).hexdigest() for name, content in weights.items()}
    cache = root / "scores"
    cache.mkdir(exist_ok=True)
    for split, scenes in (("fresh", fresh), ("validation", val)):
        remaining = []
        groups = {}
        video_mode = mode == "compare" and split == "fresh"
        method = "group-video" if video_mode else "group"
        for scene in scenes:
            path = cache / f"group-{mode}-{split}-{scene['seed']}.json"
            if path.exists() and (record := json.loads(path.read_text()))["hashes"] == hashes:
                result = record["result"]
                needs_clip = video_mode and result["correction"]["policy"]["placed"]
                if not needs_clip or (root / f"correction-fresh-{scene['seed']}.mp4").is_file():
                    groups[scene["seed"]] = result
                    continue
            remaining.append((scene, path))
        jobs = [(scene, weights, method) for scene, _ in remaining]
        for (scene, path), (result, video) in zip(remaining, assess.starmap(jobs), strict=True):
            if any(r["seed"] != scene["seed"] or r["policy"]["expert_prefix_ticks"] != 0 for r in result.values()):
                raise ValueError("Unexpected scored scene or expert intervention")
            if video:
                (root / f"correction-fresh-{scene['seed']}.mp4").write_bytes(video)
            groups[scene["seed"]] = result
            write_json(path, {"hashes": hashes, "result": result})
            print(split, scene["seed"], {arm: r["policy"]["placed"] for arm, r in result.items()}, flush=True)
        for arm in weights:
            group = [{**groups[s["seed"]][arm], "sha256": hashes[arm]} for s in scenes]
            if len(group) != 20:
                raise ValueError("Incomplete evaluation")
            write_json(root / f"closed-loop-{split}-{arm}.json", group)
            print(arm, split, "placements", sum(r["policy"]["placed"] for r in group), "of", len(group), flush=True)
