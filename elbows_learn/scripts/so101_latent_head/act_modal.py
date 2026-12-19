"""Train and score ACT with the masked, dual-camera placement dataset on Modal."""

import json
import tempfile
from pathlib import Path

import modal

PROJECT = Path("/opt/act")
SCRIPTS = PROJECT / "elbows_learn/scripts/so101_latent_head"
HERE = Path(__file__).resolve().parent if modal.is_local() else SCRIPTS
REPO = HERE.parents[2]
app = modal.App("elbows-so101-act")
volume = modal.Volume.from_name("elbows-so101-varied-placements")
DATASET = "so101-target-pairs-cloud-v1"
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libgl1", "libosmesa6", "ffmpeg")
    .uv_pip_install("lerobot==0.7.0", "mujoco==4.0.1", "imageio[ffmpeg]>=2.34", "jaxtyping>=0.2.36")
    .run_commands(
        'python -c "from torchvision.models import ResNet18_Weights; ResNet18_Weights.IMAGENET1K_V1.get_state_dict(progress=False,check_hash=True)"'
    )
    .env(
        {
            "PYTHONPATH": f"/opt/elbows:{SCRIPTS}",
            "MUJOCO_GL": "osmesa",
            "PYOPENGL_PLATFORM": "osmesa",
            "LP_NUM_THREADS": "1",
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
        }
    )
    .add_local_dir(REPO / "elbows_sim/src/elbows_sim", "/opt/elbows/elbows_sim", ignore=["**/__pycache__/**"])
    .add_local_dir(REPO / "elbows_learn/src/elbows_learn", "/opt/elbows/elbows_learn", ignore=["**/__pycache__/**"])
    .add_local_file(REPO / "hardware/setups/so101/setup.toml", str(PROJECT / "hardware/setups/so101/setup.toml"))
)
for module in (
    "act_policy",
    "act_train",
    "act_eval",
    "target_pair_eval",
    "varied_eval",
    "varied_bc",
    "varied_pickup",
    "placement_replay",
    "placement",
    "scripted_expert",
    "rollout",
):
    image = image.add_local_file(HERE / f"{module}.py", str(SCRIPTS / f"{module}.py"))


@app.function(image=image, volumes={"/data": volume}, gpu="H100", cpu=4, memory=32768, timeout=7200, scaledown_window=2)
def fit(dataset, run, steps, batch_size, chunk_size, seed):
    from act_train import train

    volume.reload()
    dest = Path("/data") / run
    if dest.exists():
        raise FileExistsError(dest)
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix=f".{run}-") as tmp:
        staged = Path(tmp) / "checkpoint"
        train(
            Path("/data") / dataset,
            staged,
            steps=steps,
            batch_size=batch_size,
            chunk_size=chunk_size,
            seed=seed,
            device="cuda",
        )
        staged.rename(dest)
    volume.commit()
    return json.loads((dest / "training.json").read_text())


@app.function(
    image=image, volumes={"/data": volume}, cpu=2, memory=6144, max_containers=12, timeout=2400, scaledown_window=2
)
def score_pair(dataset, run, seed, ensemble):
    from act_eval import score

    volume.reload()
    return score(Path("/data") / dataset, Path("/data") / run / "policy.pt", ensemble=ensemble, seed=seed)


@app.local_entrypoint()
def main(
    phase: str = "all",
    run: str = "so101-act-mask-v1",
    dataset: str = DATASET,
    steps: int = 3000,
    batch_size: int = 32,
    chunk_size: int = 100,
    seed: int = 42,
    latest: bool = False,
    ensemble_coeff: float = 0.01,
):
    if phase not in ("train", "eval", "all") or any(
        not name or name in (".", "..") or Path(name).name != name for name in (run, dataset)
    ):
        raise ValueError("Use phase train/eval/all and simple run and dataset directory names")
    dest = Path("runs") / run
    dest.mkdir(parents=True, exist_ok=True)
    if phase in ("train", "all"):
        metrics = fit.remote(dataset, run, steps, batch_size, chunk_size, seed)
        (dest / "training.json").write_text(json.dumps(metrics, indent=2) + "\n")
        # Stream via the volume API; model weights exceed the Modal function return size.
        tmp = dest / "policy.pt.partial"
        with tmp.open("wb") as f:
            for part in volume.read_file(f"{run}/policy.pt"):
                f.write(part)
        tmp.replace(dest / "policy.pt")
    if phase in ("eval", "all"):
        from act_eval import report

        raw = b"".join(volume.read_file(f"{dataset}/manifest.json"))
        requests = [r for r in json.loads(raw) if r["split"] == "test"]
        if not requests:
            raise ValueError("No test requests in dataset")
        seeds = sorted({r["seed"] for r in requests})
        coeff = None if latest else ensemble_coeff
        results = []
        for pair in score_pair.starmap([(dataset, run, s, coeff) for s in seeds], order_outputs=False):
            results.extend(pair)
            print(f"{len(results)}/{len(requests)} scored", flush=True)
        if {(r["seed"], r["target"]) for r in requests} != {(r["seed"], r["target"]) for r in results}:
            raise ValueError("Incomplete test evaluation")
        scored = report(results, coeff)
        label = "latest" if coeff is None else f"ensemble-{coeff:g}"
        (dest / f"closed-loop-{label}.json").write_text(json.dumps(scored, indent=2, allow_nan=False) + "\n")
        print(scored["summary"], flush=True)
