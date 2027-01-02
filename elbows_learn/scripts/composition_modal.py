"""Run the SO-101 reverse curriculum on one Modal GPU and keep the results in elbows-rl-runs."""

import argparse
import json
from pathlib import Path

import modal
from mjwarp_modal import LOCAL_CACHE, ROOT, image, kernel_cache, runs

HERE = Path(__file__).resolve().parent / "so101_reactive_execution"
SCRIPTS = "/opt/elbows/elbows_learn/scripts/so101_reactive_execution"
INTERVENTION = "autoresearch/tasks/so101-intervention/intervention.py"
app = modal.App("elbows-so101-composition")
runtime = image.add_local_dir(HERE, SCRIPTS, ignore=["**/__pycache__/**"]).add_local_file(
    ROOT / INTERVENTION, f"/opt/elbows/{INTERVENTION}"
)


@app.function(
    image=runtime, gpu="L4", cpu=4, timeout=2400, volumes={"/runs": runs, "/cache": kernel_cache}, serialized=True
)
def execute(name: str, config: bytes, weights: bytes, options: list[str]) -> list[str]:
    import os
    import shutil
    import subprocess
    import sys

    out = Path("/runs/composition") / name
    warm = Path("/tmp/clone")
    warm.mkdir(exist_ok=True)
    (warm / "warm.pt").write_bytes(weights)
    (warm / "config.json").write_bytes(config)
    cache = Path("/cache/so101-composition")
    source = cache if cache.exists() else Path("/cache/kernels")
    if source.exists():
        shutil.copytree(source, LOCAL_CACHE, dirs_exist_ok=True)
    os.environ["OMP_NUM_THREADS"] = "1"
    try:
        subprocess.run(
            [
                sys.executable,
                "-u",
                f"{SCRIPTS}/composition_train.py",
                "--warm",
                str(warm),
                "--out",
                str(out),
                "--mjwarp",
                *options,
            ],
            check=True,
        )
        (out / "warm.json").write_bytes(config)
    finally:
        runs.commit()
        # Never replace shared kernels another run may still be using.
        if Path(LOCAL_CACHE).exists():
            for file in Path(LOCAL_CACHE).rglob("*"):
                target = cache / file.relative_to(LOCAL_CACHE)
                if file.is_file() and not target.exists():
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(file, target)
            kernel_cache.commit()
    return [p.name for p in out.iterdir() if p.is_file()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--warm", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--cycles", type=int, default=6)
    parser.add_argument("--count", type=int, default=64)
    parser.add_argument("--seed", type=int, default=60001)
    parser.add_argument("--lr", type=float, default=1e-6)
    parser.add_argument("--std", type=float, default=0.003)
    parser.add_argument("--from-reset", action="store_true", help="Control run with no assisted prefixes")
    parser.add_argument("--gate-nominal", action="store_true", help="Withhold nominal credit on failed protection")
    args = parser.parse_args()
    options = [] if args.from_reset else ["--reverse"]
    if args.gate_nominal:
        options.append("--gate-nominal")
    for key in ("cycles", "count", "seed", "lr", "std"):
        options.extend([f"--{key}", str(getattr(args, key))])
    name = args.out.name
    if not name or name.startswith("."):
        parser.error("Expected a run name")
    if args.fetch:
        files = [Path(entry.path).name for entry in runs.listdir(f"composition/{name}")]
    else:
        if args.warm is None or args.out.exists():
            parser.error("Provide --warm and a new output directory")
        config = (args.warm / "config.json").read_bytes()
        if json.loads(config)["fold"] != 0:
            parser.error("Expected a fold 0 clone")
        weights = (args.warm / "warm.pt").read_bytes()
        with modal.enable_output(), app.run(detach=True):
            files = execute.remote(name, config, weights, options)
    args.out.mkdir(parents=True, exist_ok=True)
    for filename in files:
        (args.out / filename).write_bytes(b"".join(runs.read_file(f"composition/{name}/{filename}")))
    print(f"Fetched {args.out}")


if __name__ == "__main__":
    main()
