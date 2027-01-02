"""Run the matched arm-noise comparison on Modal, keeping checkpoints on elbows-rl-runs."""

import argparse
from pathlib import Path

import modal
from composition_modal import LOCAL_CACHE, SCRIPTS, kernel_cache, runs, runtime

app = modal.App("elbows-so101-arm-exploration")
SOURCE = "so101-width-1230a"


@app.function(
    image=runtime,
    gpu="L4",
    cpu=3,
    max_containers=4,
    timeout=1800,
    volumes={"/runs": runs, "/cache": kernel_cache},
    serialized=True,
)
def execute(name: str, variant: str, seed: int) -> str:
    import os
    import shutil
    import subprocess
    import sys

    src = Path("/runs/capacity") / SOURCE
    out = Path("/runs/exploration") / name / variant
    cache = Path("/cache/so101-composition")
    if cache.exists():
        shutil.copytree(cache, LOCAL_CACHE, dirs_exist_ok=True)
    os.environ["OMP_NUM_THREADS"] = "1"
    try:
        subprocess.run(
            [sys.executable, "-u", f"{SCRIPTS}/exploration_train.py", str(src), str(out), variant, "--seed", str(seed)],
            check=True,
        )
    finally:
        runs.commit()
    return variant


def fetch(folder, variant, weights):
    out = folder / variant
    out.mkdir(parents=True, exist_ok=True)
    files = ["config.json", "train.jsonl", "test.jsonl"]
    if variant == "base":
        files.append("warm.jsonl")
    if weights:
        files.append("final.pt")
    for f in files:
        (out / f).write_bytes(b"".join(runs.read_file(f"exploration/{folder.name}/{variant}/{f}")))
    print("Fetched", variant, flush=True)


if __name__ == "__main__":
    import sys

    from composition_modal import HERE

    sys.path.insert(0, str(HERE))
    from exploration_train import SWEEP, TRAIN

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--variants", nargs="+", choices=SWEEP, default=list(SWEEP))
    parser.add_argument("--seed", type=int, default=TRAIN)
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--weights", action="store_true")
    args = parser.parse_args()
    if not args.out.name or args.out.name.startswith("."):
        parser.error("Choose a fresh run name")
    if args.fetch:
        for variant in args.variants:
            fetch(args.out, variant, args.weights)
    else:
        with modal.enable_output(), app.run(detach=True):
            jobs = [(args.out.name, v, args.seed) for v in args.variants]
            for v in execute.starmap(jobs, order_outputs=False):
                fetch(args.out, v, args.weights)
