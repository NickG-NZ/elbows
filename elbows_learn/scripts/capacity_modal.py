"""Run the three shared SO-101 capacity pilots on Modal with separate output paths."""

import argparse
from pathlib import Path

import modal
from composition_modal import LOCAL_CACHE, SCRIPTS, kernel_cache, runs, runtime

app = modal.App("elbows-so101-capacity")
SIZES = ("small", "medium", "large")


@app.function(
    image=runtime, gpu="L4", cpu=4, timeout=1800, volumes={"/runs": runs, "/cache": kernel_cache}, serialized=True
)
def execute(name: str, size: str, phase: str) -> str:
    import os
    import shutil
    import subprocess
    import sys

    folder = Path("/runs/capacity") / name
    os.environ["OMP_NUM_THREADS"] = "1"
    if phase == "fit":
        options = ["--data", str(folder / "shared.pt")]
    else:
        source = Path("/cache/so101-composition")
        if source.exists():
            shutil.copytree(source, LOCAL_CACHE, dirs_exist_ok=True)
        options = []
    try:
        subprocess.run(
            [sys.executable, "-u", f"{SCRIPTS}/capacity_{phase}.py", str(folder), size, *options], check=True
        )
    finally:
        runs.commit()
    return size


def fetch(out: Path, size: str, phase: str):
    path = f"capacity/{out.name}/{size}"
    (out / size).mkdir(parents=True, exist_ok=True)
    files = ("fit.json", "warm.pt") if phase == "fit" else ("ppo.json", "train.jsonl", "final.pt")
    for filename in files:
        payload = b"".join(runs.read_file(f"{path}/{filename}"))
        (out / size / filename).write_bytes(payload)
    print("Fetched", size, phase, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("phase", choices=("fit", "train"))
    parser.add_argument("--data", type=Path)
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--sizes", choices=SIZES, nargs="+", default=SIZES)
    args = parser.parse_args()
    if not args.out.name or args.out.name.startswith("."):
        parser.error("Choose a unique directory name")
    if args.fetch:
        for size in args.sizes:
            fetch(args.out, size, args.phase)
    else:
        if args.data:
            if args.phase != "fit":
                parser.error("--data is used for the first fit only")
            with runs.batch_upload() as batch:
                batch.put_file(args.data, f"/capacity/{args.out.name}/shared.pt")
        with modal.enable_output(), app.run(detach=True):
            jobs = [(args.out.name, size, args.phase) for size in args.sizes]
            for size in execute.starmap(jobs, order_outputs=False):
                fetch(args.out, size, args.phase)
