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
def execute(
    name: str,
    size: str,
    phase: str,
    source_run: str | None = None,
    reverse: bool = False,
    gate_nominal: bool = False,
    seed_offset: int = 0,
) -> str:
    import os
    import shutil
    import subprocess
    import sys

    folder = Path("/runs/capacity") / name
    os.environ["OMP_NUM_THREADS"] = "1"
    if source_run:
        source_dir = folder.parent / source_run / size
        (folder / size).mkdir(parents=True, exist_ok=False)
        for filename in ("warm.pt", "fit.json"):
            shutil.copyfile(source_dir / filename, folder / size / filename)
    if phase == "fit":
        options = ["--data", str(folder / "shared.pt")]
    else:
        source = Path("/cache/so101-composition")
        if source.exists():
            shutil.copytree(source, LOCAL_CACHE, dirs_exist_ok=True)
        options = ["--snapshots"] if source_run else []
        if reverse:
            options.append("--reverse")
        if gate_nominal:
            options.append("--gate-nominal")
        options.extend(["--seed-offset", str(seed_offset)])
    try:
        command = [sys.executable, "-u", f"{SCRIPTS}/capacity_{phase}.py", str(folder), size, *options]
        if source_run:
            # Publish completed cycles for independent CPU evaluation while the next cycle trains.
            with subprocess.Popen(command, stdout=subprocess.PIPE, text=True) as process:
                for line in process.stdout:
                    print(name, line, end="", flush=True)
                    if line.startswith("Saved cycle-"):
                        runs.commit()
                if process.wait():
                    raise subprocess.CalledProcessError(process.returncode, command)
        else:
            subprocess.run(command, check=True)
    finally:
        runs.commit()
    return size


def fetch(out: Path, size: str, phase: str, *, cycle: int | None = None):
    path = f"capacity/{out.name}/{size}"
    (out / size).mkdir(parents=True, exist_ok=True)
    files = ("fit.json", "warm.pt") if phase == "fit" else ("ppo.json", "train.jsonl", "final.pt")
    if cycle is not None:
        files = (f"cycle-{cycle}.pt",)
    for filename in files:
        payload = b"".join(runs.read_file(f"{path}/{filename}"))
        (out / size / filename).write_bytes(payload)
    print("Fetched", size, phase, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("phase", choices=("fit", "train"))
    parser.add_argument("--data", type=Path)
    parser.add_argument("--source-run", help="Copy warm weights from this capacity run and preserve all cycles")
    parser.add_argument("--reverse", action="store_true", help="Use progressively earlier handoffs")
    parser.add_argument("--cycle", type=int, choices=range(1, 7), help="Fetch one saved training cycle")
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--sizes", choices=SIZES, nargs="+", default=SIZES)
    parser.add_argument("--gate-nominal", action="store_true", help="Withhold nominal credit on failed protection")
    parser.add_argument("--seed-offset", type=int, default=0, help="Shift PPO and both scenario seed ranges together")
    args = parser.parse_args()
    if not args.out.name or args.out.name.startswith("."):
        parser.error("Choose a unique directory name")
    if args.source_run and (
        args.phase != "train" or Path(args.source_run).name != args.source_run or args.source_run.startswith(".")
    ):
        parser.error("Use a single source run name with train")
    if args.reverse and (args.phase != "train" or not args.source_run):
        parser.error("Provide a source run to start a new reverse experiment")
    if (args.gate_nominal or args.seed_offset) and args.phase != "train":
        parser.error("Reward and seed options apply only to PPO training")
    if args.cycle and (not args.fetch or args.phase != "train"):
        parser.error("Use --cycle with train --fetch")
    if args.fetch:
        for size in args.sizes:
            fetch(args.out, size, args.phase, cycle=args.cycle)
    else:
        if args.data:
            if args.phase != "fit":
                parser.error("--data is used for the first fit only")
            with runs.batch_upload() as batch:
                batch.put_file(args.data, f"/capacity/{args.out.name}/shared.pt")
        with modal.enable_output(), app.run(detach=True):
            jobs = [
                (args.out.name, size, args.phase, args.source_run, args.reverse, args.gate_nominal, args.seed_offset)
                for size in args.sizes
            ]
            for size in execute.starmap(jobs, order_outputs=False):
                fetch(args.out, size, args.phase)
