"""Run the matched PPO and condition dropout pilots from one warm actor on Modal."""

import argparse
from pathlib import Path

import modal
from composition_modal import SCRIPTS, runs, runtime

app = modal.App("elbows-so101-guidance")
SOURCE = "so101-width-1230a"


@app.function(image=runtime, gpu="L4", cpu=2, timeout=1200, max_containers=3, volumes={"/runs": runs}, serialized=True)
def execute(name: str, arm: str, seed: int) -> str:
    import subprocess
    import sys

    job = f"{arm}-{seed}"
    source = Path("/runs/capacity") / SOURCE
    output = Path("/runs/guidance") / name / job
    try:
        subprocess.run(
            [sys.executable, "-u", f"{SCRIPTS}/guidance_train.py", str(source), str(output), arm, str(seed)], check=True
        )
    finally:
        runs.commit()
    return job


def fetch(out, job):
    folder = out / job
    folder.mkdir(exist_ok=True, parents=True)
    for filename in ("config.json", "train.jsonl", "rail.pt"):
        data = b"".join(runs.read_file(f"guidance/{out.name}/{job}/{filename}"))
        (folder / filename).write_bytes(data)
    print("Fetched", job, flush=True)


if __name__ == "__main__":
    import sys

    from composition_modal import HERE

    sys.path.insert(0, str(HERE))
    from guidance_train import ARMS, SEEDS

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--arms", choices=ARMS, nargs="+", default=ARMS)
    parser.add_argument("--seeds", choices=SEEDS, type=int, nargs="+", default=SEEDS)
    args = parser.parse_args()
    if not args.out.name or args.out.name.startswith("."):
        parser.error("Choose a fresh run name")
    jobs = [(args.out.name, arm, seed) for seed in args.seeds for arm in args.arms]
    if args.fetch:
        for _, arm, seed in jobs:
            fetch(args.out, f"{arm}-{seed}")
    else:
        with modal.enable_output(), app.run(detach=True):
            for job in execute.starmap(jobs, order_outputs=False):
                fetch(args.out, job)
