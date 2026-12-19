"""Write a synthetic segmentation dataset: randomised renders of a cylinder on the table and its mask.

Each worker process builds its own scenes (`elbows_learn.perception.synthetic`) with its own seed. Output:
OUT/images/NNNNNN.jpg, OUT/masks/NNNNNN.png (255 = the object), and OUT/split.json listing train and val indices.

usage: uv run python elbows_learn/scripts/perception/make_synthetic_dataset.py OUT [--count 8000] [--workers 8]
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import imageio.v2 as imageio
import numpy as np


def render(job: tuple[str, int, int, int]) -> int:
    from elbows_learn.perception.synthetic import SyntheticScenes

    out, seed, start, count = job
    scenes = SyntheticScenes(seed=seed)
    for index in range(start, start + count):
        image, mask = scenes.sample()
        imageio.imwrite(Path(out) / "images" / f"{index:06d}.jpg", image, quality=92)
        imageio.imwrite(Path(out) / "masks" / f"{index:06d}.png", (mask * 255).astype(np.uint8))
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out", type=Path)
    parser.add_argument("--count", type=int, default=8000)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--val-fraction", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    (args.out / "images").mkdir(parents=True, exist_ok=True)
    (args.out / "masks").mkdir(parents=True, exist_ok=True)
    per_worker = -(-args.count // args.workers)
    jobs = [
        (str(args.out), args.seed * 1000 + w, w * per_worker, min(per_worker, args.count - w * per_worker))
        for w in range(args.workers)
    ]
    with ProcessPoolExecutor(args.workers) as pool:
        written = sum(pool.map(render, [j for j in jobs if j[3] > 0]))
    val = int(written * args.val_fraction)
    split = {"train": list(range(written - val)), "val": list(range(written - val, written))}
    (args.out / "split.json").write_text(json.dumps(split))
    print(f"wrote {written} samples to {args.out} ({val} for validation)")


if __name__ == "__main__":
    main()
