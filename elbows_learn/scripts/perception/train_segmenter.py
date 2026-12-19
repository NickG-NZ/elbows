"""Train the object segmenter on a dataset written by make_synthetic_dataset.py (or real frames in the same layout).

Writes OUT/segmenter.pt (best validation centroid error), OUT/log.jsonl and prints validation as it goes.

usage: uv run python elbows_learn/scripts/perception/train_segmenter.py DATASET OUT [--steps 4000] [--batch 16]
"""

import argparse
import json
import time
from pathlib import Path

import torch
from elbows_learn.perception.segmenter import SegmentationDataset, SegmenterNet, segmentation_loss, validate


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--crop", type=int, default=320)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--eval-every", type=int, default=500)
    parser.add_argument(
        "--device",
        default="mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu",
    )
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    train = SegmentationDataset(args.dataset, "train", args.crop, augment=True)
    val = SegmentationDataset(args.dataset, "val", augment=False)
    loader = torch.utils.data.DataLoader(
        train, args.batch, shuffle=True, num_workers=args.workers, drop_last=True, persistent_workers=True
    )
    model = SegmenterNet(pretrained=True).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=args.lr, total_steps=args.steps, pct_start=0.05)
    log = (args.out / "log.jsonl").open("w")
    best = float("inf")
    step = 0
    start = time.perf_counter()
    while step < args.steps:
        for x, y in loader:
            loss = segmentation_loss(model(x.to(device)), y.to(device))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            schedule.step()
            step += 1
            if step % args.eval_every == 0 or step == args.steps:
                v = validate(model, val, device)
                row = {
                    "step": step,
                    "loss": round(loss.item(), 4),
                    "minutes": round((time.perf_counter() - start) / 60, 1),
                    **v.__dict__,
                }
                log.write(json.dumps(row) + "\n")
                log.flush()
                print(row, flush=True)
                if v.centroid_error_px < best:
                    best = v.centroid_error_px
                    torch.save(model.state_dict(), args.out / "segmenter.pt")
            if step >= args.steps:
                break
    print(f"best validation centroid error {best:.2f} px; saved {args.out / 'segmenter.pt'}")


if __name__ == "__main__":
    main()
