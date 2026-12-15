"""Matched post-training of the same BC checkpoint on ordinary and corrective windows."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from varied_bc import Episodes, load_policy, metrics

SEED = 20261214
STEPS = 960
OLD_BATCH = 128
EXTRA_BATCH = 32


class ExtraWindows:
    def __init__(self, pairs, arm):
        first, live, robot, delta, pose, scenes = [], [], [], [], [], []
        for i, (folder, record) in enumerate(pairs):
            with np.load(folder / f"{record['seed']}-{arm}.npz") as data:
                count = record["windows"]
                if len(np.unique(data["ticks"])) != count or data["robot"].shape != (count, 3, 12):
                    raise ValueError("Unaligned extra supervision")
                if arm == "correction" and data["ticks"].min() < record["tick"]:
                    raise ValueError("Learner prefix appears as a training label")
                first.append(torch.from_numpy(data["first"]))
                live.append(torch.from_numpy(data["live"]))
                robot.append(torch.from_numpy(data["robot"]))
                delta.append(torch.from_numpy(data["delta"]))
                pose.append(torch.from_numpy(data["pose"]).expand(count, -1))
                scenes.append(torch.full((count,), i, dtype=torch.long))
        self.first = torch.stack(first).cuda()
        self.live, self.robot, self.delta, self.pose, self.scene = (
            torch.cat(tensors).cuda() for tensors in (live, robot, delta, pose, scenes)
        )

    def batch(self, ix):
        return self.first[self.scene[ix]], self.live[ix], self.robot[ix]


def train(root, dataset, checkpoint, output):
    records = [r for r in json.loads((dataset / "manifest.json").read_text()) if r["status"] == "placed"]
    original_seeds = {r["seed"] for r in records}
    weights_hash = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    pairs = []
    for log in sorted((root / "pairs").glob("*/attempts.jsonl")):
        config = json.loads((log.parent / "config.json").read_text())
        shard = [r for r in map(json.loads, log.read_text().splitlines()) if r["status"] == "accepted"]
        if len(shard) != config["quota"] or config["sha256"] != weights_hash:
            raise ValueError("Pair count or behavior checkpoint mismatch")
        pairs.extend((log.parent, r) for r in shard)
    seeds = [r["seed"] for _, r in pairs]
    if (
        len(list((root / "pairs").glob("*/attempts.jsonl"))) != 20
        or len(set(seeds)) != len(seeds)
        or set(seeds) & original_seeds
    ):
        raise ValueError("Incomplete collection or duplicate scenes")
    train = Episodes(dataset, [r for r in records if r["split"] == "train"], "cuda")
    val = Episodes(dataset, [r for r in records if r["split"] == "validation"], "cuda")
    torch.set_float32_matmul_precision("high")
    output.mkdir(parents=True, exist_ok=True)
    for arm in ("ordinary", "correction"):
        torch.manual_seed(SEED)
        extra = ExtraWindows(pairs, arm)
        net = load_policy(checkpoint, "cuda")
        opt = torch.optim.AdamW(net.parameters(), lr=0.0001, weight_decay=0.0001)
        curve = []
        for step in range(1, STEPS + 1):
            net.train()
            a = torch.randint(len(train.tick), (OLD_BATCH,), device="cuda")
            b = torch.randint(len(extra.scene), (EXTRA_BATCH,), device="cuda")
            inputs = [torch.cat((old, new)) for old, new in zip(train.batch(a), extra.batch(b), strict=True)]
            label = torch.cat((train.delta[a], extra.delta[b]))
            pose_target = torch.cat((train.pose[a], extra.pose[b]))
            pred, pose = net(*inputs)
            loss = F.smooth_l1_loss(pred / net.scale, label / net.scale) + 0.25 * F.smooth_l1_loss(pose, pose_target)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5)
            opt.step()
            if step % 160 == 0:
                curve.append({"step": step, **metrics(net, val)})
                print(arm, curve[-1], flush=True)
        torch.save({"state": net.state_dict(), "steps": STEPS, "source_sha256": weights_hash}, output / f"{arm}.pt")
        report = {
            "arm": arm,
            "source_sha256": weights_hash,
            "seed": SEED,
            "steps": STEPS,
            "lr": 0.0001,
            "batch_original": OLD_BATCH,
            "batch_extra": EXTRA_BATCH,
            "extra_windows": len(extra.scene),
            "scene_seeds": seeds,
            "validation": curve,
        }
        (output / f"{arm}-fit.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    train(*(Path(s) for s in sys.argv[1:]))
