"""Convert a read-only live_sample.py recording into a public-head-compatible 30 Hz episode."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image


def prepare(recording, settings, output):
    with np.load(recording) as source:
        times, indices = np.unique(source["stamp_ns"].reshape(-1), return_index=True)
        q = source["q"].reshape(-1, 6)[indices]
        cmd = source["cmd"].reshape(-1, 6)[indices]
        camera = source["image_stamp_ns"]
        if camera.ndim == 1:
            frames = source["rgb"]
            camera, image_ids = np.unique(camera, return_index=True)
        else:
            frames = source["images"]
            camera, ii = np.unique(camera[:, [0, -1]].reshape(-1), return_index=True)
            image_ids = source["pairs"].reshape(-1)[ii]
    cfg = json.loads(settings.read_text())["settings"]
    if tuple(cfg["joints"]) != ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"):
        raise ValueError("Unexpected recorded joint order")
    first = max(int(times[0]), int(camera[0]))
    last = min(int(times[-1]), int(camera[-1]))
    ticks = first + np.rint(np.arange((last - first) * 30 // 10**9 + 1) * 1e9 / 30).astype(np.int64)
    if len(ticks) < 16:
        raise ValueError("Recording is shorter than one policy window")
    states = np.searchsorted(times, ticks, side="right") - 1
    images = np.searchsorted(camera, ticks, side="right") - 1
    if (ticks - times[states]).max() > 50_000_000 or (ticks - camera[images]).max() > 70_000_000:
        raise ValueError("Recording has a gap in camera or joint samples; select a continuous demonstration")
    rgb = np.stack(
        [np.asarray(Image.fromarray(frames[k]).resize((256, 256), Image.Resampling.BOX)) for k in image_ids[images]]
    )
    scale, offset = np.asarray(cfg["scale"]), np.asarray(cfg["offset"])
    measured = (q[states] * scale + offset).astype(np.float32)
    issued = (cmd[states] * scale + offset).astype(np.float32)
    if not (np.isfinite(measured).all() and np.isfinite(issued).all()):
        raise ValueError("Nonfinite joint values")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as f:
        np.savez_compressed(
            f,
            rgb=rgb,
            state=measured,
            action=issued,
            stamp_ns=ticks,
            source_state_ns=times[states],
            source_camera_ns=camera[images],
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("recording", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--settings", type=Path, default=Path("runs/so101-lego-rollout/base-35mm-inference/result.json"))
    args = p.parse_args()
    prepare(args.recording, args.settings, args.output)
