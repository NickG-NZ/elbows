"""Record synchronized camera and joint histories from robotd. This node only subscribes."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from elbows_learn.deploy.flux.robotd import FluxObservations
from PIL import Image

from elbows_rt import Node


def capture(out: Path, count: int):
    if count < 1:
        raise ValueError("count must be positive")
    out.mkdir(parents=True, exist_ok=False)
    node = Node("so101", "lego-observation-check")
    obs = FluxObservations(node, {"scene": "scene_camera"})
    deadline = time.monotonic() + 8 + count / 10
    images, image_indices, pairs = [], {}, []
    measured, commands, stamps, camera_stamps, modes, seqs = [], [], [], [], [], []
    while len(pairs) < count:
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Received {len(pairs)} synchronized windows out of {count}")
        time.sleep(0.003)
        obs.poll()
        if not obs.samples or not obs.window():
            continue
        state, frames, _ = obs.snapshot(450_000_000, 100_000_000)
        if camera_stamps and frames["scene"].stamp_ns <= camera_stamps[-1][-1]:
            continue
        window = obs.window()
        pair = []
        for _, f in (window[0], window[-1]):
            frame = f["scene"]
            if frame.stamp_ns not in image_indices:
                image_indices[frame.stamp_ns] = len(images)
                images.append(frame.rgb.copy())
            pair.append(image_indices[frame.stamp_ns])
        pairs.append(pair)
        measured.append([s.q_meas.copy() for s, _ in window])
        commands.append([s.q_cmd.copy() for s, _ in window])
        stamps.append([s.stamp_ns for s, _ in window])
        camera_stamps.append([f["scene"].stamp_ns for _, f in window])
        modes.append(state.mode)
        seqs.append(state.plan_seq)
    report = {
        "modes": sorted(set(modes)),
        "plan_sequences": sorted(set(seqs)),
        "windows": len(pairs),
        "duration_s": (stamps[-1][-1] - stamps[0][-1]) / 1e9,
        "q_meas": measured[-1][-1].tolist(),
        "q_cmd": commands[-1][-1].tolist(),
        "max_camera_state_skew_ms": float(np.abs(np.array(camera_stamps) - np.array(stamps)).max() / 1e6),
    }
    np.savez_compressed(
        out / "live-window.npz",
        images=np.stack(images),
        pairs=np.array(pairs),
        q=np.array(measured),
        cmd=np.array(commands),
        stamp_ns=np.array(stamps),
        image_stamp_ns=np.array(camera_stamps),
    )
    Image.fromarray(images[-1]).save(out / "live-scene.jpg")
    (out / "capture.json").write_text(json.dumps(report, indent=2))
    print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--count", type=int, default=60)
    args = parser.parse_args()
    capture(args.out, args.count)
