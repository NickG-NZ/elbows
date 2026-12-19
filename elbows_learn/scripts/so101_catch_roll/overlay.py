"""A video of what the catch-roll node saw in one recorded episode (`elbows-so101-catch-roll --record DIR`): each
camera frame with the detection's box, the tracker's position (a dot on the table at the object's axis height) and
its velocity (an arrow to where the object would be in 0.2 s), and the time from the policy's start.

usage: uv run python elbows_learn/scripts/so101_catch_roll/overlay.py DIR/episode_000.npz [--out video.mp4]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import imageio.v3 as iio
import numpy as np
from elbows_learn.perception import CameraModel


def overlay(path: Path, out: Path) -> None:
    data = np.load(path)
    frames = data["frames"]
    camera = CameraModel(frames.shape[2], frames.shape[1], data["K"], data["dist"], data["rotation"], data["position"])
    start = float(data["start_time"])
    images = []
    for frame, time, detection, state in zip(
        frames, data["frame_times"], data["detections"], data["tracker_states"], strict=True
    ):
        image = np.ascontiguousarray(frame)
        if np.isfinite(detection[0]):
            x0, y0, x1, y1 = detection[:4].astype(int)
            cv2.rectangle(image, (x0, y0), (x1, y1), (0, 255, 0), 1)
        if np.isfinite(state[0]):
            ahead = state[:3] + 0.2 * state[7:10]
            pixels = camera.project(np.stack([state[:3], ahead]))
            if np.isfinite(pixels).all():
                here, there = pixels.round().astype(int)
                cv2.circle(image, tuple(here), 4, (255, 0, 0), -1)
                cv2.arrowedLine(image, tuple(here), tuple(there), (255, 0, 0), 2)
            speed = float(np.hypot(*state[7:9]))
            cv2.putText(image, f"{speed:.2f} m/s", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        label = "watching" if not np.isfinite(start) or time < start else f"policy {time - start:.2f} s"
        cv2.putText(image, label, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        images.append(image)
    fps = 1 / np.median(np.diff(data["frame_times"])) if len(frames) > 1 else 30
    iio.imwrite(out, np.stack(images), fps=round(fps), codec="libx264")
    print(f"saved {out} ({len(images)} frames, ended: {data['end_reason']})")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("episode", type=Path)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    overlay(args.episode, args.out or args.episode.with_suffix(".mp4"))


if __name__ == "__main__":
    main()
