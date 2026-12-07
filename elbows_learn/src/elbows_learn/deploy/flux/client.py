"""FLUX SO-101 WebSocket client. Run as a module for synthetic or NPZ inference without robotd."""

import argparse
import time

import numpy as np
from PIL import Image

from elbows_learn.deploy.protocol import ChunkClient

MODEL = "black-forest-labs/flux-3-action-so101"
REVISION = "962ffaeecf878a6128f3e14f6b9de54c27e1afbd"
JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
CAMERAS = ("scene", "wrist")
HISTORY = 8
STEPS = 42
FPS = 30
METADATA = {
    "model": MODEL,
    "revision": REVISION,
    "action_steps": STEPS,
    "history": HISTORY,
    "fps": FPS,
    "joints": JOINTS,
    "cameras": list(CAMERAS),
    "action_format": "chunk-v1",
}


class FluxClient(ChunkClient):
    def __init__(self, url: str, timeout: float = 600):
        super().__init__(url, action_key="joints", joint_count=len(JOINTS), timeout=timeout)
        if any(self.metadata.get(k) != v for k, v in METADATA.items()):
            self.close()
            raise ValueError("expected the pinned SO-101 FLUX checkpoint and action contract")


def visual_pair(first: np.ndarray, last: np.ndarray) -> np.ndarray:
    """The checkpoint encodes only ticks 0 and 7. Bound wire size even for incompressible frames."""
    pair = []
    for frame in (first, last):
        if frame.ndim != 3 or frame.shape[-1] != 3 or frame.dtype != np.uint8:
            raise ValueError("expected an RGB uint8 frame")
        pair.append(np.asarray(Image.fromarray(frame).resize((320, 240), Image.Resampling.BILINEAR)))
    return np.stack(pair)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", required=True)
    parser.add_argument(
        "--observation", help="NPZ containing eight ticks of state, command_history and images.scene/wrist"
    )
    parser.add_argument("--task", default="Pick up the cube")
    parser.add_argument("--chunks", type=int, default=2)
    args = parser.parse_args()
    if args.chunks < 1:
        parser.error("--chunks must be positive")
    if args.observation:
        with np.load(args.observation, allow_pickle=False) as arrays:
            images = {}
            for camera in CAMERAS:
                frames = arrays[f"images.{camera}"]
                if frames.shape[0] != HISTORY:
                    parser.error("each camera must contain eight frames")
                images[camera] = visual_pair(frames[0], frames[-1])
            request = {key: arrays[key] for key in ("state", "command_history")}
    else:
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        images = {camera: visual_pair(frame, frame) for camera in CAMERAS}
        request = {key: np.zeros((HISTORY, 6), dtype=np.float32) for key in ("state", "command_history")}
    client = FluxClient(args.server)
    try:
        for _ in range(args.chunks):
            started = time.monotonic()
            actions = client.infer({**request, "images": images, "task": args.task})
            print(
                f"{actions.shape} chunk, {time.monotonic() - started:.3f}s round trip, {client.server_seconds}s server"
            )
    finally:
        client.close()


if __name__ == "__main__":
    main()
