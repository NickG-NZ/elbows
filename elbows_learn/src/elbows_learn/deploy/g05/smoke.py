"""Exercise a G0.5 server with synthetic or saved observations; never connects to robotd."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from elbows_learn.deploy.g05.protocol import PolicyClient


def load_image(path: Path) -> np.ndarray:
    """A saved camera frame as the CHW uint8 array the server expects."""
    from PIL import Image

    rgb = np.asarray(Image.open(path).convert("RGB").resize((640, 480)), dtype=np.uint8)
    return np.ascontiguousarray(rgb.transpose(2, 0, 1))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", required=True)
    parser.add_argument("--timeout", type=float, default=600, help="allow cold model load and compilation")
    parser.add_argument("--chunks", type=int, default=3)
    parser.add_argument("--frequency", type=float, default=15.0)
    parser.add_argument("--require-chunks", action="store_true", help="reject an older per-step server")
    parser.add_argument("--exterior", type=Path, help="saved scene-camera frame (default: black)")
    parser.add_argument("--wrist", type=Path, help="saved wrist-camera frame for wrist_right (default: black)")
    parser.add_argument("--state", type=float, nargs=6, help="model-space joint state (default: zeros)")
    parser.add_argument("--task", default="Pick up the cube and place it in the bowl")
    parser.add_argument("--profile", type=Path, help="profile one more chunk on the server; write its summary here")
    parser.add_argument("--seed", type=int, help="seed the server's sampling before every chunk")
    parser.add_argument("--print-actions", action="store_true", help="include each chunk's actions in the output")
    parser.add_argument(
        "--alternate-cuda-graphs",
        action="store_true",
        help="alternate CUDA-graph replay and upstream eager inference between chunks, to compare in one container",
    )
    args = parser.parse_args()
    images = {key: np.zeros((3, 480, 640), dtype=np.uint8) for key in ("exterior", "wrist_right", "wrist_left")}
    if args.exterior:
        images["exterior"] = load_image(args.exterior)
    if args.wrist:
        images["wrist_right"] = load_image(args.wrist)
    observation = {
        "images": images,
        "state": {"right_arm": np.asarray(args.state or np.zeros(6), dtype=np.float32)},
        "task": args.task,
        "embodiment_type": "so100",
        "frequency": args.frequency,
    }
    client = PolicyClient(args.server, timeout=args.timeout)
    try:
        if args.require_chunks and client.metadata.get("action_format") != "chunk-v1":
            raise RuntimeError("Server still uses per-step responses; wait for deployment to finish")
        saved = bool(args.exterior or args.wrist)
        print(json.dumps({**client.metadata, "frequency": args.frequency, "saved_images": saved}), flush=True)
        for chunk in range(args.chunks):
            started = time.monotonic()
            if args.seed is not None:
                observation["__seed__"] = args.seed
            if args.alternate_cuda_graphs:
                observation["__cuda_graphs__"] = chunk % 2 == 1
            actions = client.infer(observation)
            print(
                json.dumps(
                    {
                        "chunk": chunk,
                        "seconds": time.monotonic() - started,
                        "server_seconds": client.server_seconds,
                        "timing_ms": client.server_timing_ms,
                        "cot_text": client.cot_text,
                        "shape": list(actions.shape),
                        "finite": bool(np.isfinite(actions).all()),
                        **({"actions": actions.tolist()} if args.print_actions else {}),
                    }
                ),
                flush=True,
            )
        if args.profile:
            response = client.request({**observation, "__profile__": True})
            args.profile.write_text(response.get("profile") or "server returned no profile\n")
            print(json.dumps({"profile": str(args.profile), "timing_ms": response.get("timing_ms")}), flush=True)
    finally:
        client.close()


if __name__ == "__main__":
    main()
