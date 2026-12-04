"""Exercise a G0.5 server with synthetic observations; never connects to robotd."""

from __future__ import annotations

import argparse
import json
import time

import numpy as np

from elbows_learn.deploy.g05.protocol import PolicyClient


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", required=True)
    parser.add_argument("--timeout", type=float, default=600, help="allow cold model load and compilation")
    parser.add_argument("--chunks", type=int, default=3)
    parser.add_argument("--frequency", type=float, default=15.0)
    parser.add_argument("--require-chunks", action="store_true", help="reject an older per-step server")
    args = parser.parse_args()
    observation = {
        "images": {key: np.zeros((3, 480, 640), dtype=np.uint8) for key in ("exterior", "wrist_right", "wrist_left")},
        "state": {"right_arm": np.zeros(6, dtype=np.float32)},
        "task": "Pick up the cube and place it in the bowl",
        "embodiment_type": "so100",
        "frequency": args.frequency,
    }
    client = PolicyClient(args.server, timeout=args.timeout)
    try:
        if args.require_chunks and client.metadata.get("action_format") != "chunk-v1":
            raise RuntimeError("Server still uses per-step responses; wait for deployment to finish")
        print(json.dumps({**client.metadata, "frequency": args.frequency, "synthetic_observations": True}), flush=True)
        for chunk in range(args.chunks):
            started = time.monotonic()
            actions = client.infer(observation)
            print(
                json.dumps(
                    {
                        "chunk": chunk,
                        "seconds": time.monotonic() - started,
                        "server_seconds": client.server_seconds,
                        "shape": list(actions.shape),
                        "finite": bool(np.isfinite(actions).all()),
                    }
                ),
                flush=True,
            )
    finally:
        client.close()


if __name__ == "__main__":
    main()
