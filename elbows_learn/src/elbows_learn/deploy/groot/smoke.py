"""Exercise a GR00T server with synthetic observations; never connects to robotd.

    doppler run -- uv run --extra g05 python -m elbows_learn.deploy.groot.smoke \
        --server wss://<workspace>--elbows-groot-serve.<region>.modal.run
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np

from elbows_learn.deploy.groot.robotd import GrootClient

# A plausible mid-range pose in the checkpoint's units (its training state means, rounded).
SYNTHETIC_STATE = np.array([2.0, 121.0, 117.0, 56.0, 20.0, 14.0], dtype=np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--server", required=True)
    parser.add_argument("--timeout", type=float, default=600, help="allow a cold start and model load")
    parser.add_argument("--chunks", type=int, default=4)
    parser.add_argument("--task", default="Pick up the cube and place it in the bowl")
    arguments = parser.parse_args()

    rng = np.random.default_rng(0)
    observation = {
        "images": {camera: rng.integers(0, 256, (480, 640, 3), dtype=np.uint8) for camera in ("front", "wrist")},
        "state": SYNTHETIC_STATE,
        "task": arguments.task,
    }
    client = GrootClient(arguments.server, timeout=arguments.timeout)
    try:
        print(json.dumps({**client.metadata, "synthetic_observations": True}), flush=True)
        for chunk in range(arguments.chunks):
            started = time.monotonic()
            actions = client.infer(observation)
            report = {
                "chunk": chunk,
                "seconds": round(time.monotonic() - started, 3),
                "server_seconds": client.server_seconds,
                "shape": list(actions.shape),
                "first": np.round(actions[0], 1).tolist(),
                "last": np.round(actions[-1], 1).tolist(),
            }
            print(json.dumps(report), flush=True)
    finally:
        client.close()


if __name__ == "__main__":
    main()
