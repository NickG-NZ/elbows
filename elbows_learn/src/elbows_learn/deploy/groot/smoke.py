"""Exercise a GR00T server with synthetic observations; never connects to robotd.

    doppler run -- uv run --extra g05 python -m elbows_learn.deploy.groot.smoke \
        --server wss://<workspace>--elbows-groot-serve.<region>.modal.run
"""

from __future__ import annotations

import argparse
import json
import os
import time
from urllib.parse import urlsplit

import numpy as np
from websockets.sync.client import connect

from elbows_learn.deploy.g05.protocol import pack, unpack
from elbows_learn.deploy.g05.transport import ENCODING, compress_request

JOINT_COUNT = 6
# A plausible mid-range pose in the checkpoint's units (its training state means, rounded).
SYNTHETIC_STATE = np.array([2.0, 121.0, 117.0, 56.0, 20.0, 14.0], dtype=np.float32)


def modal_headers(url: str) -> dict[str, str]:
    endpoint = urlsplit(url)
    if endpoint.scheme != "wss" or not (endpoint.hostname or "").endswith(".modal.run"):
        return {}
    key = os.environ.get("MODAL_KEY")
    secret = os.environ.get("MODAL_SECRET")
    if not key or not secret:
        raise ValueError("Modal proxy authentication requires MODAL_KEY and MODAL_SECRET")
    return {"Modal-Key": key, "Modal-Secret": secret}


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
    socket = connect(
        arguments.server,
        open_timeout=arguments.timeout,
        max_size=8 * 1024 * 1024,
        proxy=None,
        additional_headers=modal_headers(arguments.server),
    )
    try:
        metadata = unpack(socket.recv(timeout=arguments.timeout))
        if metadata.get("action_format") != "chunk-v1" or metadata.get("request_encoding") != ENCODING:
            raise RuntimeError(f"unexpected server handshake: {metadata}")
        print(json.dumps({**metadata, "synthetic_observations": True}), flush=True)
        payload = compress_request(pack(observation))
        for chunk in range(arguments.chunks):
            started = time.monotonic()
            socket.send(payload)
            response = unpack(socket.recv(timeout=arguments.timeout))
            seconds = time.monotonic() - started
            actions = np.asarray(response["action"]["joints"], dtype=np.float32)
            if actions.shape != (metadata["action_steps"], JOINT_COUNT):
                raise RuntimeError(f"unexpected chunk shape {actions.shape}")
            report = {
                "chunk": chunk,
                "seconds": round(seconds, 3),
                "server_seconds": round(response["server_seconds"], 3),
                "shape": list(actions.shape),
                "finite": bool(np.isfinite(actions).all()),
                "first": np.round(actions[0], 1).tolist(),
                "last": np.round(actions[-1], 1).tolist(),
            }
            print(json.dumps(report), flush=True)
    finally:
        socket.close()


if __name__ == "__main__":
    main()
