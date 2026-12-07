"""Serve upstream `Gr00tPolicy` over a WebSocket, one complete action chunk per observation.

Runs inside the isolated Isaac-GR00T environment on Modal; it never touches robot hardware.
Wire format: msgpack with the same ndarray encoding and lossless zlib request envelope as G0.5.

Request:  {"images": {"front": image, "wrist": image}, "state": float32[6], "task": str}, each image either
          uint8[H, W, 3] RGB or JPEG bytes (much smaller to upload; decoded here before upstream preprocessing)
Response: {"action": {"joints": float32[steps, 6]}, "need_obs": True, "server_seconds": float}
State and actions use the checkpoint's joint order and units (see JOINTS and the handshake).
"""

from __future__ import annotations

import argparse
import asyncio
import io
import logging
import time
from typing import Any

import msgpack
import numpy as np
import websockets
from transport import ENCODING, decompress_request

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
ARM_JOINTS = 5
CAMERAS = ["front", "wrist"]
MAX_MESSAGE_BYTES = 4 * 1024 * 1024
IMAGE_ENCODINGS = ["raw", "jpeg"]
MAX_IMAGE_PIXELS = 4096 * 4096

logger = logging.getLogger("groot_policy_server")


def encode(value: Any) -> dict:
    if isinstance(value, np.ndarray) and value.dtype.kind in "buif":
        return {"__ndarray__": True, "data": value.tobytes(), "dtype": value.dtype.str, "shape": value.shape}
    if isinstance(value, np.generic):
        return encode(np.asarray(value))
    raise TypeError(f"unsupported wire value: {type(value).__name__}")


def decode(value: dict) -> Any:
    value = {(key.decode() if isinstance(key, bytes) else key): item for key, item in value.items()}
    if "__ndarray__" in value:
        dtype = np.dtype(value["dtype"])
        if dtype.kind not in "buif":
            raise ValueError(f"unsupported wire dtype: {dtype}")
        return np.frombuffer(value["data"], dtype=dtype).reshape(value["shape"])
    return value


def pack(value: dict) -> bytes:
    return msgpack.packb(value, default=encode)


def unpack(payload: bytes) -> dict:
    value = msgpack.unpackb(decompress_request(payload), object_hook=decode)
    if not isinstance(value, dict):
        raise TypeError("expected an observation dictionary")
    return value


def decode_image(camera: str, image: Any) -> np.ndarray:
    """RGB uint8 [H, W, 3] from raw pixels or JPEG bytes."""
    if isinstance(image, bytes):
        from PIL import Image, UnidentifiedImageError

        try:
            with Image.open(io.BytesIO(image)) as decoded:
                if decoded.format != "JPEG" or decoded.width * decoded.height > MAX_IMAGE_PIXELS:
                    raise ValueError(f"image {camera} must be a JPEG of at most {MAX_IMAGE_PIXELS} pixels")
                return np.asarray(decoded.convert("RGB"))
        except (UnidentifiedImageError, OSError) as error:
            raise ValueError(f"image {camera} is not a readable JPEG") from error
    return np.asarray(image)


def model_observation(request: dict) -> dict:
    """Validate one request and add the (batch, time) axes upstream expects."""
    images = request.get("images")
    if not isinstance(images, dict) or set(images) != set(CAMERAS):
        raise ValueError(f"images must contain exactly {CAMERAS}")
    video = {}
    for camera in CAMERAS:
        image = decode_image(camera, images[camera])
        if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
            raise ValueError(f"image {camera} must be uint8 [H, W, 3], got {image.dtype} {image.shape}")
        video[camera] = image[np.newaxis, np.newaxis]
    state = np.asarray(request.get("state"), dtype=np.float32)
    if state.shape != (len(JOINTS),) or not np.isfinite(state).all():
        raise ValueError(f"state must be {len(JOINTS)} finite values in {JOINTS} order")
    task = request.get("task")
    if not isinstance(task, str) or not task.strip():
        raise ValueError("task must be a non-empty instruction")
    return {
        "video": video,
        "state": {
            "single_arm": state[np.newaxis, np.newaxis, :ARM_JOINTS],
            "gripper": state[np.newaxis, np.newaxis, ARM_JOINTS:],
        },
        "language": {"annotation.human.task_description": [[task]]},
    }


def chunk_from(action: dict) -> np.ndarray:
    """Join upstream's absolute (batch, time, dim) arm and gripper actions into [steps, 6]."""
    joints = np.concatenate([action["single_arm"][0], action["gripper"][0]], axis=-1).astype(np.float32)
    if joints.ndim != 2 or joints.shape[1] != len(JOINTS) or not np.isfinite(joints).all():
        raise ValueError(f"upstream returned an invalid action chunk {joints.shape}")
    return joints


async def serve_connection(websocket, policy, action_steps: int, lock: asyncio.Lock) -> None:
    await websocket.send(
        pack(
            {
                "action_steps": action_steps,
                "action_format": "chunk-v1",
                "request_encoding": ENCODING,
                "joints": JOINTS,
                "cameras": CAMERAS,
                "image_encodings": IMAGE_ENCODINGS,
            }
        )
    )
    async for message in websocket:
        try:
            request = unpack(message)
            if request.get("__reset__"):
                policy.reset()
                await websocket.send(pack({"__reset__": True}))
                continue
            observation = model_observation(request)
            started = time.monotonic()
            async with lock:
                action, _ = await asyncio.to_thread(policy.get_action, observation)
            actions = chunk_from(action)
            if len(actions) != action_steps:
                raise ValueError(f"upstream returned {len(actions)} steps, expected {action_steps}")
            await websocket.send(
                pack({"action": {"joints": actions}, "need_obs": True, "server_seconds": time.monotonic() - started})
            )
        except Exception as error:
            logger.exception("Chunk request failed")
            code = 400 if isinstance(error, (ValueError, TypeError)) else 500
            await websocket.send(pack({"error": {"code": code, "message": str(error)}}))


async def run(arguments: argparse.Namespace) -> None:
    from gr00t.policy.gr00t_policy import Gr00tPolicy

    policy = Gr00tPolicy(embodiment_tag=arguments.embodiment_tag, model_path=arguments.model_path, device="cuda")
    action_steps = len(policy.modality_configs["action"].delta_indices)
    logger.info("Loaded %s: %d action steps", arguments.model_path, action_steps)
    lock = asyncio.Lock()

    async def handler(websocket) -> None:
        await serve_connection(websocket, policy, action_steps, lock)

    async with websockets.serve(handler, arguments.host, arguments.port, max_size=MAX_MESSAGE_BYTES):
        await asyncio.Future()


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--embodiment-tag", default="new_embodiment")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8765)
    asyncio.run(run(parser.parse_args()))


if __name__ == "__main__":
    main()
