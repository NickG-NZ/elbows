"""Authenticated by the Modal proxy. Each request contains its own complete observation window."""

import asyncio
import logging
import time
from io import BytesIO

import numpy as np
import torch
from PIL import Image
from websockets.asyncio.server import serve

from elbows_learn.deploy.flux.client import CAMERAS, FPS, HISTORY, METADATA, MODEL, REVISION, STEPS
from elbows_learn.deploy.protocol import pack, unpack
from elbows_learn.deploy.transport import ENCODING, MAX_MESSAGE_BYTES, decompress_request


def model_batch(request: dict, device: str) -> dict:
    task = request.get("task")
    if not isinstance(task, str) or not task.strip():
        raise ValueError("expected a nonempty task")
    batch = {"task": [task]}
    for key in ("state", "command_history"):
        values = np.asarray(request.get(key), dtype=np.float32)
        if values.shape != (HISTORY, 6) or not np.isfinite(values).all():
            raise ValueError(f"{key} must contain eight finite six-joint samples")
        batch[key] = torch.tensor(values, device=device)[None]
    images = request.get("images")
    if not isinstance(images, dict) or set(images) != set(CAMERAS):
        raise ValueError("expected scene and wrist camera pairs")
    for slot in CAMERAS:
        pair = images[slot]
        if not isinstance(pair, list) or len(pair) != 2:
            raise ValueError(f"expected two {slot} snapshots")
        pixels = []
        for payload in pair:
            if not isinstance(payload, bytes):
                raise TypeError(f"invalid {slot} JPEG")
            with Image.open(BytesIO(payload), formats=["JPEG"]) as image:
                if image.size != (320, 240) or image.mode != "RGB":
                    raise ValueError(f"invalid {slot} snapshot dimensions or mode")
                pixels.append(np.asarray(image))
        # Upstream selects indices 0 and 7 after per-frame resize. Intermediate pixels are unused.
        frames = torch.from_numpy(np.stack(pixels)).permute(0, 3, 1, 2)
        batch[f"images.{slot}"] = torch.cat([frames[:1].expand(HISTORY - 1, -1, -1, -1), frames[1:]])[None].to(device)
    return batch


@torch.inference_mode()
def predict(policy, request):
    actions = policy.predict_action_chunk(model_batch(request, policy.device)).float().cpu().numpy()
    if actions.shape != (1, STEPS, 6) or not np.isfinite(actions).all():
        raise ValueError("invalid FLUX prediction")
    return actions[0]


async def connection(socket, policy, lock):
    await socket.send(pack({**METADATA, "request_encoding": ENCODING}))
    async for message in socket:
        try:
            request = unpack(decompress_request(message))
            if request.get("__reset__"):
                # predict_action_chunk is stateless; the client supplies all history.
                await socket.send(pack({"__reset__": True}))
                continue
            started = time.monotonic()
            async with lock:
                actions = await asyncio.to_thread(predict, policy, request)
            response = {"action": {"joints": actions}, "need_obs": True, "server_seconds": time.monotonic() - started}
        except Exception as error:
            logging.getLogger(__name__).exception("FLUX inference failed")
            response = {"error": {"message": type(error).__name__}}
        await socket.send(pack(response))


async def main():
    from flux_action.inference.so101 import load_policy

    policy = load_policy(MODEL, revision=REVISION).to("cuda")
    cfg = policy.config
    if (cfg.n_obs_steps, cfg.history_snapshots, cfg.chunk_size, cfg.n_action_steps, cfg.fps) != (
        HISTORY,
        2,
        STEPS,
        32,
        FPS,
    ):
        raise ValueError("checkpoint temporal configuration changed")
    lock = asyncio.Lock()
    async with serve(lambda socket: connection(socket, policy, lock), "0.0.0.0", 8765, max_size=MAX_MESSAGE_BYTES):
        await asyncio.Future()


if __name__ == "__main__":
    asyncio.run(main())
