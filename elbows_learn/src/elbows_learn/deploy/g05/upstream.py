"""Launch the unchanged upstream policy with a negotiated lossless wire envelope.

This file runs inside the isolated upstream environment; it doesn't load hardware.
"""

import functools
import importlib.util
import time

import numpy as np
from transport import ENCODING, decompress_request


class TimedInferencer:
    """Upstream's inferencer, keeping the per-stage timing of its last inference."""

    def __init__(self, inferencer):
        self.inferencer = inferencer
        self.timing_ms: dict[str, float] = {}

    def infer(self, obs_dicts):
        results, timing = self.inferencer.infer_with_timing(obs_dicts)
        self.timing_ms = {key: float(value) for key, value in timing.items()}
        return results


async def chunk_handler(ws, inferencer, processor, action_steps=32, *, upstream):
    """Drain upstream's action cache in-process, returning one complete chunk."""
    await ws.send(upstream.packb({"action_steps": action_steps, "action_format": "chunk-v1"}))
    timed = TimedInferencer(inferencer)
    policy = upstream.ChunkedPolicyWrapper(timed, processor, action_steps=action_steps)
    async for message in ws:
        try:
            observation = upstream.unpackb(message)
            if not isinstance(observation, dict) or not observation:
                raise ValueError("a full observation is required for each chunk")
            if observation.get("__reset__"):
                policy.reset()
                await ws.send(upstream.packb({"__reset__": True}))
                continue
            started = time.monotonic()
            actions = []
            for step in range(action_steps):
                action, cot_text = await policy.get_action(observation if step == 0 else {})
                actions.append(action)
                if policy.need_obs != (step == action_steps - 1):
                    raise ValueError("upstream action chunk boundary mismatch")
            keys = set(actions[0])
            if any(set(action) != keys for action in actions):
                raise ValueError("upstream action keys changed within a chunk")
            response = {
                "action": {key: np.stack([action[key] for action in actions]) for key in keys},
                "need_obs": True,
                "server_seconds": time.monotonic() - started,
                # Per-stage model time (prefill, CoT text, flow-matching and token actions), in ms.
                "timing_ms": timed.timing_ms,
            }
            if cot_text is not None:
                response["cot_text"] = cot_text
            await ws.send(upstream.packb(response))
        except Exception as error:
            policy.reset()
            upstream.logger.exception("Chunk request failed")
            await ws.send(
                upstream.packb(
                    {"error": {"code": 400 if isinstance(error, ValueError) else 500, "message": str(error)}}
                )
            )


def main() -> None:
    spec = importlib.util.spec_from_file_location("g05_upstream_server", "/opt/GalaxeaVLA/scripts/serve_policy.py")
    upstream = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(upstream)
    original_pack = upstream.packb
    original_unpack = upstream.unpackb

    def pack(value):
        if isinstance(value, dict) and "action_steps" in value:
            value = {**value, "request_encoding": ENCODING}
        return original_pack(value)

    def unpack(payload):
        return original_unpack(decompress_request(payload))

    upstream.packb = pack
    upstream.unpackb = unpack
    upstream.handler = functools.partial(chunk_handler, upstream=upstream)
    upstream.main()


if __name__ == "__main__":
    main()
