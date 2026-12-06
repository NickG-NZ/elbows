"""G0.5 WebSocket protocol, without importing the GPU training stack.

Reference: OpenGalaxea/GalaxeaVLA scripts/serve_policy.py and
src/g05/utils/websocket/msgpack.py (inspected 2026-12-03).
"""

from __future__ import annotations

import os
from typing import Any
from urllib.parse import urlsplit

import msgpack
import numpy as np
from websockets.sync.client import connect

from elbows_learn.deploy.g05.transport import ENCODING, compress_request


def _encode(value: Any) -> dict:
    if isinstance(value, np.ndarray) and value.dtype.kind in "buif":
        return {"__ndarray__": True, "data": value.tobytes(), "dtype": value.dtype.str, "shape": value.shape}
    raise TypeError(f"unsupported wire value: {type(value).__name__}")


def _decode(value: dict) -> Any:
    value = {(k.decode() if isinstance(k, bytes) else k): v for k, v in value.items()}
    if "__ndarray__" in value or "__npgeneric__" in value:
        dtype = np.dtype(value["dtype"])
        if dtype.kind not in "buif":
            raise ValueError(f"unsupported wire dtype: {dtype}")
        if "__npgeneric__" in value:
            return dtype.type(value["data"])
        return np.frombuffer(value["data"], dtype=dtype).reshape(value["shape"])
    return value


def pack(value: dict) -> bytes:
    return msgpack.packb(value, default=_encode)


def unpack(payload: bytes) -> dict:
    if not isinstance(payload, bytes):
        raise TypeError("expected binary G0.5 response")
    value = msgpack.unpackb(payload, object_hook=_decode)
    if not isinstance(value, dict):
        raise TypeError("expected G0.5 response dictionary")
    if "error" in value:
        raise RuntimeError(f"G0.5 server: {value['error']}")
    return value


class PolicyClient:
    """Fetch a complete chunk, with compatibility for upstream single-step servers."""

    def __init__(self, url: str, timeout: float = 30):
        self.timeout = timeout
        self.server_seconds: float | None = None
        # From the last chunk, when the server reports them: per-stage model time and the model's
        # chain-of-thought text.
        self.server_timing_ms: dict[str, float] | None = None
        self.cot_text: str | None = None
        headers = {}
        endpoint = urlsplit(url)
        if endpoint.scheme == "wss" and (endpoint.hostname or "").endswith(".modal.run"):
            key, secret = os.environ.get("MODAL_KEY"), os.environ.get("MODAL_SECRET")
            if bool(key) != bool(secret):
                raise ValueError("Modal proxy authentication requires both MODAL_KEY and MODAL_SECRET")
            if key and secret:
                headers = {"Modal-Key": key, "Modal-Secret": secret}
        self.socket = connect(
            url, open_timeout=timeout, max_size=8 * 1024 * 1024, proxy=None, additional_headers=headers
        )
        try:
            self.metadata = unpack(self.socket.recv(timeout=timeout))
            self.steps = self.metadata["action_steps"]
            if type(self.steps) is not int or not 1 <= self.steps <= 63:
                raise ValueError("server action_steps must be between 1 and 63")
            if self.metadata.get("action_format") not in (None, "chunk-v1"):
                raise ValueError("unsupported G0.5 action format")
        except BaseException:
            self.socket.close()
            raise

    def request(self, observation: dict) -> dict:
        payload = pack(observation)
        if self.metadata.get("request_encoding") == ENCODING:
            payload = compress_request(payload)
        self.socket.send(payload)
        return unpack(self.socket.recv(timeout=self.timeout))

    def infer(self, observation: dict) -> np.ndarray:
        self.server_seconds = None
        self.server_timing_ms = None
        self.cot_text = None
        if self.metadata.get("action_format") == "chunk-v1":
            response = self.request(observation)
            actions = np.asarray(response.get("action", {}).get("right_arm"), dtype=np.float32)
            if actions.shape != (self.steps, 6) or not np.isfinite(actions).all():
                raise ValueError("G0.5 must return a complete finite right_arm chunk")
            if response.get("need_obs") is not True:
                raise ValueError("G0.5 chunk response must request a new observation")
            self.server_seconds = response.get("server_seconds")
            timing = response.get("timing_ms")
            if isinstance(timing, dict):
                self.server_timing_ms = {str(key): float(value) for key, value in timing.items()}
            cot_text = response.get("cot_text")
            if isinstance(cot_text, list):  # upstream batches it; one observation per request here
                cot_text = cot_text[0] if cot_text else None
            if isinstance(cot_text, str):
                self.cot_text = cot_text
            return actions
        actions = []
        for step in range(self.steps):
            response = self.request(observation if step == 0 else {})
            action = np.asarray(response.get("action", {}).get("right_arm"), dtype=np.float32)
            if action.shape != (6,) or not np.isfinite(action).all():
                raise ValueError("G0.5 must return six finite right_arm targets")
            if response.get("need_obs") is not (step == self.steps - 1):
                raise ValueError("G0.5 chunk boundary disagrees with action_steps handshake")
            actions.append(action)
        return np.stack(actions)

    def close(self) -> None:
        self.socket.close()
