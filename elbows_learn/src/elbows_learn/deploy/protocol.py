"""WebSocket chunk protocol shared by our GPU policy servers, without importing a training stack.

Messages are msgpack; ndarrays use upstream openpi/G0.5's `__ndarray__` envelope. A server sends a
handshake first (`action_steps`, `action_format`, optionally `request_encoding`), then answers each
observation with one complete action chunk: `{"action": {<key>: [steps, joints]}, "need_obs": True}`.
"""

from __future__ import annotations

import os
from typing import Any
from urllib.parse import urlsplit

import msgpack
import numpy as np
from websockets.sync.client import connect

from elbows_learn.deploy.transport import ENCODING, compress_request

CHUNK_FORMAT = "chunk-v1"
MAX_RESPONSE_BYTES = 8 * 1024 * 1024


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
        raise TypeError("expected a binary policy server response")
    value = msgpack.unpackb(payload, object_hook=_decode)
    if not isinstance(value, dict):
        raise TypeError("expected a policy server response dictionary")
    if "error" in value:
        raise RuntimeError(f"policy server: {value['error']}")
    return value


def modal_headers(url: str) -> dict[str, str]:
    """Modal proxy credentials, sent only to a secure *.modal.run endpoint."""
    endpoint = urlsplit(url)
    if endpoint.scheme != "wss" or not (endpoint.hostname or "").endswith(".modal.run"):
        return {}
    key, secret = os.environ.get("MODAL_KEY"), os.environ.get("MODAL_SECRET")
    if bool(key) != bool(secret):
        raise ValueError("Modal proxy authentication requires both MODAL_KEY and MODAL_SECRET")
    return {"Modal-Key": key, "Modal-Secret": secret} if key and secret else {}


class ChunkClient:
    """Fetch one complete action chunk per observation from a `chunk-v1` server."""

    def __init__(self, url: str, *, action_key: str, joint_count: int, timeout: float = 30):
        self.action_key = action_key
        self.joint_count = joint_count
        self.timeout = timeout
        self.server_seconds: float | None = None
        self.socket = connect(
            url, open_timeout=timeout, max_size=MAX_RESPONSE_BYTES, proxy=None, additional_headers=modal_headers(url)
        )
        try:
            self.metadata = unpack(self.socket.recv(timeout=timeout))
            self.steps = self.metadata["action_steps"]
            if type(self.steps) is not int or not 1 <= self.steps <= 63:
                raise ValueError("server action_steps must be between 1 and 63")
            self.check_format(self.metadata.get("action_format"))
        except BaseException:
            self.socket.close()
            raise

    def check_format(self, action_format: Any) -> None:
        if action_format != CHUNK_FORMAT:
            raise ValueError(f"unsupported action format {action_format!r}; expected {CHUNK_FORMAT}")

    def request(self, observation: dict) -> dict:
        payload = pack(observation)
        if self.metadata.get("request_encoding") == ENCODING:
            payload = compress_request(payload)
        self.socket.send(payload)
        return unpack(self.socket.recv(timeout=self.timeout))

    def infer(self, observation: dict) -> np.ndarray:
        """One observation in, a finite [steps, joints] chunk out."""
        self.server_seconds = None
        response = self.request(observation)
        actions = np.asarray(response.get("action", {}).get(self.action_key), dtype=np.float32)
        if actions.shape != (self.steps, self.joint_count) or not np.isfinite(actions).all():
            raise ValueError(f"server must return a complete finite {self.action_key} chunk")
        if response.get("need_obs") is not True:
            raise ValueError("chunk response must request a new observation")
        server_seconds = response.get("server_seconds")
        if isinstance(server_seconds, (int, float)):
            self.server_seconds = float(server_seconds)
        self.on_response(response)
        return actions

    def on_response(self, response: dict) -> None:
        """Hook for model-specific response fields."""

    def close(self) -> None:
        self.socket.close()
