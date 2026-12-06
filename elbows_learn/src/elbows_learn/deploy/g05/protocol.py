"""G0.5 client for the shared chunk protocol, with compatibility for upstream per-step servers.

Reference: OpenGalaxea/GalaxeaVLA scripts/serve_policy.py and
src/g05/utils/websocket/msgpack.py (inspected 2026-12-03).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from elbows_learn.deploy.protocol import CHUNK_FORMAT, ChunkClient, pack, unpack

__all__ = ["PolicyClient", "pack", "unpack"]


class PolicyClient(ChunkClient):
    """Fetch a complete `right_arm` chunk, recording G0.5's per-stage timing and generated tokens."""

    def __init__(self, url: str, timeout: float = 30):
        # From the last chunk, when the server reports them: per-stage model time and the model's
        # chain-of-thought text.
        self.server_timing_ms: dict[str, float] | None = None
        self.cot_text: str | None = None
        super().__init__(url, action_key="right_arm", joint_count=6, timeout=timeout)

    def check_format(self, action_format: Any) -> None:
        if action_format not in (None, CHUNK_FORMAT):  # None: upstream's per-step server
            raise ValueError("unsupported G0.5 action format")

    def infer(self, observation: dict) -> np.ndarray:
        self.server_timing_ms = None
        self.cot_text = None
        if self.metadata.get("action_format") == CHUNK_FORMAT:
            return super().infer(observation)
        self.server_seconds = None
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

    def on_response(self, response: dict) -> None:
        timing = response.get("timing_ms")
        if isinstance(timing, dict):
            self.server_timing_ms = {str(key): float(value) for key, value in timing.items()}
        cot_text = response.get("cot_text")
        if isinstance(cot_text, list):  # upstream batches it; one observation per request here
            cot_text = cot_text[0] if cot_text else None
        if isinstance(cot_text, str):
            self.cot_text = cot_text
