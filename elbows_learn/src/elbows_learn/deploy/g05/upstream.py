"""Launch the unchanged upstream policy with a negotiated lossless wire envelope.

This file runs inside the isolated upstream environment; it doesn't load hardware.
"""

import functools
import importlib.util
import sys
import time

import numpy as np
from transport import ENCODING, decompress_request


class TimedInferencer:
    """Upstream's inferencer, keeping the per-stage timing of its last inference.

    With `profile_next` set, the next inference runs under the torch profiler and `profile` holds a
    text summary of it. Profiling runs on the inference thread, where the model's ops execute.
    """

    def __init__(self, inferencer):
        self.inferencer = inferencer
        self.timing_ms: dict[str, float] = {}
        self.profile_next = False
        self.profile: str | None = None

    def infer(self, obs_dicts):
        if not self.profile_next:
            results, timing = self.inferencer.infer_with_timing(obs_dicts)
        else:
            self.profile_next = False
            results, timing, self.profile = profiled(self.inferencer.infer_with_timing, obs_dicts)
        self.timing_ms = {key: float(value) for key, value in timing.items()}
        torch = sys.modules.get("torch")  # loaded by upstream on the server; absent in local tests
        if torch is not None and torch.cuda.is_available():
            self.timing_ms["peak_gpu_memory_mb"] = torch.cuda.max_memory_allocated() / 2**20
        cuda_graphs = sys.modules.get("cuda_graphs")
        if cuda_graphs is not None:
            self.timing_ms.update({f"cuda_graphs_{key}": float(n) for key, n in cuda_graphs.step_counts.items()})
            for key in cuda_graphs.step_counts:
                cuda_graphs.step_counts[key] = 0
        return results


def profiled(infer_with_timing, obs_dicts):
    """Run one inference under the torch profiler; summarize CPU ops, GPU kernels and recompiles."""
    import torch
    from torch._dynamo.utils import counters
    from torch.profiler import ProfilerActivity, profile

    before = {group: dict(values) for group, values in counters.items()}
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        results, timing = infer_with_timing(obs_dicts)
        torch.cuda.synchronize()
    events = prof.key_averages()
    kernels = [e for e in events if e.device_type == torch.autograd.DeviceType.CUDA]
    gpu_us = sum(e.self_device_time_total for e in kernels)
    launches = sum(e.count for e in kernels)
    recompiles = {
        f"{group}.{key}": value - before.get(group, {}).get(key, 0)
        for group, values in counters.items()
        for key, value in values.items()
        if value != before.get(group, {}).get(key, 0)
    }
    summary = "\n\n".join(
        [
            (
                f"total GPU kernel time {gpu_us / 1000:.1f} ms over {launches} kernel launches; "
                f"forward {timing.get('forward_inference_total_ms', float('nan')):.1f} ms"
            ),
            f"dynamo counter changes: {recompiles}",
            events.table(sort_by="self_cpu_time_total", row_limit=30, max_name_column_width=70),
            events.table(sort_by="self_device_time_total", row_limit=20, max_name_column_width=70),
        ]
    )
    return results, timing, summary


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
            timed.profile_next = bool(observation.pop("__profile__", False))
            seed = observation.pop("__seed__", None)
            if seed is not None:  # reproducible flow-matching noise, for comparing server versions
                import torch

                torch.manual_seed(int(seed))
            graphs = observation.pop("__cuda_graphs__", None)
            if graphs is not None and "cuda_graphs" in sys.modules:
                sys.modules["cuda_graphs"].enabled = bool(graphs)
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
            if timed.profile is not None:
                response["profile"] = timed.profile
                timed.profile = None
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


def cuda_graphs_on_inferencer_creation() -> None:
    """Install CUDA-graph replay (cuda_graphs.py) on the policy the server builds."""
    import cuda_graphs
    from g05.models.g05.inferencer import PolicyInferencer

    original_init = PolicyInferencer.__init__

    def init(self, policy, *args, **kwargs):
        original_init(self, policy, *args, **kwargs)
        cuda_graphs.install(policy)

    PolicyInferencer.__init__ = init


def main() -> None:
    cuda_graphs_on_inferencer_creation()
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
