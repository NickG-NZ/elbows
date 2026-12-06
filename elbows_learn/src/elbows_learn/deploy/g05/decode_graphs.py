"""CUDA-graph replay of G0.5's token decode steps (runs inside the upstream environment).

Upstream decodes one token per step through the full model in eager mode: ~1,800 kernel launches per
token, so decoding is bound by launch overhead, not the GPU. Here each decode step is captured once
as a CUDA graph and replayed.

A graph needs fixed shapes and addresses, so the decode cache is preallocated: each full-attention
layer's keys and values live in a buffer of a fixed length, written at a position index; an
additive mask hides the unwritten slots. Upstream's layer code is unchanged: it reads the cache,
writes the new token's key and value into it, and appends them at the end, so the attended
length is the buffer length plus one, and the mask's last column is the token itself.
Linear-attention (GatedDeltaNet) states are fixed-size already; they live in static buffers too.

Only single-observation decoding (upstream's batched loop with one row) is graphed; anything else
runs upstream's code unchanged.
"""

from __future__ import annotations

import logging

import torch
from g05.models.g05.helpers.ar_helper import ARHelper
from g05.models.kv_cache import SparseKVCache

logger = logging.getLogger(__name__)

# Decode steps since the last reset, by how they ran; the server reports them with each chunk.
step_counts = {
    "graph_replays": 0,
    "eager_steps": 0,
    "capture_failures": 0,
    "graphed_decodes": 0,
    "upstream_decodes": 0,
}
enabled = True  # the server can switch graphed decoding per request, to compare in one container
LENGTH_STEP = 64  # buffer lengths are rounded up to this, so a prefix of similar length reuses a graph


class StaticDecodeCache(SparseKVCache):
    """A SparseKVCache over fixed-size buffers, for graphed decode steps.

    `get` returns whole buffers; `update` writes at the device-side position `position`.
    `length` is the number of valid positions, tracked on the host.
    """

    def __init__(self, buffers: DecodeBuffers, length: int, last_linear_layer):
        super().__init__(last_linear_layer=last_linear_layer)
        self.buffers = buffers
        self.length = length
        self.key_cache = dict(buffers.keys)
        self.value_cache = dict(buffers.values)
        for layer, state in buffers.conv_states.items():
            self.conv_states[layer] = state
        for layer, state in buffers.recurrent_states.items():
            self.recurrent_states[layer] = state

    def num_items(self) -> int:
        return self.length

    def update(self, key_states, value_states, layer_idx):
        position = self.buffers.position
        self.key_cache[layer_idx].index_copy_(2, position, key_states)
        self.value_cache[layer_idx].index_copy_(2, position, value_states)
        return self.key_cache[layer_idx], self.value_cache[layer_idx]


class DecodeBuffers:
    """Static tensors and the captured graph for one buffer length."""

    def __init__(self, prefix: SparseKVCache, capacity: int, embeds_like, mask_like, positions_like):
        self.capacity = capacity
        self.keys = {layer: k.new_zeros(*k.shape[:2], capacity, k.shape[3]) for layer, k in prefix.key_cache.items()}
        self.values = {
            layer: v.new_zeros(*v.shape[:2], capacity, v.shape[3]) for layer, v in prefix.value_cache.items()
        }
        self.conv_states = {layer: s.clone() for layer, s in prefix.conv_states.items() if s is not None}
        self.recurrent_states = {layer: s.clone() for layer, s in prefix.recurrent_states.items() if s is not None}
        self.position = torch.zeros(1, dtype=torch.long, device=embeds_like.device)
        self.embeds = torch.zeros_like(embeds_like)
        self.positions = torch.zeros_like(positions_like)
        # Attended length is the buffer plus the appended current token.
        self.mask = torch.full(
            (*mask_like.shape[:-1], capacity + 1), float("-inf"), dtype=mask_like.dtype, device=mask_like.device
        )
        self.hidden = None
        self.graph: torch.cuda.CUDAGraph | None = None
        self.eager = False  # capture failed: run steps eagerly on these buffers

    def matches(self, prefix: SparseKVCache, embeds, mask, positions) -> bool:
        return (
            set(self.keys) == set(prefix.key_cache)
            and all(
                self.keys[layer].shape[:2] == k.shape[:2] and self.keys[layer].dtype == k.dtype
                for layer, k in prefix.key_cache.items()
            )
            and set(self.conv_states) == {layer for layer, s in prefix.conv_states.items() if s is not None}
            and set(self.recurrent_states) == {layer for layer, s in prefix.recurrent_states.items() if s is not None}
            and self.embeds.shape == embeds.shape
            and self.embeds.dtype == embeds.dtype
            and self.mask.shape[:-1] == mask.shape[:-1]
            and self.mask.dtype == mask.dtype
            and self.positions.shape == positions.shape
        )

    def load(self, prefix: SparseKVCache) -> None:
        """Start a decode from this prefix: copy its keys, values and states in; hide all slots."""
        length = prefix.num_items()
        for layer, k in prefix.key_cache.items():
            self.keys[layer][:, :, :length].copy_(k)
            self.values[layer][:, :, :length].copy_(prefix.value_cache[layer])
        for layer, s in self.conv_states.items():
            s.copy_(prefix.conv_states[layer])
        for layer, s in self.recurrent_states.items():
            s.copy_(prefix.recurrent_states[layer])
        self.mask.fill_(float("-inf"))


class GraphedDecoder:
    """Routes decode steps on a StaticDecodeCache through a captured graph."""

    def __init__(self, model):
        self.model = model
        self.vlm_forward = model.vlm.forward
        self.buffers: dict[int, DecodeBuffers] = {}

    def capacity(self, prefix_length: int, max_new_tokens: int) -> int:
        needed = prefix_length + max_new_tokens + 1
        return -(-needed // LENGTH_STEP) * LENGTH_STEP

    def begin(self, prefix: SparseKVCache, max_new_tokens: int) -> StaticDecodeCache | None:
        """A static cache for this prefix, or None to decode with upstream's cache.

        Its buffers are chosen at the first decode step, which supplies the input shapes.
        """
        if not prefix.key_cache:
            return None
        cache = StaticDecodeCache.__new__(StaticDecodeCache)
        cache.prefix = prefix
        cache.length = prefix.num_items()
        cache.pending = self.capacity(cache.length, max_new_tokens)
        return cache

    def end(self, cache: StaticDecodeCache) -> SparseKVCache:
        """Leave the prefix cache as upstream's decode would: extended by the decoded tokens."""
        prefix = cache.prefix
        buffers = getattr(cache, "buffers", None)
        if buffers is None:  # no step ran: decoding stopped at the first token
            return prefix
        for layer in prefix.key_cache:
            prefix.key_cache[layer] = buffers.keys[layer][:, :, : cache.length].clone()
            prefix.value_cache[layer] = buffers.values[layer][:, :, : cache.length].clone()
        for layer, state in buffers.conv_states.items():
            prefix.conv_states[layer].copy_(state)  # upstream updates these in place
        for layer, state in buffers.recurrent_states.items():
            prefix.recurrent_states[layer] = state.clone()
        return prefix

    def step(self, cache: StaticDecodeCache, inputs_embeds, attention_mask, position_ids, **kwargs):
        capacity = getattr(cache, "pending", None)
        if capacity is not None:
            prefix = cache.prefix
            buffers = self.buffers.get(capacity)
            if buffers is None or not buffers.matches(prefix, inputs_embeds, attention_mask, position_ids):
                buffers = DecodeBuffers(prefix, capacity, inputs_embeds, attention_mask, position_ids)
                self.buffers = {capacity: buffers}  # keep one set: a new length replaces the old
            buffers.load(prefix)
            StaticDecodeCache.__init__(cache, buffers, cache.length, prefix.last_linear_layer)
            del cache.pending
        buffers = cache.buffers
        length = cache.length
        if length >= buffers.capacity:
            raise RuntimeError("decode ran past the static cache")
        if attention_mask.shape[-1] != length + 1 or inputs_embeds.shape[1] != 1:
            raise RuntimeError("graphed decode expects one new token attending to the whole cache")

        buffers.embeds.copy_(inputs_embeds)
        buffers.positions.copy_(position_ids)
        buffers.mask[..., :length].copy_(attention_mask[..., :length])
        buffers.mask[..., buffers.capacity :].copy_(attention_mask[..., length : length + 1])
        buffers.position.fill_(length)

        def body():
            hidden, _ = self.vlm_forward(
                inputs_embeds=buffers.embeds,
                attention_mask=buffers.mask,
                position_ids=buffers.positions,
                kv_cache=cache,
                **kwargs,
            )
            # GatedDeltaNet returns new recurrent states; keep them in the static buffers.
            for layer, state in buffers.recurrent_states.items():
                new = cache.recurrent_states[layer]
                if new is not state:
                    state.copy_(new)
                    cache.recurrent_states[layer] = state
            return hidden

        if buffers.graph is None:
            # Eager: the first step on new buffers (warming kernels and Triton autotuning), then
            # capture. Capturing records without executing, so the step's state advances once.
            hidden = body()
            if not buffers.eager:
                buffers.hidden = torch.empty_like(hidden)
                graph = torch.cuda.CUDAGraph()
                try:
                    torch.cuda.synchronize()
                    with torch.cuda.graph(graph):
                        buffers.hidden.copy_(body())
                    buffers.graph = graph
                    logger.info("Captured the decode step as a CUDA graph (cache length %d)", buffers.capacity)
                except Exception:
                    logger.exception("CUDA-graph capture failed; decoding eagerly on the static cache")
                    buffers.eager = True
                    step_counts["capture_failures"] += 1
            step_counts["eager_steps"] += 1
            cache.length += 1
            return hidden, cache

        buffers.graph.replay()
        step_counts["graph_replays"] += 1
        cache.length += 1
        return buffers.hidden.clone(), cache


def install(model_holder) -> GraphedDecoder:
    """Route G0.5 decode through CUDA graphs. `model_holder` is the policy (has `.model`)."""
    model = model_holder.model
    decoder = GraphedDecoder(model)
    original_forward = model.vlm.forward
    original_infer_batched = ARHelper._infer_batched
    original_snapshot = ARHelper._snapshot_sparse_states
    original_restore = ARHelper._restore_sparse_states

    def vlm_forward(*args, kv_cache=None, **kwargs):
        if isinstance(kv_cache, StaticDecodeCache) and not args:
            return decoder.step(kv_cache, **kwargs)
        return original_forward(*args, kv_cache=kv_cache, **kwargs)

    model.vlm.forward = vlm_forward

    def infer_batched(self, model, last_hidden, attention_mask, pixel_values, max_new_tokens, **kwargs):
        prefix = kwargs.get("past_key_values")
        graphable = (
            enabled
            and kwargs.get("return_kv_cache", False)
            and isinstance(prefix, SparseKVCache)
            and not isinstance(prefix, StaticDecodeCache)
            and last_hidden.size(0) == 1
        )
        cache = decoder.begin(prefix, max_new_tokens) if graphable else None
        step_counts["graphed_decodes" if cache is not None else "upstream_decodes"] += 1
        if cache is None:
            return original_infer_batched(
                self, model, last_hidden, attention_mask, pixel_values, max_new_tokens, **kwargs
            )
        result = original_infer_batched(
            self,
            model,
            last_hidden,
            attention_mask,
            pixel_values,
            max_new_tokens,
            **{**kwargs, "past_key_values": cache},
        )
        result["past_key_values"] = decoder.end(cache)
        return result

    # With one row, no row is ever finished while decoding continues (the loop stops when all are),
    # so upstream's per-step snapshot and restore of finished rows' states select nothing. Skipping
    # them removes boolean indexing (a device-to-host sync) per linear-attention layer per step.
    def snapshot(cache, frozen_rows):
        if frozen_rows.numel() == 1:
            return None
        return original_snapshot(cache, frozen_rows)

    def restore(cache, snapshot_value):
        if snapshot_value is None:
            return None
        return original_restore(cache, snapshot_value)

    ARHelper._infer_batched = infer_batched
    ARHelper._snapshot_sparse_states = staticmethod(snapshot)
    ARHelper._restore_sparse_states = staticmethod(restore)
    return decoder
