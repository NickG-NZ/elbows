"""Build FastWAM with LeRobot and run its cached inference graph, for training and for sampling action chunks.

The graph is FastWAM's own (`FastWAM.infer_action` in LeRobot 0.7.0): one video-expert prefill over the clean
current-frame latent fills a key/value cache, then the action expert denoises against it. These helpers take
batched latents so training and evaluation can skip LeRobot's per-sample image and prompt handling.
"""

from pathlib import Path

import torch
from lerobot.configs.policies import PreTrainedConfig
from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata
from lerobot.policies.factory import make_policy
from lerobot.policies.fastwam.modeling_fastwam import _resize_frames

NORMALIZATION_EPSILON = 1e-8


def build_policy(repo_id: str, dataset_root: str, policy_overrides: dict, camera_keys: list[str]) -> torch.nn.Module:
    """Build the FastWAM policy lerobot-train would build (fastwam_base weights), restricted to `camera_keys`."""
    config = PreTrainedConfig.get_choice_class("fastwam")(**policy_overrides)
    metadata = LeRobotDatasetMetadata(repo_id, root=dataset_root)
    # In-memory only: hide unused cameras so make_policy declares just the ones we train on.
    for key in [key for key in metadata.camera_keys if key not in camera_keys]:
        del metadata.info.features[key]
    return make_policy(config, ds_meta=metadata)


def concatenated_frame(images_by_camera: dict[str, torch.Tensor], image_size: tuple[int, int]) -> torch.Tensor:
    """Resize each camera to its share of the width and concatenate in sorted key order, as LeRobot does."""
    camera_keys = sorted(images_by_camera)
    per_camera_size = (image_size[0], image_size[1] // len(camera_keys))
    resized = [_resize_frames(images_by_camera[key], per_camera_size) for key in camera_keys]
    return torch.cat(resized, dim=-1)


@torch.no_grad()
def encode_first_frame_latents(core, frames: torch.Tensor) -> torch.Tensor:
    """Encode [B, 3, H, W] frames in [0, 1] as single-frame clips, matching the inference image path."""
    clips = frames.to(device=core.device, dtype=core.torch_dtype).unsqueeze(2) * 2.0 - 1.0
    latents = core.vae.encode(clips, device=core.device, tiled=False)
    if isinstance(latents, list):
        latents = torch.stack([latent.squeeze(0) if latent.ndim == 5 else latent for latent in latents])
    return latents.to(dtype=torch.bfloat16)


class Normalizer:
    """Mean/std normalization with LeRobot's epsilon, from a latent-cache manifest's stats."""

    def __init__(self, stats: dict, key: str, device: torch.device):
        self.mean = torch.tensor(stats[key]["mean"], device=device)
        self.std = torch.tensor(stats[key]["std"], device=device)

    def normalize(self, values: torch.Tensor) -> torch.Tensor:
        return (values.float() - self.mean) / (self.std + NORMALIZATION_EPSILON)

    def unnormalize(self, values: torch.Tensor) -> torch.Tensor:
        return values.float() * (self.std + NORMALIZATION_EPSILON) + self.mean


def conditioning(core, text: dict, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Text context plus FastWAM's proprioception token, for a batch of normalized states."""
    batch_size = state.shape[0]
    context = text["context"].to(device=core.device, dtype=core.torch_dtype).expand(batch_size, -1, -1)
    context_mask = text["context_mask"].to(device=core.device).expand(batch_size, -1)
    return core._append_proprio_to_context(context, context_mask, state.to(dtype=core.torch_dtype))


@torch.no_grad()
def prefill_video_cache(core, latents: torch.Tensor, context: torch.Tensor, context_mask: torch.Tensor, actions: int):
    """Run the frozen video expert once over the clean current frame and return per-layer K/V and the mask."""
    timestep_video = torch.zeros((latents.shape[0],), dtype=latents.dtype, device=latents.device)
    video_pre = core.video_expert.pre_dit(
        x=latents,
        timestep=timestep_video,
        context=context,
        context_mask=context_mask,
        action=None,
        fuse_vae_embedding_in_latents=True,
    )
    video_seq_len = int(video_pre["tokens"].shape[1])
    attention_mask = core._build_mot_attention_mask(
        video_seq_len=video_seq_len,
        action_seq_len=actions,
        video_tokens_per_frame=int(video_pre["meta"]["tokens_per_frame"]),
        device=latents.device,
    )
    video_kv_cache = core.mot.prefill_video_cache(
        video_tokens=video_pre["tokens"],
        video_freqs=video_pre["freqs"],
        video_t_mod=video_pre["t_mod"],
        video_context_payload={"context": video_pre["context"], "mask": video_pre["context_mask"]},
        video_attention_mask=attention_mask[:video_seq_len, :video_seq_len],
    )
    action_kv = core.mot.prepare_action_kv_context(video_kv_cache, video_pre["freqs"])
    return action_kv, attention_mask, video_seq_len


def predict_action_velocity(core, noisy_action, timestep_action, context, context_mask, action_kv, mask, seq_len):
    """FastWAM's `_predict_action_noise_with_cache` without its no_grad decorator, so the action expert trains."""
    action_context = None if core.world_model_only_conditioning else context
    action_pre = core.action_expert.pre_dit(
        action_tokens=noisy_action,
        timestep=timestep_action,
        context=action_context,
        context_mask=context_mask if action_context is not None else None,
    )
    action_tokens = core.mot.forward_action_with_video_cache(
        action_tokens=action_pre["tokens"],
        action_freqs=action_pre["freqs"],
        action_t_mod=action_pre["t_mod"],
        action_context_payload=(
            None
            if core.world_model_only_conditioning
            else {"context": action_pre["context"], "mask": action_pre["context_mask"]}
        ),
        video_kv_cache=action_kv,
        attention_mask=mask,
        video_seq_len=seq_len,
    )
    return core.action_expert.post_dit(action_tokens, action_pre)


def action_velocity(core, text: dict, latents, state, noisy_action, timestep_action) -> torch.Tensor:
    """One training-time prediction: no-grad video prefill, then the action expert with gradients."""
    context, context_mask = conditioning(core, text, state)
    latents = latents.to(dtype=core.torch_dtype)
    action_kv, mask, seq_len = prefill_video_cache(core, latents, context, context_mask, noisy_action.shape[1])
    return predict_action_velocity(core, noisy_action, timestep_action, context, context_mask, action_kv, mask, seq_len)


@torch.no_grad()
def sample_action_chunk(core, text: dict, latents, state, noise: torch.Tensor, steps: int) -> torch.Tensor:
    """Denoise normalized action chunks [B, horizon, dim] as `infer_action` does, for a whole batch at once."""
    context, context_mask = conditioning(core, text, state)
    latents = latents.to(device=core.device, dtype=core.torch_dtype)
    action_kv, mask, seq_len = prefill_video_cache(core, latents, context, context_mask, noise.shape[1])
    action = noise.to(device=core.device, dtype=core.torch_dtype)
    timesteps, deltas = core.infer_action_scheduler.build_inference_schedule(
        num_inference_steps=steps, device=core.device, dtype=action.dtype
    )
    for timestep, delta in zip(timesteps, deltas, strict=True):
        timestep_action = timestep.expand(action.shape[0]).to(dtype=action.dtype)
        velocity = predict_action_velocity(
            core, action, timestep_action, context, context_mask, action_kv, mask, seq_len
        )
        action = core.infer_action_scheduler.step(velocity, delta, action)
    return action.float()


def trainable_state_dict(policy: torch.nn.Module) -> dict[str, torch.Tensor]:
    """Only the trained tensors (action expert and new SO-101 layers), in their training dtype."""
    return {name: parameter.detach().cpu() for name, parameter in policy.named_parameters() if parameter.requires_grad}


def load_trainable_state(policy: torch.nn.Module, checkpoint: Path) -> None:
    """Load a `trainable_state_dict` checkpoint over a freshly built policy."""
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    missing = [name for name, parameter in policy.named_parameters() if parameter.requires_grad and name not in state]
    if missing:
        raise ValueError(f"Checkpoint lacks {len(missing)} trainable tensors, e.g. {missing[:3]}")
    parameters = dict(policy.named_parameters())
    with torch.no_grad():
        for name, value in state.items():
            parameters[name].copy_(value.to(device=parameters[name].device, dtype=parameters[name].dtype))
