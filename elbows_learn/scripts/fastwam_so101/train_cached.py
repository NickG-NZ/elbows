"""Train FastWAM's action expert from cached first-frame latents, with the video expert frozen.

Run inside the Modal image (see modal_app.py). Each step runs FastWAM's inference graph: one no-grad video prefill
over the current frame's cached latent, then the action expert with gradients. Because the current frame always
has timestep 0 and cannot attend to future frames, this equals LeRobot's joint training path for the action loss
when the video expert is frozen and the video loss is off. `check_equivalence` verifies that numerically first.
"""

import json
import sys
import time
from pathlib import Path

import torch
from latent_cache import build_policy
from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata
from lerobot.datasets.factory import resolve_delta_timestamps
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.factory import make_pre_post_processors

NORMALIZATION_EPSILON = 1e-8
GRADIENT_CLIP_NORM = 10.0  # LeRobot's AdamWConfig default.


class CachedFrames:
    """All cached episodes on the GPU, indexed by a flat frame number."""

    def __init__(self, cache_dir: Path, episodes: list[int], action_horizon: int, device: torch.device):
        manifest = json.loads((cache_dir / "manifest.json").read_text())
        stats = manifest["stats"]
        state_mean = torch.tensor(stats["observation.state"]["mean"])
        state_std = torch.tensor(stats["observation.state"]["std"])
        action_mean = torch.tensor(stats["action"]["mean"])
        action_std = torch.tensor(stats["action"]["std"])
        latents, states, actions, episode_of_frame, frame_of_episode, episode_length = [], [], [], [], [], []
        for episode in episodes:
            content = torch.load(cache_dir / f"episode_{episode:06d}.pt")
            length = content["latents"].shape[0]
            latents.append(content["latents"])
            states.append((content["state"].float() - state_mean) / (state_std + NORMALIZATION_EPSILON))
            actions.append((content["action"].float() - action_mean) / (action_std + NORMALIZATION_EPSILON))
            episode_of_frame.append(torch.full((length,), len(episode_length)))
            frame_of_episode.append(torch.arange(length))
            episode_length.append(length)
        self.latents = torch.cat(latents).to(device)
        self.states = torch.cat(states).to(device)
        self.actions = torch.cat(actions).to(device)
        lengths = torch.tensor(episode_length)
        starts = torch.cumsum(lengths, 0) - lengths
        self.episode_start = starts.to(device)
        self.episode_end = (starts + lengths - 1).to(device)  # Inclusive flat index of each episode's last frame.
        self.episode_of_frame = torch.cat(episode_of_frame).to(device)
        self.frame_of_episode = torch.cat(frame_of_episode).to(device)
        self.flat_index = {episode: int(start) for episode, start in zip(episodes, starts.tolist(), strict=True)}
        self.action_offsets = torch.arange(action_horizon, device=device)
        self.text = torch.load(cache_dir / "text.pt")

    def __len__(self) -> int:
        return self.latents.shape[0]

    def batch(self, flat_frames: torch.Tensor) -> dict[str, torch.Tensor]:
        """Current latent and state plus the next action_horizon actions, edge-padded at episode end."""
        last_frame = self.episode_end[self.episode_of_frame[flat_frames]]
        wanted = flat_frames.unsqueeze(1) + self.action_offsets.unsqueeze(0)
        action_is_pad = wanted > last_frame.unsqueeze(1)
        clamped = torch.minimum(wanted, last_frame.unsqueeze(1))
        return {
            "latents": self.latents[flat_frames],
            "state": self.states[flat_frames],
            "action": self.actions[clamped],
            "action_is_pad": action_is_pad,
        }


def prefill_video_cache(core, latents: torch.Tensor, context: torch.Tensor, context_mask: torch.Tensor, actions: int):
    """Run the frozen video expert once over the clean current frame and return per-layer K/V and the mask."""
    with torch.no_grad():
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


def conditioning(core, frames: CachedFrames, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    batch_size = state.shape[0]
    context = frames.text["context"].to(device=core.device, dtype=core.torch_dtype).expand(batch_size, -1, -1)
    context_mask = frames.text["context_mask"].to(device=core.device).expand(batch_size, -1)
    return core._append_proprio_to_context(context, context_mask, state.to(dtype=core.torch_dtype))


def cached_action_prediction(core, frames: CachedFrames, batch: dict, noisy_action, timestep_action):
    context, context_mask = conditioning(core, frames, batch["state"])
    latents = batch["latents"].to(dtype=core.torch_dtype)
    action_kv, mask, seq_len = prefill_video_cache(core, latents, context, context_mask, noisy_action.shape[1])
    return predict_action_velocity(core, noisy_action, timestep_action, context, context_mask, action_kv, mask, seq_len)


def check_equivalence(policy, frames: CachedFrames, repo_id: str, dataset_root: str, probes: list[tuple[int, int]]):
    """Compare inputs and action predictions from LeRobot's full training path with the cached path."""
    core = policy.model
    metadata = LeRobotDatasetMetadata(repo_id, root=dataset_root)
    dataset = LeRobotDataset(
        repo_id, root=dataset_root, delta_timestamps=resolve_delta_timestamps(policy.config, metadata)
    )
    preprocessor, _ = make_pre_post_processors(policy.config, dataset_stats=metadata.stats)
    flat_frames = [frames.flat_index[episode] + frame for episode, frame in probes]
    dataset_rows = [int(dataset.meta.episodes["dataset_from_index"][episode]) + frame for episode, frame in probes]
    batch = torch.utils.data.default_collate([dataset[row] for row in dataset_rows])
    batch = preprocessor(batch)
    cached = frames.batch(torch.tensor(flat_frames, device=core.device))

    with torch.no_grad():
        sample = policy._batch_to_training_sample(batch)
        inputs = core.build_inputs(sample)
        generator = torch.Generator(device=core.device).manual_seed(0)
        batch_size = len(probes)
        noisy_action = torch.randn(cached["action"].shape, generator=generator, device=core.device).to(core.torch_dtype)
        timestep_action = torch.rand((batch_size,), generator=generator, device=core.device).to(core.torch_dtype) * 900
        timestep_video = torch.rand((batch_size,), generator=generator, device=core.device).to(core.torch_dtype) * 900
        video_noise = torch.randn(inputs["input_latents"].shape, generator=generator, device=core.device)
        noisy_video = core.train_video_scheduler.add_noise(
            inputs["input_latents"], video_noise.to(core.torch_dtype), timestep_video
        )
        noisy_video[:, :, 0:1] = inputs["first_frame_latents"]
        targets = {
            "latents": noisy_video,
            "noisy_action": noisy_action,
            "timestep_video": timestep_video,
            "timestep_action": timestep_action,
        }
        _, full_prediction = core._run_training_mot(inputs=inputs, targets=targets)
        cached_prediction = cached_action_prediction(core, frames, cached, noisy_action, timestep_action)
        full_latent_batch = {**cached, "latents": inputs["first_frame_latents"]}
        cached_graph_full_latent = cached_action_prediction(
            core, frames, full_latent_batch, noisy_action, timestep_action
        )

    def max_difference(first: torch.Tensor, second: torch.Tensor) -> float:
        return float((first.float() - second.float()).abs().max())

    report = {
        "probes": probes,
        "state_max_abs_diff": max_difference(batch["observation.state"][:, 0], cached["state"]),
        "action_max_abs_diff": max_difference(batch["action"], cached["action"]),
        "action_pad_equal": bool(torch.equal(batch["action_is_pad"].to(core.device), cached["action_is_pad"])),
        "latent_max_abs_diff": max_difference(inputs["first_frame_latents"], cached["latents"]),
        "latent_abs_mean": float(inputs["first_frame_latents"].float().abs().mean()),
        "graph_only_prediction_max_abs_diff": max_difference(full_prediction, cached_graph_full_latent),
        "end_to_end_prediction_max_abs_diff": max_difference(full_prediction, cached_prediction),
        "prediction_abs_mean": float(full_prediction.float().abs().mean()),
    }
    print(json.dumps(report, indent=2), flush=True)
    return report


def train(
    cache_dir: str,
    repo_id: str,
    dataset_root: str,
    policy_overrides: dict,
    train_episodes: list[int],
    steps: int,
    batch_size: int,
    output_dir: str,
) -> dict:
    torch.manual_seed(0)
    policy = build_policy(repo_id, dataset_root, policy_overrides)
    policy.train()
    core = policy.model
    frames = CachedFrames(Path(cache_dir), train_episodes, policy.config.action_horizon, core.device)
    equivalence = check_equivalence(
        policy, frames, repo_id, dataset_root, probes=[(train_episodes[0], 10), (train_episodes[1], 0)]
    )
    parameters = policy.get_optim_params()
    optimizer = torch.optim.AdamW(
        parameters, lr=policy.config.optimizer_lr, weight_decay=policy.config.optimizer_weight_decay
    )
    print(f"trainable parameters: {sum(parameter.numel() for parameter in parameters):,}", flush=True)
    step_seconds, losses = [], []
    for step in range(1, steps + 1):
        torch.cuda.synchronize()
        started = time.perf_counter()
        flat_frames = torch.randint(0, len(frames), (batch_size,), device=core.device)
        batch = frames.batch(flat_frames)
        action = batch["action"].to(core.torch_dtype)
        timestep_action = core.train_action_scheduler.sample_training_t(
            batch_size=batch_size, device=core.device, dtype=action.dtype
        )
        noise = torch.randn_like(action)
        noisy_action = core.train_action_scheduler.add_noise(action, noise, timestep_action)
        target_action = core.train_action_scheduler.training_target(action, noise, timestep_action)
        prediction = cached_action_prediction(core, frames, batch, noisy_action, timestep_action)
        loss = core._compute_training_action_loss(
            inputs={"action_is_pad": batch["action_is_pad"]},
            pred_action=prediction,
            target_action=target_action,
            timestep_action=timestep_action,
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, GRADIENT_CLIP_NORM)
        optimizer.step()
        torch.cuda.synchronize()
        step_seconds.append(time.perf_counter() - started)
        losses.append(float(loss.detach()))
        if step % 10 == 0 or step == 1:
            print(f"step {step} loss {losses[-1]:.4f} step_s {step_seconds[-1]:.3f}", flush=True)

    steady = step_seconds[5:] or step_seconds
    mean_step = sum(steady) / len(steady)
    summary = {
        "equivalence": equivalence,
        "steps": steps,
        "batch_size": batch_size,
        "train_frames": len(frames),
        "mean_step_seconds": mean_step,
        "samples_per_second": batch_size / mean_step,
        "peak_memory_gb": torch.cuda.max_memory_allocated() / 1e9,
        "first_loss": losses[0],
        "last_10_mean_loss": sum(losses[-10:]) / len(losses[-10:]),
    }
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)
    return summary


if __name__ == "__main__":
    arguments = json.loads(sys.argv[1])
    train(**arguments)
