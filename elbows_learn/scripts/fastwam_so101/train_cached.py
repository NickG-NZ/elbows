"""Train FastWAM's action expert from cached first-frame latents, with the video expert frozen.

Run inside the Modal image (see modal_app.py). Each step runs FastWAM's inference graph: one no-grad video prefill
over the current frame's cached latent, then the action expert with gradients. Because the current frame always
has timestep 0 and cannot attend to future frames, this equals LeRobot's joint training path for the action loss
when the video expert is frozen and the video loss is off. `check_equivalence` verifies that numerically first.

Validation loss on held-out episodes selects the checkpoint; the selected checkpoint is then scored on the test
episodes by sampling action chunks and comparing them with the recorded commands in the dataset's units.
"""

import json
import sys
import time
from pathlib import Path

import torch
from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata
from lerobot.datasets.factory import resolve_delta_timestamps
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.factory import make_pre_post_processors
from policy import (
    Normalizer,
    action_velocity,
    build_policy,
    load_trainable_state,
    sample_action_chunk,
    trainable_state_dict,
)

GRADIENT_CLIP_NORM = 10.0  # LeRobot's AdamWConfig default.
VALIDATION_FRAME_STRIDE = 4
TEST_FRAME_STRIDE = 15
EVALUATION_BATCH_SIZE = 64
ARM_JOINTS = slice(0, 5)
GRIPPER_JOINT = 5


class CachedFrames:
    """Cached episodes on the GPU, indexed by a flat frame number."""

    def __init__(self, cache_dir: Path, episodes: list[int], action_horizon: int, device: torch.device):
        manifest = json.loads((cache_dir / "manifest.json").read_text())
        self.state_normalizer = Normalizer(manifest["stats"], "observation.state", device)
        self.action_normalizer = Normalizer(manifest["stats"], "action", device)
        latents, states, actions, episode_of_frame, episode_length = [], [], [], [], []
        for episode in episodes:
            content = torch.load(cache_dir / f"episode_{episode:06d}.pt")
            length = content["latents"].shape[0]
            latents.append(content["latents"])
            states.append(content["state"].float())
            actions.append(content["action"].float())
            episode_of_frame.append(torch.full((length,), len(episode_length)))
            episode_length.append(length)
        self.latents = torch.cat(latents).to(device)
        self.raw_states = torch.cat(states).to(device)
        self.raw_actions = torch.cat(actions).to(device)
        self.states = self.state_normalizer.normalize(self.raw_states)
        self.actions = self.action_normalizer.normalize(self.raw_actions)
        lengths = torch.tensor(episode_length)
        starts = torch.cumsum(lengths, 0) - lengths
        self.episode_end = (starts + lengths - 1).to(device)  # Inclusive flat index of each episode's last frame.
        self.episode_of_frame = torch.cat(episode_of_frame).to(device)
        self.flat_index = {episode: int(start) for episode, start in zip(episodes, starts.tolist(), strict=True)}
        self.episode_lengths = dict(zip(episodes, episode_length, strict=True))
        self.action_offsets = torch.arange(action_horizon, device=device)
        self.text = torch.load(cache_dir / "text.pt")

    def __len__(self) -> int:
        return self.latents.shape[0]

    def strided_frames(self, stride: int) -> torch.Tensor:
        """Every `stride`-th frame of each episode, starting at its first frame."""
        indices = [
            self.flat_index[episode] + frame
            for episode, length in self.episode_lengths.items()
            for frame in range(0, length, stride)
        ]
        return torch.tensor(indices, device=self.latents.device)

    def batch(self, flat_frames: torch.Tensor) -> dict[str, torch.Tensor]:
        """Current latent and state plus the next action_horizon actions, edge-padded at episode end."""
        last_frame = self.episode_end[self.episode_of_frame[flat_frames]]
        wanted = flat_frames.unsqueeze(1) + self.action_offsets.unsqueeze(0)
        action_is_pad = wanted > last_frame.unsqueeze(1)
        clamped = torch.minimum(wanted, last_frame.unsqueeze(1))
        return {
            "latents": self.latents[flat_frames],
            "state": self.states[flat_frames],
            "raw_state": self.raw_states[flat_frames],
            "action": self.actions[clamped],
            "raw_action": self.raw_actions[clamped],
            "action_is_pad": action_is_pad,
        }


def flow_matching_loss(core, frames: CachedFrames, batch: dict, noise, timestep_action) -> torch.Tensor:
    """FastWAM's action loss for one batch, given its noise and timesteps."""
    action = batch["action"].to(core.torch_dtype)
    noisy_action = core.train_action_scheduler.add_noise(action, noise, timestep_action)
    target_action = core.train_action_scheduler.training_target(action, noise, timestep_action)
    prediction = action_velocity(core, frames.text, batch["latents"], batch["state"], noisy_action, timestep_action)
    return core._compute_training_action_loss(
        inputs={"action_is_pad": batch["action_is_pad"]},
        pred_action=prediction,
        target_action=target_action,
        timestep_action=timestep_action,
    )


class ValidationSet:
    """Fixed validation frames, noise and timesteps, so successive losses are comparable."""

    def __init__(self, core, frames: CachedFrames, stride: int):
        self.frames = frames
        self.flat_frames = frames.strided_frames(stride)
        count = len(self.flat_frames)
        shape = (count, len(frames.action_offsets), frames.actions.shape[1])
        # Draw once from the training distributions with a fixed seed, without disturbing training's RNG.
        with torch.random.fork_rng(devices=[core.device]):
            torch.manual_seed(1234)
            self.noise = torch.randn(shape, device=core.device).to(core.torch_dtype)
            self.timesteps = core.train_action_scheduler.sample_training_t(
                batch_size=count, device=core.device, dtype=core.torch_dtype
            )

    @torch.no_grad()
    def loss(self, core) -> float:
        total, count = 0.0, 0
        for start in range(0, len(self.flat_frames), EVALUATION_BATCH_SIZE):
            rows = slice(start, start + EVALUATION_BATCH_SIZE)
            batch = self.frames.batch(self.flat_frames[rows])
            loss = flow_matching_loss(core, self.frames, batch, self.noise[rows], self.timesteps[rows])
            size = batch["latents"].shape[0]
            total += float(loss) * size
            count += size
        return total / count


@torch.no_grad()
def score_chunks(core, frames: CachedFrames, flat_frames: torch.Tensor, steps: int, seed: int) -> dict:
    """Sample action chunks and compare them with recorded commands in the dataset's units.

    Reports mean absolute error over the whole chunk and over the first 8 commands, for the five arm joints and the
    gripper, against holding the current measured state as a baseline.
    """
    generator = torch.Generator(device=core.device).manual_seed(seed)
    errors = {"policy": [], "hold_state": []}
    masks = []
    for start in range(0, len(flat_frames), EVALUATION_BATCH_SIZE):
        batch = frames.batch(flat_frames[start : start + EVALUATION_BATCH_SIZE])
        noise = torch.randn(batch["action"].shape, generator=generator, device=core.device)
        normalized = sample_action_chunk(core, frames.text, batch["latents"], batch["state"], noise, steps)
        predicted = frames.action_normalizer.unnormalize(normalized)
        errors["policy"].append((predicted - batch["raw_action"]).abs())
        errors["hold_state"].append((batch["raw_state"].unsqueeze(1) - batch["raw_action"]).abs())
        masks.append(~batch["action_is_pad"])
    valid = torch.cat(masks).unsqueeze(-1).float()
    report = {"windows": len(flat_frames), "denoising_steps": steps}
    for name, parts in errors.items():
        error = torch.cat(parts)
        for span_name, span in (("chunk", slice(None)), ("first_8", slice(0, 8))):
            weight = valid[:, span]
            per_joint = (error[:, span] * weight).sum((0, 1)) / weight.sum((0, 1))
            report[f"{name}_{span_name}_arm_mae"] = float(per_joint[ARM_JOINTS].mean())
            report[f"{name}_{span_name}_gripper_mae"] = float(per_joint[GRIPPER_JOINT])
            report[f"{name}_{span_name}_per_joint_mae"] = per_joint.tolist()
    return report


def check_equivalence(policy, frames: CachedFrames, repo_id: str, dataset_root: str, probes: list[tuple[int, int]]):
    """Compare inputs and action predictions from LeRobot's full training path with the cached path."""
    core = policy.model
    camera_keys = list(policy.config.image_features)
    metadata = LeRobotDatasetMetadata(repo_id, root=dataset_root)
    dataset = LeRobotDataset(
        repo_id, root=dataset_root, delta_timestamps=resolve_delta_timestamps(policy.config, metadata)
    )
    preprocessor, _ = make_pre_post_processors(policy.config, dataset_stats=metadata.stats)
    flat_frames = [frames.flat_index[episode] + frame for episode, frame in probes]
    dataset_rows = [int(dataset.meta.episodes["dataset_from_index"][episode]) + frame for episode, frame in probes]
    rows = [dataset[row] for row in dataset_rows]
    unused = [
        key for key in rows[0] if key.startswith("observation.images.") and key.split("_is_pad")[0] not in camera_keys
    ]
    batch = torch.utils.data.default_collate([{k: v for k, v in row.items() if k not in unused} for row in rows])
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
        cached_prediction = action_velocity(
            core, frames.text, cached["latents"], cached["state"], noisy_action, timestep_action
        )
        cached_graph_full_latent = action_velocity(
            core, frames.text, inputs["first_frame_latents"], cached["state"], noisy_action, timestep_action
        )

    def max_difference(first: torch.Tensor, second: torch.Tensor) -> float:
        return float((first.float() - second.float()).abs().max())

    report = {
        "probes": probes,
        "camera_keys": camera_keys,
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
    camera_keys: list[str],
    train_episodes: list[int],
    validation_episodes: list[int],
    test_episodes: list[int],
    epochs: float,
    batch_size: int,
    validation_every: int,
    output_dir: str,
    time_limit_seconds: float,
) -> dict:
    started_at = time.perf_counter()
    torch.manual_seed(0)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    policy = build_policy(repo_id, dataset_root, policy_overrides, camera_keys)
    policy.train()
    core = policy.model
    horizon = policy.config.action_horizon
    frames = CachedFrames(Path(cache_dir), train_episodes, horizon, core.device)
    validation_frames = CachedFrames(Path(cache_dir), validation_episodes, horizon, core.device)
    validation = ValidationSet(core, validation_frames, VALIDATION_FRAME_STRIDE)
    equivalence = check_equivalence(
        policy, frames, repo_id, dataset_root, probes=[(train_episodes[0], 10), (train_episodes[1], 0)]
    )
    parameters = policy.get_optim_params()
    optimizer = torch.optim.AdamW(
        parameters, lr=policy.config.optimizer_lr, weight_decay=policy.config.optimizer_weight_decay
    )
    steps = int(epochs * len(frames) / batch_size)
    print(f"trainable parameters: {sum(p.numel() for p in parameters):,}; steps: {steps}", flush=True)

    history = [{"step": 0, "validation_loss": validation.loss(core)}]
    print(json.dumps(history[-1]), flush=True)
    best = {"step": 0, "validation_loss": history[0]["validation_loss"]}
    torch.save(trainable_state_dict(policy), output / "best.pt")
    step_seconds, recent_losses = [], []
    completed = 0
    for step in range(1, steps + 1):
        torch.cuda.synchronize()
        step_started = time.perf_counter()
        batch = frames.batch(torch.randint(0, len(frames), (batch_size,), device=core.device))
        timestep_action = core.train_action_scheduler.sample_training_t(
            batch_size=batch_size, device=core.device, dtype=core.torch_dtype
        )
        noise = torch.randn_like(batch["action"].to(core.torch_dtype))
        loss = flow_matching_loss(core, frames, batch, noise, timestep_action)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, GRADIENT_CLIP_NORM)
        optimizer.step()
        torch.cuda.synchronize()
        step_seconds.append(time.perf_counter() - step_started)
        recent_losses.append(float(loss.detach()))
        completed = step
        out_of_time = time.perf_counter() - started_at > time_limit_seconds
        if step % validation_every == 0 or step == steps or out_of_time:
            entry = {
                "step": step,
                "epoch": step * batch_size / len(frames),
                "train_loss": sum(recent_losses) / len(recent_losses),
                "validation_loss": validation.loss(core),
            }
            recent_losses = []
            history.append(entry)
            if entry["validation_loss"] < best["validation_loss"]:
                best = {"step": step, "validation_loss": entry["validation_loss"]}
                torch.save(trainable_state_dict(policy), output / "best.pt")
            (output / "history.json").write_text(json.dumps(history, indent=2) + "\n")
            print(json.dumps(entry), flush=True)
        elif step % 100 == 0:
            print(f"step {step} loss {recent_losses[-1]:.4f} step_s {step_seconds[-1]:.3f}", flush=True)
        if out_of_time:
            print(f"stopping at step {step}: time limit reached", flush=True)
            break

    torch.save(trainable_state_dict(policy), output / "last.pt")
    policy.eval()
    load_trainable_state(policy, output / "best.pt")
    test_frames = CachedFrames(Path(cache_dir), test_episodes, horizon, core.device)
    test = score_chunks(
        core, test_frames, test_frames.strided_frames(TEST_FRAME_STRIDE), policy.config.num_inference_steps, seed=0
    )
    steady = step_seconds[5:] or step_seconds
    mean_step = sum(steady) / len(steady)
    summary = {
        "equivalence": equivalence,
        "camera_keys": camera_keys,
        "image_size": list(policy.config.image_size),
        "planned_steps": steps,
        "completed_steps": completed,
        "batch_size": batch_size,
        "train_frames": len(frames),
        "epochs_completed": completed * batch_size / len(frames),
        "mean_step_seconds": mean_step,
        "samples_per_second": batch_size / mean_step,
        "peak_memory_gb": torch.cuda.max_memory_allocated() / 1e9,
        "best": best,
        "test": test,
        "wall_seconds": time.perf_counter() - started_at,
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)
    return summary


if __name__ == "__main__":
    arguments = json.loads(sys.argv[1])
    train(**arguments)
