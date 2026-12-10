"""Precompute FastWAM inputs per frame: first-frame VAE latents, raw state and actions, text context.

Run inside the Modal image (see modal_app.py). With the video expert frozen and the video loss off, the action
loss only sees the current frame's clean latent, so each frame is encoded once and reused by every epoch.
"""

import json
import sys
from pathlib import Path

import torch
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from policy import build_policy, concatenated_frame, encode_first_frame_latents

ENCODE_BATCH_SIZE = 32


def build_cache(repo_id: str, dataset_root: str, cache_dir: str, policy_overrides: dict, camera_keys: list[str]):
    output = Path(cache_dir)
    output.mkdir(parents=True, exist_ok=True)
    policy = build_policy(repo_id, dataset_root, policy_overrides, camera_keys)
    policy.eval()
    config = policy.config
    dataset = LeRobotDataset(repo_id, root=dataset_root)
    missing = set(camera_keys) - set(dataset.meta.video_keys)
    if missing:
        raise ValueError(f"Dataset lacks cameras {sorted(missing)}")
    tasks = sorted(set(dataset.meta.tasks.index))
    if len(tasks) != 1:
        raise ValueError(f"Expected one task for a shared text context, found {tasks}")
    prompt = config.prompt_template.format(task=tasks[0])
    with torch.no_grad():
        context, context_mask = policy.model.encode_prompt(prompt)
    torch.save({"context": context.cpu(), "context_mask": context_mask.cpu(), "prompt": prompt}, output / "text.pt")

    loader = torch.utils.data.DataLoader(dataset, batch_size=ENCODE_BATCH_SIZE, shuffle=False, num_workers=8)
    episode_latents: dict[int, list[torch.Tensor]] = {}
    episode_frames: dict[int, list[torch.Tensor]] = {}
    episode_states: dict[int, list[torch.Tensor]] = {}
    episode_actions: dict[int, list[torch.Tensor]] = {}
    for batch_number, batch in enumerate(loader):
        frames = concatenated_frame({key: batch[key] for key in camera_keys}, tuple(config.image_size))
        latents = encode_first_frame_latents(policy.model, frames).cpu()
        for row in range(latents.shape[0]):
            episode = int(batch["episode_index"][row])
            episode_latents.setdefault(episode, []).append(latents[row])
            episode_frames.setdefault(episode, []).append(batch["frame_index"][row])
            episode_states.setdefault(episode, []).append(batch["observation.state"][row])
            episode_actions.setdefault(episode, []).append(batch["action"][row])
        if batch_number % 100 == 0:
            print(f"encoded {batch_number * ENCODE_BATCH_SIZE} / {len(dataset)} frames", flush=True)

    for episode, latents in episode_latents.items():
        frame_indices = torch.stack(episode_frames[episode])
        if not torch.equal(frame_indices, torch.arange(len(frame_indices))):
            raise ValueError(f"Episode {episode} frames are not contiguous from 0")
        torch.save(
            {
                "latents": torch.stack(latents),
                "state": torch.stack(episode_states[episode]),
                "action": torch.stack(episode_actions[episode]),
            },
            output / f"episode_{episode:06d}.pt",
        )

    stats = {
        key: {stat: torch.as_tensor(dataset.meta.stats[key][stat]).tolist() for stat in ("mean", "std")}
        for key in ("observation.state", "action")
    }
    manifest = {
        "repo_id": repo_id,
        "camera_keys": sorted(camera_keys),
        "image_size": list(config.image_size),
        "latent_shape": list(next(iter(episode_latents.values()))[0].shape),
        "episodes": sorted(episode_latents),
        "frames": len(dataset),
        "fps": dataset.meta.fps,
        "stats": stats,
        "vae": "Wan-AI/Wan2.2-TI2V-5B-Diffusers/vae",
        "lerobot": "0.7.0",
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({key: value for key, value in manifest.items() if key != "stats"}, indent=2))


if __name__ == "__main__":
    arguments = json.loads(sys.argv[1])
    build_cache(**arguments)
