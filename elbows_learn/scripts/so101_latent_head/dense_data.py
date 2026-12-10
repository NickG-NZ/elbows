"""Cache one observed FLUX map per frame and construct overlapping causal examples within each episode."""

from pathlib import Path

import numpy as np
import torch
from adequacy import BASE_REVISION
from experiment import canvas
from lego_data import TEST, VALIDATION

ALL_EPISODES = tuple(range(102))
FULL_TRAIN = tuple(e for e in ALL_EPISODES if e not in (*VALIDATION, *TEST))
CACHE_NAME = "flux-side-62878e2-observed-v1"


@torch.inference_mode()
def encode(source: Path, cache: Path):
    from flux_action.models.video_vae import load_video_vae
    from huggingface_hub import hf_hub_download

    cache.mkdir(parents=True, exist_ok=True)
    missing = [e for e in ALL_EPISODES if not (cache / f"{e}.pt").exists()]
    if not missing:
        return
    path = hf_hub_download(
        "black-forest-labs/flux-3-action-base", "video_vae.safetensors", revision=BASE_REVISION, local_files_only=True
    )
    vae = load_video_vae(path, device="cuda")
    for n, episode in enumerate(missing, 1):
        with np.load(source / f"{episode}.npz") as data:
            frames = torch.from_numpy(data["rgb"])
            maps = []
            for batch in frames.split(8):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    maps.append(vae.encode_frame(canvas(batch))[:, :, 0, :, :8].contiguous().cpu())
            packed = {
                "maps": torch.cat(maps),
                "robot": torch.from_numpy(np.concatenate((data["state"], data["action"]), axis=1)),
            }
        assert packed["maps"].shape == (len(frames), 96, 8, 8) and packed["robot"].shape == (len(frames), 12)
        dest = cache / f"{episode}.pt"
        torch.save(packed, dest.with_suffix(".partial"))
        dest.with_suffix(".partial").replace(dest)
        if n == 1 or n % 10 == 0 or n == len(missing):
            print(f"Encoded {n}/{len(missing)} episodes of fresh-camera features", flush=True)


class Windows:
    def __init__(self, cache: Path, episodes, device="cuda"):
        maps, histories, offsets, starts, episode_ids = [], [], [], [], []
        frame_start = 0
        for episode in episodes:
            record = torch.load(cache / f"{episode}.pt", map_location="cpu", weights_only=True)
            robot = record["robot"]
            t = torch.arange(7, len(robot) - 8)
            histories.append(robot[t[:, None] + torch.arange(-7, 1)])
            offsets.append(robot[t[:, None] + torch.arange(1, 9), 6:] - robot[t, None, 6:])
            starts.append(t + frame_start)
            episode_ids.append(torch.full_like(t, episode))
            maps.append(record["maps"])
            frame_start += len(robot)
        self.maps, self.history, self.target, self.ticks, self.episodes = (
            torch.cat(parts).to(device) for parts in (maps, histories, offsets, starts, episode_ids)
        )

    def inputs(self, indices, history):
        t = self.ticks[indices]
        images = torch.stack((self.maps[t - 7], self.maps[t]), 1).float()
        robot = self.history[indices]
        if history == 2:
            robot = robot[:, ::7]
        return images, robot.flatten(1)


if __name__ == "__main__":
    import sys

    source = Path(sys.argv[1])
    encode(source, source / CACHE_NAME)
