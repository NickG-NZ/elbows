"""Backend-agnostic policy evaluation and video capture."""

from __future__ import annotations

from pathlib import Path

import torch
from jaxtyping import UInt8
from torch import Tensor

from .core.env import VecEnv
from .policies import Policy


@torch.no_grad()
def evaluate(
    env: VecEnv,
    policy: Policy,
    episodes: int,
    seed: int = 1234,
    video_env: int | None = None,
    camera: str | None = None,
    size: int = 320,
) -> tuple[dict[str, float], list[UInt8[Tensor, "height width 3"]]]:
    """Run `episodes` episodes. Returns mean episode stats and (optional) frames of one env.

    Each env contributes its first, second, ... episodes in order, and only rounds that every env completes count
    (`episodes` rounded up to a multiple of the env count). Taking whichever episodes finish first would favour short
    ones, such as early failures."""
    obs = env.reset(seed=seed)
    policy.reset()
    rounds = -(-episodes // env.num_envs)
    counted = torch.zeros(env.num_envs, dtype=torch.long)  # episodes each env has finished
    stats: dict[str, list[torch.Tensor]] = {}
    frames: list[UInt8[Tensor, "height width 3"]] = []
    vid_ids = None if video_env is None else torch.tensor([video_env], device=env.device)
    while bool((counted < rounds).any()):
        if vid_ids is not None:
            frames.append(env.render(camera, vid_ids, width=size, height=size)[0].cpu())
        res = env.step(policy.act(obs))
        obs = res.obs
        ep = res.info.get("episode")
        if ep:
            done_ids = (res.terminated | res.truncated).nonzero().squeeze(-1)
            keep = counted[done_ids.cpu()] < rounds
            counted[done_ids.cpu()] += 1
            for k, v in ep.items():
                stats.setdefault(k, []).append(v.float().cpu()[keep])
            policy.reset(done_ids)
            if vid_ids is not None and bool((done_ids == video_env).any()):
                vid_ids = None  # one full episode is enough
    return {k: torch.cat(v).mean().item() for k, v in stats.items()}, frames


def save_video(frames: list[UInt8[Tensor, "height width 3"]], path: str | Path, fps: float) -> None:
    import imageio.v2 as imageio

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(path, [f.numpy() for f in frames], fps=fps)
