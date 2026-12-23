"""Render labeled multi-shape showcase videos from a trained `catch_righting` policy + `examples.json` on CPU MuJoCo.

Produces:
  - `catch_righting_grid.mp4` + `catch_righting_final.png`: 3x5 grid (row 1: mid-air catches, row 2: floor recoveries,
    row 3: untouched wobbles — one column per shape: cylinder, box, cup, mug, bottle)
  - Individual labeled MP4 clips for every episode in the grid.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import torch
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import task as cr_task
from train import load_policy


def _label_for(cfg: dict) -> str:
    bucket = cfg.get("outcome", {}).get("bucket", cfg["scenario_name"])
    tag = {"tip_caught": "CATCH", "tip_recovered": "RECOVER", "wobble": "WOBBLE", "still": "STILL"}.get(bucket, bucket)
    name = cfg["shape_name"]
    hx, hy, hz = cfg["half_extents"]
    if name == "cylinder":
        dims = f" {200 * hz:.0f}x{200 * hx:.1f}cm"
    elif name == "box":
        dims = f" {200 * hz:.0f}x{200 * max(hx, hy):.1f}cm"
    else:
        dims = ""
    return f"{tag}: {name}{dims}"


def _annotate(frame: np.ndarray, title: str, subtitle: str, ok: bool) -> np.ndarray:
    img = Image.fromarray(frame)
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, 0, img.width, 34], fill=(12, 14, 18))
    draw.text((8, 4), title, fill=(242, 245, 250))
    draw.text((8, 18), subtitle, fill=(165, 232, 185) if ok else (215, 218, 224))
    return np.asarray(img)


def _compose_grid(tiles: list[np.ndarray | None], cols: int) -> np.ndarray:
    sample = next(t for t in tiles if t is not None)
    h, w, c = sample.shape
    rows = (len(tiles) + cols - 1) // cols
    canvas = np.zeros((rows * h, cols * w, c), dtype=np.uint8)
    for idx, tile in enumerate(tiles):
        if tile is None:
            continue
        r, col = divmod(idx, cols)
        canvas[r * h : (r + 1) * h, col * w : (col + 1) * w] = tile
    return canvas


def _pick_showcase(episodes: list[dict], buckets: tuple[str, ...]) -> tuple[list[dict], list[int]]:
    """One episode per (bucket, shape), keeping each bucket on its own 5-column shape-aligned row."""
    chosen: list[dict] = []
    grid_slots: list[int] = []
    ncols = len(cr_task.RIGHT_SHAPES)
    row_idx = 0
    for bucket in buckets:
        row_found = False
        for col_idx, shape_name in enumerate(cr_task.RIGHT_SHAPES):
            cands = [
                ep
                for ep in episodes
                if ep.get("shape_name") == shape_name and ep.get("outcome", {}).get("bucket") == bucket
            ]
            if cands:
                chosen.append(cands[len(cands) // 2])
                grid_slots.append(row_idx * ncols + col_idx)
                row_found = True
        if row_found:
            row_idx += 1
    return chosen, grid_slots


@torch.no_grad()
def render_run(
    run_dir: Path,
    *,
    out_dir: Path | None = None,
    buckets: tuple[str, ...] = ("tip_caught", "tip_recovered", "wobble"),
    camera: str = "front",
    size: int = 320,
    fps: int = 25,
) -> dict:
    policy_path = run_dir / "policy.pt"
    examples_path = run_dir / "examples.json"
    out_dir = out_dir or (run_dir / "videos")
    payload = json.loads(examples_path.read_text())
    episodes, grid_slots = _pick_showcase(payload["episodes"], buckets)
    if not episodes:
        raise ValueError(f"no episodes matched buckets {buckets} in {examples_path}")
    ncols = len(cr_task.RIGHT_SHAPES)
    n_slots = ((max(grid_slots) // ncols) + 1) * ncols

    n = len(episodes)
    dev = torch.device("cpu")
    policy = load_policy(str(policy_path), dev)
    env = cr_task.make_env(n, seed=0, task_kwargs=cr_task.eval_task_kwargs(), backend="mujoco")
    try:
        obs = cr_task.apply_episode_configs(env, episodes)
        policy.reset(torch.arange(n, device=dev))
        titles = [_label_for(ep) for ep in episodes]
        stride = max(1, round(cr_task.CONTROL_HZ / fps))
        actual_fps = cr_task.CONTROL_HZ / stride
        max_steps = env.task.max_episode_steps

        done = [False] * n
        last_tiles: list[np.ndarray | None] = [None] * n
        frozen_frames: list[np.ndarray | None] = [None] * n
        final_metrics: list[dict[str, float]] = [{} for _ in range(n)]
        per_ep_frames: list[list[np.ndarray]] = [[] for _ in range(n)]
        grid_frames: list[np.ndarray] = []

        def capture(step_idx: int) -> None:
            raw = env.render(camera=camera, width=size, height=size).cpu().numpy()
            metrics = env.task.metrics(env.sim)
            t_s = step_idx / cr_task.CONTROL_HZ
            grid_tiles: list[np.ndarray | None] = [None] * n_slots
            for i in range(n):
                if done[i] and frozen_frames[i] is not None:
                    tile = frozen_frames[i]
                else:
                    tilt = float(metrics["final_tilt_deg"][i].item())
                    ok = bool(metrics["success"][i].item() > 0.5)
                    mid = bool(metrics["caught_midair"][i].item() > 0.5)
                    rec = bool(metrics["recovered_floor"][i].item() > 0.5)
                    touched = bool(metrics["touched"][i].item() > 0.5)
                    sc = int(episodes[i]["scenario"])
                    if sc in (cr_task.WOBBLE, cr_task.STILL):
                        tag = "UNTOUCHED" if (ok and not touched) else ("TOUCHED" if touched else "")
                    else:
                        tag = "CAUGHT" if mid else ("RECOVERED" if rec else ("OK" if ok else ""))
                    sub = f"t={t_s:.2f}s  tilt={tilt:.1f}deg" + (f"  [{tag}]" if tag else "")
                    tile = _annotate(raw[i], titles[i], sub, ok=ok)
                    last_tiles[i] = tile
                grid_tiles[grid_slots[i]] = tile
                per_ep_frames[i].append(tile)
            grid_frames.append(_compose_grid(grid_tiles, cols=ncols))

        capture(0)
        for step in range(1, max_steps + 1):
            action = policy.act(obs["policy"]).clamp(-1, 1)
            res = env.step(action)
            ended = (res.terminated | res.truncated).nonzero().squeeze(-1).tolist()
            if ended and "episode" in res.info:
                ep_info = res.info["episode"]
                for k, idx in enumerate(ended):
                    if not done[idx]:
                        done[idx] = True
                        final_metrics[idx] = {
                            "success": float(ep_info["success"][k].item()),
                            "caught_midair": float(ep_info["caught_midair"][k].item()),
                            "recovered_floor": float(ep_info["recovered_floor"][k].item()),
                            "touched": float(ep_info["touched"][k].item()),
                            "final_tilt_deg": float(ep_info["final_tilt_deg"][k].item()),
                            "max_tilt_deg": float(ep_info["max_tilt_deg"][k].item()),
                        }
                        if last_tiles[idx] is not None:
                            frozen_frames[idx] = last_tiles[idx]
            obs = res.obs
            if step % stride == 0 or step == max_steps:
                capture(step)
            if all(done):
                break
    finally:
        env.close()

    out_dir.mkdir(parents=True, exist_ok=True)
    grid_path = out_dir / "catch_righting_grid.mp4"
    imageio.mimsave(grid_path, grid_frames, fps=actual_fps, macro_block_size=1)
    snap_path = out_dir / "catch_righting_final.png"
    Image.fromarray(grid_frames[-1]).save(snap_path)

    clips: list[str] = []
    for i, ep in enumerate(episodes):
        b = ep.get("outcome", {}).get("bucket", ep["scenario_name"])
        clip = out_dir / f"{b}_{ep['shape_name']}_env{ep['env_id']}.mp4"
        imageio.mimsave(clip, per_ep_frames[i], fps=actual_fps, macro_block_size=1)
        clips.append(str(clip))

    summary = {
        "grid_video": str(grid_path),
        "final_snapshot": str(snap_path),
        "clips": clips,
        "episodes": [
            {
                "bucket": ep.get("outcome", {}).get("bucket"),
                "shape": ep["shape_name"],
                "env_id": ep["env_id"],
                "cpu": final_metrics[i],
            }
            for i, ep in enumerate(episodes)
        ],
    }
    (out_dir / "render_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--camera", default="front")
    parser.add_argument("--size", type=int, default=320)
    parser.add_argument("--fps", type=int, default=25)
    args = parser.parse_args()

    summary = render_run(args.run_dir, out_dir=args.out, camera=args.camera, size=args.size, fps=args.fps)
    print(f"wrote grid: {summary['grid_video']}")
    for ep in summary["episodes"]:
        c = ep["cpu"]
        print(
            f"  {ep['bucket']:13s} {ep['shape']:8s} env={ep['env_id']:4d}  "
            f"succ={int(c.get('success', 0))} mid={int(c.get('caught_midair', 0))} rec={int(c.get('recovered_floor', 0))} "
            f"max_tilt={c.get('max_tilt_deg', 0):.1f}deg final={c.get('final_tilt_deg', 0):.1f}deg"
        )


if __name__ == "__main__":
    main()
