"""Render local CPU MuJoCo rollout videos from a saved so101-righting policy and its eval `examples.json`.

    uv run python autoresearch/scripts/render_righting.py autoresearch/.artifacts/so101-righting/<run_id>
    uv run python autoresearch/scripts/render_righting.py runs/righting/afcae951 --commit afcae951 --per-shape 2

Loads `policy.pt` using the commit's `train.py` (inferred from `meta.json` when present, or `--commit`/`--train-py`),
replays the saved visible-eval episode configs in a small CPU MuJoCo batch, and writes a labeled multi-object grid MP4
(plus individual clips and a final-frame contact sheet).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import torch
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parents[2]
TASK_DIR = REPO_ROOT / "autoresearch" / "tasks" / "so101-righting"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {name} from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _load_task_modules(commit: str | None, train_py: Path | None):
    """Load current `env.py` (with `apply_episode_configs`) and the matching `train.py` (`load_policy`)."""
    sys.path.insert(0, str(TASK_DIR))
    task_env = _load_module("env", TASK_DIR / "env.py")
    if train_py is not None:
        train_mod = _load_module("righting_train", train_py)
        return task_env, train_mod
    if commit is None:
        train_mod = _load_module("righting_train", TASK_DIR / "train.py")
        return task_env, train_mod
    src = subprocess.run(
        ["git", "show", f"{commit}:autoresearch/tasks/so101-righting/train.py"],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    with tempfile.NamedTemporaryFile("w", suffix="_train.py", delete=False) as tf:
        tf.write(src)
        tmp_path = Path(tf.name)
    try:
        train_mod = _load_module("righting_train", tmp_path)
    finally:
        tmp_path.unlink(missing_ok=True)
    return task_env, train_mod


def _resolve_inputs(
    source: Path | None,
    seed: int,
    policy_arg: Path | None,
    examples_arg: Path | None,
    commit_arg: str | None,
) -> tuple[Path, Path, str | None, Path]:
    base_dir = source
    commit = commit_arg
    if base_dir is not None:
        meta_path = base_dir / "meta.json"
        if not meta_path.is_file() and (base_dir.parent / "meta.json").is_file():
            meta_path = base_dir.parent / "meta.json"
        if commit is None and meta_path.is_file():
            commit = json.loads(meta_path.read_text()).get("commit")
        if (base_dir / f"seed_{seed}" / "policy.pt").is_file():
            base_dir = base_dir / f"seed_{seed}"
    policy_path = policy_arg or (base_dir / "policy.pt" if base_dir is not None else None)
    examples_path = examples_arg or (base_dir / "examples.json" if base_dir is not None else None)
    if policy_path is None or not policy_path.is_file():
        raise FileNotFoundError(f"policy.pt not found (checked {policy_path})")
    if examples_path is None or not examples_path.is_file():
        raise FileNotFoundError(f"examples.json not found (checked {examples_path})")
    default_out = (base_dir if base_dir is not None else policy_path.parent) / "videos"
    return policy_path, examples_path, commit, default_out


def _select_episodes(episodes: list[dict], shapes: tuple[str, ...], per_shape: int) -> list[dict]:
    """Pick up to `per_shape` diverse episodes per shape, interleaved row-major so each grid column is one shape."""
    by_shape: list[list[dict]] = []
    for name in shapes:
        group = [ep for ep in episodes if ep.get("shape_name") == name]
        if len(group) <= per_shape:
            chosen = group
        elif per_shape == 1:
            chosen = [group[len(group) // 2]]
        else:
            step = (len(group) - 1) / (per_shape - 1)
            chosen = [group[round(k * step)] for k in range(per_shape)]
        by_shape.append(chosen)
    selected: list[dict] = []
    max_rows = max((len(g) for g in by_shape), default=0)
    for row in range(max_rows):
        for group in by_shape:
            if row < len(group):
                selected.append(group[row])
    return selected


def _label_for(cfg: dict) -> str:
    name = cfg["shape_name"]
    hx, hy, hz = cfg["half_extents"]
    if name == "cylinder":
        return f"cylinder {200 * hz:.0f}x{200 * hx:.1f} cm"
    if name == "box":
        return f"box {200 * hz:.0f}x{200 * max(hx, hy):.1f} cm"
    return f"{name} (env {cfg['env_id']})"


def _annotate(frame: np.ndarray, title: str, subtitle: str) -> np.ndarray:
    img = Image.fromarray(frame)
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, 0, img.width, 34], fill=(12, 14, 18))
    draw.text((8, 4), title, fill=(240, 244, 248))
    draw.text((8, 18), subtitle, fill=(175, 225, 190) if "OK" in subtitle else (210, 215, 222))
    return np.asarray(img)


def _compose_grid(tiles: list[np.ndarray], cols: int) -> np.ndarray:
    h, w, c = tiles[0].shape
    rows = (len(tiles) + cols - 1) // cols
    canvas = np.zeros((rows * h, cols * w, c), dtype=np.uint8)
    for idx, tile in enumerate(tiles):
        r, col = divmod(idx, cols)
        canvas[r * h : (r + 1) * h, col * w : (col + 1) * w] = tile
    return canvas


@torch.no_grad()
def render_examples(
    policy_path: Path,
    examples_path: Path,
    out_dir: Path,
    *,
    commit: str | None = None,
    train_py: Path | None = None,
    per_shape: int = 2,
    camera: str = "front",
    size: int = 320,
    fps: int = 25,
    write_individual: bool = True,
) -> dict:
    task_env, train_mod = _load_task_modules(commit, train_py)
    payload = json.loads(examples_path.read_text())
    episodes = _select_episodes(payload["episodes"], task_env.RIGHT_SHAPES, per_shape)
    if not episodes:
        raise ValueError(f"no episodes found in {examples_path}")

    n = len(episodes)
    dev = torch.device("cpu")
    policy = train_mod.load_policy(str(policy_path), dev)
    env = task_env.make_env(n, seed=0, task_kwargs=task_env.eval_task_kwargs(), backend="mujoco")
    try:
        obs = task_env.apply_episode_configs(env, episodes)
        policy.reset(torch.arange(n, device=dev))
        titles = [_label_for(ep) for ep in episodes]
        stride = max(1, round(task_env.CONTROL_HZ / fps))
        actual_fps = task_env.CONTROL_HZ / stride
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
            t_s = step_idx / task_env.CONTROL_HZ
            tiles: list[np.ndarray] = []
            for i in range(n):
                if done[i] and frozen_frames[i] is not None:
                    tile = frozen_frames[i]
                else:
                    tilt = float(metrics["final_tilt_deg"][i].item())
                    ok = bool(metrics["success"][i].item() > 0.5)
                    free = bool(metrics["standing_free"][i].item() > 0.5)
                    tag = "OK" if ok else ("FREE" if free else "")
                    sub = f"t={t_s:.2f}s  tilt={tilt:.1f}deg" + (f"  [{tag}]" if tag else "")
                    tile = _annotate(raw[i], titles[i], sub)
                    last_tiles[i] = tile
                tiles.append(tile)
                if write_individual:
                    per_ep_frames[i].append(tile)
            cols = min(len(task_env.RIGHT_SHAPES), n)
            grid_frames.append(_compose_grid(tiles, cols=cols))

        capture(0)
        for step in range(1, max_steps + 1):
            action = policy.act(obs["policy"]).clamp(-1, 1)
            result = env.step(action)
            ended = (result.terminated | result.truncated).nonzero().squeeze(-1).tolist()
            if ended and "episode" in result.info:
                ep_info = result.info["episode"]
                for k, idx in enumerate(ended):
                    if not done[idx]:
                        done[idx] = True
                        final_metrics[idx] = {
                            "success": float(ep_info["success"][k].item()),
                            "standing_free": float(ep_info["standing_free"][k].item()),
                            "final_tilt_deg": float(ep_info["final_tilt_deg"][k].item()),
                            "length": int(ep_info["length"][k].item()),
                        }
                        if last_tiles[idx] is not None:
                            frozen_frames[idx] = last_tiles[idx]
            obs = result.obs
            if step % stride == 0 or step == max_steps:
                capture(step)
            if all(done):
                break
    finally:
        env.close()

    out_dir.mkdir(parents=True, exist_ok=True)
    grid_path = out_dir / "righting_successes_grid.mp4"
    imageio.mimsave(grid_path, grid_frames, fps=actual_fps, macro_block_size=1)
    snap_path = out_dir / "righting_grid_final.png"
    Image.fromarray(grid_frames[-1]).save(snap_path)

    clip_paths: list[str] = []
    if write_individual:
        shape_seen: dict[str, int] = {}
        for i, ep in enumerate(episodes):
            s = ep["shape_name"]
            shape_seen[s] = shape_seen.get(s, 0) + 1
            clip_path = out_dir / f"{s}_{shape_seen[s]}_env{ep['env_id']}.mp4"
            imageio.mimsave(clip_path, per_ep_frames[i], fps=actual_fps, macro_block_size=1)
            clip_paths.append(str(clip_path))

    summary = {
        "grid_video": str(grid_path),
        "final_snapshot": str(snap_path),
        "clips": clip_paths,
        "episodes": [
            {
                "shape_name": ep["shape_name"],
                "env_id": ep["env_id"],
                "cpu_outcome": final_metrics[i],
                "eval_outcome": ep.get("outcome"),
            }
            for i, ep in enumerate(episodes)
        ],
    }
    (out_dir / "render_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("source", nargs="?", type=Path, help="saved run dir or seed dir containing policy.pt")
    parser.add_argument("--seed", type=int, default=0, help="seed subdir when source is a run dir (default: 0)")
    parser.add_argument("--policy", type=Path, help="explicit path to policy.pt")
    parser.add_argument("--examples", type=Path, help="explicit path to examples.json")
    parser.add_argument("--commit", help="git commit whose train.py defines load_policy (auto-detected from meta.json)")
    parser.add_argument("--train-py", type=Path, help="explicit path to train.py defining load_policy")
    parser.add_argument("--out", type=Path, help="output directory for rendered MP4s")
    parser.add_argument("--per-shape", type=int, default=2, help="examples per shape to render (default: 2)")
    parser.add_argument("--camera", default="front", help="MuJoCo camera name (default: front)")
    parser.add_argument("--size", type=int, default=320, help="tile width/height in pixels (default: 320)")
    parser.add_argument("--fps", type=int, default=25, help="video framerate (default: 25)")
    parser.add_argument("--no-individual", action="store_true", help="only write the combined grid video")
    args = parser.parse_args()

    policy_path, examples_path, commit, default_out = _resolve_inputs(
        args.source, args.seed, args.policy, args.examples, args.commit
    )
    summary = render_examples(
        policy_path,
        examples_path,
        args.out or default_out,
        commit=commit,
        train_py=args.train_py,
        per_shape=args.per_shape,
        camera=args.camera,
        size=args.size,
        fps=args.fps,
        write_individual=not args.no_individual,
    )
    print(f"wrote grid video: {summary['grid_video']}")
    print(f"wrote snapshot:   {summary['final_snapshot']}")
    for ep in summary["episodes"]:
        o = ep["cpu_outcome"]
        print(
            f"  {ep['shape_name']:8s} env={ep['env_id']:4d}  "
            f"success={int(o.get('success', 0))} standing_free={int(o.get('standing_free', 0))} "
            f"tilt={o.get('final_tilt_deg', 0.0):.2f}deg"
        )


if __name__ == "__main__":
    main()
