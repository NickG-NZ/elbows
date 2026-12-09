"""Prepare fixed episode splits from the original 30 Hz LeRobot recording."""

import json
import subprocess
from pathlib import Path

import numpy as np

DATASET = "sandhyavs/lego-pickup-clean-100"
REVISION = "064c9e2bcf9e5730aa919d724710a00cfd0e165d"
CAMERA = "observation.images.side"  # Higher-angle external view of the two fixed cameras.
JOINTS = ["shoulder_pan.pos", "shoulder_lift.pos", "elbow_flex.pos", "wrist_flex.pos", "wrist_roll.pos", "gripper.pos"]
GOAL = "Place the lego blocks in the tray"
# Interleave the split across collection order. Select it before inspecting any futures.
TRAIN = tuple(range(0, 96, 8))
TEST = (3, 27, 59, 91)
# Eight additional episodes spread across acquisition order for the duration study.
VALIDATION = (4, 18, 29, 42, 54, 67, 81, 96)


def prepare_episode(root: Path, episode: int, output: Path) -> None:
    import pyarrow.parquet as pq

    name = f"episode_{episode:06d}"
    info = json.loads((root / "meta/info.json").read_text())
    features = info["features"]
    if info["fps"] != 30 or any(features[key]["names"] != JOINTS for key in ("action", "observation.state")):
        raise ValueError("unexpected rate or joint order")
    table = pq.read_table(root / f"data/chunk-000/{name}.parquet")
    frames = np.arange(len(table))
    if not (
        np.array_equal(np.asarray(table["frame_index"]), frames)
        and np.all(np.asarray(table["episode_index"]) == episode)
        and np.all(np.asarray(table["task_index"]) == 0)
        and np.allclose(table["timestamp"].to_numpy(), frames / 30, atol=1e-4)
    ):
        raise ValueError(f"invalid timeline in {name}")
    state, action = (np.asarray(table[key].to_pylist(), dtype=np.float32) for key in ("observation.state", "action"))
    if not (np.isfinite(state).all() and np.isfinite(action).all() and state.shape == action.shape == (len(table), 6)):
        raise ValueError(f"invalid states or commands in {name}")
    video = root / f"videos/chunk-000/{CAMERA}/{name}.mp4"
    raw = subprocess.check_output(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(video),
            "-vf",
            "scale=256:256:flags=area",
            "-fps_mode",
            "passthrough",
            "-pix_fmt",
            "rgb24",
            "-f",
            "rawvideo",
            "-",
        ]
    )
    rgb = np.frombuffer(raw, np.uint8).reshape(-1, 256, 256, 3)
    if len(rgb) != len(table):
        raise ValueError(f"{name} has {len(rgb)} video frames and {len(table)} command rows")
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_suffix(".partial.npz")
    np.savez(tmp, rgb=rgb, state=state, action=action)
    tmp.replace(output)


def fetch_and_prepare(output: Path, episodes: tuple[int, ...] = (*TRAIN, *TEST)) -> None:
    from huggingface_hub import snapshot_download

    episodes = tuple(ep for ep in episodes if not (output / f"{ep}.npz").exists())
    if not episodes:
        return
    patterns = ["meta/info.json", "meta/tasks.jsonl"]
    for ep in episodes:
        name = f"episode_{ep:06d}"
        patterns.extend([f"data/chunk-000/{name}.parquet", f"videos/chunk-000/{CAMERA}/{name}.mp4"])
    root = Path(snapshot_download(DATASET, repo_type="dataset", revision=REVISION, allow_patterns=patterns))
    task = json.loads((root / "meta/tasks.jsonl").read_text())
    if task != {"task_index": 0, "task": GOAL}:
        raise ValueError("task caption changed")
    for ep in episodes:
        dest = output / f"{ep}.npz"
        if not dest.exists():
            prepare_episode(root, ep, dest)
