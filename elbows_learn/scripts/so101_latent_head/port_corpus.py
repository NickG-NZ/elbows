"""Convert first-grasp segments of the real LEGO corpus into physics-verified sim examples."""

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
from lego_data import REVISION, TEST, VALIDATION
from port_grasp import infer_grasp, raised_work_surface, replay, tool_offset
from rollout import BRICK_HALF_HEIGHT_M, FPS, JAW_BRICK_SLIDING_FRICTION, pickup_scene

from elbows_sim import make_sim


def source_episodes(source):
    """Use the standard per-episode cache or its compact joint-only export."""
    if source.is_dir():
        for ep in range(102):
            with np.load(source / f"{ep}.npz") as record:
                yield ep, record["state"], record["action"]
    else:
        with np.load(source) as archive:
            for ep in range(102):
                yield ep, archive[f"{ep}_state"], archive[f"{ep}_action"]


def convert(source, rollout, output, export, surface_height_m=None, *, brief_lift=False):
    output.mkdir(parents=True, exist_ok=False)
    settings = json.loads((rollout / "base-35mm-inference/result.json").read_text())["settings"]
    scale, offset = np.array(settings["scale"]), np.array(settings["offset"])
    episodes, trajectories = {}, {}
    with tempfile.TemporaryDirectory() as tmp:
        scene = pickup_scene(Path(tmp), settings["joints"])
        kinematics = make_sim("mujoco", scene, num_envs=1)
        try:
            pinch = tool_offset(kinematics, rollout / "scripted-expert-35mm")
            for ep, state, action in source_episodes(source):
                if (
                    state.shape != action.shape
                    or state.ndim != 2
                    or state.shape[1] != 6
                    or not (np.isfinite(state).all() and np.isfinite(action).all())
                ):
                    raise ValueError(f"Invalid joint timeline in episode {ep}")
                split = "test" if ep in TEST else "validation" if ep in VALIDATION else "train"
                info = {"split": split, "source_ticks": len(state)}
                episodes[ep] = info
                q = (state - offset) / scale
                grasp = infer_grasp(kinematics, q, state[:, 5], pinch)
                if grasp is None:
                    info["reason"] = "No first closure through threshold"
                    continue
                info["grasp"] = grasp
                closed = grasp["closed"]
                reopen = np.flatnonzero(state[closed:, 5] >= 20)
                end = closed + int(reopen[0]) if len(reopen) else len(state) - 1
                opening = np.flatnonzero((action[closed:end, 5] <= 12) & (action[closed + 1 : end + 1, 5] > 12))
                release_tick = closed + 1 + int(opening[-1]) if len(reopen) and len(opening) else None
                info["source_release_tick"] = release_tick
                if not brief_lift:
                    end = min(len(state) - 1, end + FPS * 3 // 2)
                trajectories[ep] = (q, (action - offset) / scale, end)
        finally:
            kinematics.close()
        surface = surface_height_m
        if surface is None:
            surface = float(
                np.median(
                    [
                        info["grasp"]["pinch_xyz_m"][2]
                        for info in episodes.values()
                        if info["split"] == "train" and "grasp" in info
                    ]
                )
                - BRICK_HALF_HEIGHT_M
            )
        raised = raised_work_surface(scene, surface, Path(tmp) / "raised.xml")
        sim = make_sim("mujoco", raised, num_envs=1)
        try:
            for ep, (q, command, end) in trajectories.items():
                info = episodes[ep]
                grasp = info["grasp"]
                start = max(0, grasp["last_open"] - 12)
                release = info["source_release_tick"]
                info["recorded_commands"] = replay(
                    sim, settings, q, command, grasp, 0, end, surface, release_tick=release
                )
                chosen = None
                for name, begin in (("from_start", 0), ("near_close", start)):
                    score = replay(
                        sim, settings, q, command, grasp, begin, end, surface, retarget=True, release_tick=release
                    )
                    info[name] = score
                    success = (
                        score["lifted"] and score["longest_airborne_two_jaw_ticks"] >= 3
                        if brief_lift
                        else score["placed"]
                    )
                    if chosen is None and success and score["tracking_stop"] is None:
                        chosen = (name, begin)
                if chosen is not None:
                    name, begin = chosen
                    info["accepted"] = name
                    if export:
                        dest = output / info["split"] / f"episode-{ep:03d}"
                        dest.parent.mkdir(exist_ok=True)
                        reproduced = replay(
                            sim,
                            settings,
                            q,
                            command,
                            grasp,
                            begin,
                            end,
                            surface,
                            retarget=True,
                            example=dest,
                            release_tick=release,
                        )
                        if reproduced != info[name]:
                            raise ValueError(f"Camera replay differs from physics verification in {ep}")
                        info["file"] = str(dest.relative_to(output).with_suffix(".npz"))
                if ep % 10 == 0:
                    print(f"Scored episode {ep}", flush=True)
        finally:
            sim.close()
    (output / "manifest.json").write_text(
        json.dumps(
            {
                "source_revision": REVISION,
                "acceptance": "brief_lift" if brief_lift else "placed",
                "surface_height_m": surface,
                "brick_height_m": 2 * BRICK_HALF_HEIGHT_M,
                "jaw_brick_sliding_friction": JAW_BRICK_SLIDING_FRICTION,
                "tool_offset_m": pinch.tolist(),
                "episodes": episodes,
            },
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "source", type=Path, help="Original per-episode cache directory, or joint-only NPZ with ID_state and ID_action"
    )
    parser.add_argument("output", type=Path)
    parser.add_argument("--rollout", type=Path, default=Path("runs/so101-lego-rollout"))
    parser.add_argument("--export-clips", action="store_true")
    parser.add_argument("--brief-lift", action="store_true", help="Reproduce the original short pickup diagnostic")
    parser.add_argument(
        "--surface-height-m", type=float, help="Reuse a previous table fit for a matched physics comparison"
    )
    args = parser.parse_args()
    convert(
        args.source, args.rollout, args.output, args.export_clips, args.surface_height_m, brief_lift=args.brief_lift
    )
