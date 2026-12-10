"""Closed-loop LEGO pickups in MuJoCo driven by a FastWAM checkpoint trained on the side camera.

Run inside the Modal rollout image (see modal_app.py). Reuses the scene, starts and scoring of the latent
video-action rollout (`so101_latent_head/rollout.py`), whose simulated camera was fitted to the recording's side
view. Every `replan_ticks` the policy sees the newest rendered frame and measured joints and predicts a chunk of
absolute joint targets in the dataset's normalized units; the next `replan_ticks` targets are executed through the
same speed limit, joint bounds and tracking-error guard.
"""

import json
import sys
import time
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import torch
from policy import (
    Normalizer,
    build_policy,
    concatenated_frame,
    encode_first_frame_latents,
    load_trainable_state,
    sample_action_chunk,
)
from rollout import BRICKS, FPS, inside_basket, pickup_scene, reset_pickup

from elbows_sim import make_sim

RENDER_WIDTH, RENDER_HEIGHT = 400, 300  # The recording's 4:3 aspect, as in the latent-head rollout.
# Native start poses from the latent-head rollout (two held-out demonstration starts).
DEMO_STARTS = np.array([[-0.49, -98.13, 99.38, 46.33, 3.49, 1.43], [3.75, -98.30, 99.20, 71.82, 48.18, 1.17]])
# Whole-layout brick offsets in metres; the first is the latent-head rollout's nominal layout.
LAYOUT_OFFSETS = np.array([[0.0, 0.0], [0.008, 0.0], [0.0, 0.008], [-0.006, -0.006]])


class ChunkPolicy:
    def __init__(self, arguments: dict):
        camera_keys = arguments["camera_keys"]
        self.policy = build_policy(
            arguments["repo_id"], arguments["dataset_root"], arguments["policy_overrides"], camera_keys
        )
        load_trainable_state(self.policy, Path(arguments["checkpoint"]))
        self.policy.eval()
        self.core = self.policy.model
        cache_dir = Path(arguments["cache_dir"])
        manifest = json.loads((cache_dir / "manifest.json").read_text())
        if manifest["camera_keys"] != sorted(camera_keys):
            raise ValueError(f"Cache cameras {manifest['camera_keys']} differ from {camera_keys}")
        self.text = torch.load(cache_dir / "text.pt")
        self.state_normalizer = Normalizer(manifest["stats"], "observation.state", self.core.device)
        self.action_normalizer = Normalizer(manifest["stats"], "action", self.core.device)
        self.camera_key = camera_keys[0]
        self.image_size = tuple(self.policy.config.image_size)
        self.steps = self.policy.config.num_inference_steps
        self.generator = torch.Generator(device=self.core.device).manual_seed(0)

    def chunk(self, rgb: np.ndarray, native_state: np.ndarray) -> np.ndarray:
        """Absolute native targets [B, horizon, 6] from uint8 frames [B, H, W, 3] and native states [B, 6]."""
        frames = torch.as_tensor(rgb, device=self.core.device).permute(0, 3, 1, 2).float() / 255.0
        frames = concatenated_frame({self.camera_key: frames}, self.image_size)
        latents = encode_first_frame_latents(self.core, frames)
        state = self.state_normalizer.normalize(torch.as_tensor(native_state, device=self.core.device))
        horizon = self.policy.config.action_horizon
        noise = torch.randn(
            (len(rgb), horizon, self.policy.config.action_dim), generator=self.generator, device=self.core.device
        )
        normalized = sample_action_chunk(self.core, self.text, latents, state, noise, self.steps)
        return self.action_normalizer.unnormalize(normalized).cpu().numpy()


def run(work: Path, arguments: dict, settings: dict) -> dict:
    out = work / "out"
    out.mkdir(parents=True)
    policy = ChunkPolicy(arguments)
    replan = int(arguments["replan_ticks"])
    scale, offset = np.array(settings["scale"]), np.array(settings["offset"])
    lower, upper = np.array(settings["lower"]), np.array(settings["upper"])
    native_starts = np.clip((DEMO_STARTS - offset) / scale, lower, upper)
    names, starts, layout = [], [], []
    for pose_index, start in enumerate(native_starts):
        for layout_index, _ in enumerate(LAYOUT_OFFSETS):
            names.append(f"pose-{'ab'[pose_index]}-layout-{layout_index}")
            starts.append(start)
            layout.append(layout_index)
    names.append("hold-control")
    starts.append(native_starts[0])
    layout.append(0)
    count = len(names)
    hold = count - 1
    scene = pickup_scene(work, settings["joints"])
    sim = make_sim("mujoco", scene, num_envs=count)
    ids = torch.arange(count)
    reset_pickup(sim, starts, [], brick_jitter_xy=LAYOUT_OFFSETS[layout])

    def brick_positions():
        return np.stack([sim.frame_pos(b).numpy() for b in BRICKS], 1)

    initial = brick_positions()
    cmd = np.array(starts)
    queue = np.repeat(cmd[:, None], replan, axis=1)
    queue_position = replan
    faults = [None] * count
    tracking = np.zeros((count, 6), dtype=int)
    clipped = np.zeros(count, dtype=int)
    traces = [[] for _ in names]
    chunk_seconds = []
    speed = settings["speed"] / FPS
    writers = [imageio.get_writer(out / f"{n}.mp4", fps=FPS, codec="libx264", macro_block_size=1) for n in names]
    try:
        for tick in range(settings["seconds"] * FPS):
            q = sim.joint_pos().numpy().astype(float)
            rgb = sim.render("front", ids, width=RENDER_WIDTH, height=RENDER_HEIGHT).numpy()
            if queue_position == replan:
                started = time.perf_counter()
                native_chunk = policy.chunk(rgb, q * scale + offset)
                chunk_seconds.append(time.perf_counter() - started)
                queue = (native_chunk[:, :replan] - offset) / scale
                queue_position = 0
            raw = queue[:, queue_position]
            queue_position += 1
            requested = np.clip(raw, lower, upper)
            next_cmd = cmd + np.clip(requested - cmd, -speed, speed)
            next_cmd[hold] = starts[hold]
            for env in range(count):
                if faults[env] is not None:
                    next_cmd[env] = cmd[env]
                elif env != hold and np.any(np.abs(next_cmd[env] - raw[env]) > 1e-6):
                    clipped[env] += 1
            sim.set_action(sim.action_of(torch.tensor(next_cmd, dtype=torch.float32)))
            sim.step()
            measured = sim.joint_pos().numpy().copy()
            bricks = brick_positions()
            tracking = np.where(
                np.abs(measured - next_cmd) > np.deg2rad(settings["tracking_error_deg"]), tracking + 1, 0
            )
            for env in range(count):
                if faults[env] is None and np.any(tracking[env] >= np.ceil(FPS * settings["tracking_error_s"])):
                    joint = settings["joints"][int(tracking[env].argmax())]
                    faults[env] = {"tick": tick, "reason": "sustained joint tracking error", "joint": joint}
                    next_cmd[env] = np.clip(measured[env], lower, upper)
                traces[env].append(
                    {
                        "tick": tick,
                        "q": q[env].tolist(),
                        "raw": raw[env].tolist(),
                        "cmd": next_cmd[env].tolist(),
                        "q_after": measured[env].tolist(),
                        "bricks": bricks[env].tolist(),
                    }
                )
                writers[env].append_data(rgb[env])
            cmd = next_cmd
            if tick % 90 == 0:
                print(f"tick {tick}, faults={sum(f is not None for f in faults)}", flush=True)
    finally:
        for writer in writers:
            writer.close()
        sim.close()

    trials = {}
    for env, name in enumerate(names):
        positions = np.array([record["bricks"] for record in traces[env]])
        lift = positions[:, :, 2] - initial[env, :, 2]
        placed = inside_basket(positions)[-15:].all(0) & (lift.max(0) > 0.015)
        excursion = np.abs(np.array([record["q_after"] for record in traces[env]])[:, :5] - starts[env][:5]).max()
        trials[name] = {
            "fault": faults[env],
            "clipped_ticks": int(clipped[env]),
            "max_lift_mm": np.round(lift.max(0) * 1000, 1).tolist(),
            "placed": placed.tolist(),
            "max_brick_travel_mm": np.round(
                np.linalg.norm(positions - initial[env], axis=-1).max(0) * 1000, 1
            ).tolist(),
            "max_arm_excursion_deg": float(np.rad2deg(excursion)),
        }
        (out / f"{name}.jsonl").write_text("".join(json.dumps(record) + "\n" for record in traces[env]))
    policy_trials = [trial for name, trial in trials.items() if name != "hold-control"]
    report = {
        "checkpoint": arguments["checkpoint"],
        "replan_ticks": replan,
        "denoising_steps": policy.steps,
        "trials_with_a_placement": sum(any(trial["placed"]) for trial in policy_trials),
        "trials_with_a_lift_over_15mm": sum(max(trial["max_lift_mm"]) > 15 for trial in policy_trials),
        "policy_trials": len(policy_trials),
        "mean_chunk_seconds": float(np.mean(chunk_seconds)),
        "trials": trials,
        "settings": settings,
    }
    (out / "result.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    print(json.dumps({k: v for k, v in report.items() if k not in ("trials", "settings")}, indent=2), flush=True)
    return report


if __name__ == "__main__":
    work_dir = Path(sys.argv[1])
    run(work_dir, json.loads(sys.argv[2]), json.loads(sys.argv[3]))
