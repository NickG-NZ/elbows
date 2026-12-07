"""Run a chunk policy (G0.5, GR00T) on a simulated SO-101, the way its robotd node runs it in stop-start mode.

The robot node's pieces do the work: the rig's [policies.<name>] mapping, cameras and plan limits, the model's
request format and client, `constrain_actions` and plan interpolation. The sim replaces robotd and the cameras:
the arm holds while the server infers, plays each chunk's plan, settles, and is observed again. Inference
latency therefore doesn't move the arm here; the robot's timing checks are not exercised.

    doppler run -- uv run --extra g05 python -m elbows_learn.deploy.chunk_sim --policy groot \\
        --setup hardware/setups/so101 --server wss://YOUR_ENDPOINT.modal.run \\
        --task "Pick up the red cube and put it on the blue plate" --chunks 12 --out runs/groot_sim

The scene (elbows_sim ARM_TABLETOP_PICK) has a red cube, a blue plate, a `front` camera facing the arm and a
wrist camera. Writes video.mp4 (front | wrist, as the model saw them) and chunks.jsonl to --out.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from elbows_sim.core.spec import SceneSpec
from elbows_sim.evaluate import save_video
from elbows_sim.formats.urdf import urdf_joints
from elbows_sim.robots.so101.robot import so101_robot
from elbows_sim.scenes import ARM_TABLETOP_PICK

from elbows_sim import make_sim

from .chunk_node import ChunkPolicy, constrain_actions, load_setup, plan_position

# robotd camera devices in the rig setups, and the sim cameras standing in for them.
SIM_CAMERAS = {"scene_camera": "front", "wrist_camera": "wrist"}
# Folded near the rig's plan limits, like an arm at rest before a task (robot radians, URDF joint order).
REST_POSE = (0.0, -1.7, 1.5, 0.75, 0.0, 0.0)
IMAGE_SIZE = (640, 480)
VIDEO_FPS = 30


def policies() -> dict[str, ChunkPolicy]:
    from .g05.robotd import G05
    from .groot.robotd import GROOT

    return {policy.name: policy for policy in (G05, GROOT)}


def pick_scene() -> SceneSpec:
    robot = so101_robot(wrist_camera=True)
    return SceneSpec(
        name="so101_pick",
        assets={"mjcf": ARM_TABLETOP_PICK},
        actuated_joints=tuple(joint.name for joint in urdf_joints(robot.urdf)),
        cameras=("front", "wrist", "top"),
        frames=("cube", "plate"),
        physics_dt=0.005,
        decimation=2,  # 100 Hz control: plans are interpolated between their waypoints, as robotd does
        robot=robot,
    )


def joint_bounds(limits: dict, policy: ChunkPolicy, robot_joints: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Plan bounds from the setup (policy joint order) in the sim's joint order; other joints unbounded."""
    lower = dict(zip(policy.joints, np.asarray(limits["lower"], dtype=float)))
    upper = dict(zip(policy.joints, np.asarray(limits["upper"], dtype=float)))
    return (
        np.array([lower.get(name, -np.inf) for name in robot_joints]),
        np.array([upper.get(name, np.inf) for name in robot_joints]),
    )


class SimRig:
    """The sim in robotd's place: measured joints, camera frames and plan playback."""

    def __init__(self, start: np.ndarray) -> None:
        self.sim = make_sim("mujoco", pick_scene(), num_envs=1)
        self.joints = list(self.sim.scene.actuated_joints)
        self.env = torch.tensor([0])
        self.sim.reset(self.env)
        self.sim.set_joint_state(self.env, torch.tensor(start[None], dtype=torch.float32), torch.zeros(1, len(start)))
        self.commanded = start.astype(np.float64)
        self.time_s = 0.0
        self.video: list[torch.Tensor] = []
        self.next_video_s = 0.0

    def joint_positions(self) -> np.ndarray:
        return self.sim.joint_pos()[0].numpy().astype(np.float64)

    def frame(self, camera: str) -> np.ndarray:
        return self.sim.render(camera, self.env, width=IMAGE_SIZE[0], height=IMAGE_SIZE[1])[0].numpy()

    def object_position(self, name: str) -> list[float]:
        return self.sim.frame_pos(name)[0].numpy().round(4).tolist()

    def hold(self, seconds: float) -> None:
        self.play(np.asarray([self.commanded]), dt_s=seconds)

    def play(self, waypoints: np.ndarray, dt_s: float) -> None:
        """Track the plan from its start, interpolating between waypoints, then hold its last one."""
        dt_ns = round(dt_s * 1e9)
        duration_s = max(len(waypoints) - 1, 1) * dt_s
        control_dt = self.sim.scene.control_dt
        for step in range(round(duration_s / control_dt)):
            target = plan_position(0, dt_ns, waypoints, round((step + 1) * control_dt * 1e9))
            self.sim.set_action(self.sim.action_of(torch.as_tensor(target, dtype=torch.float32)[None]))
            self.sim.step()
            self.time_s += control_dt
            if self.time_s >= self.next_video_s:
                self.video.append(torch.as_tensor(np.concatenate([self.frame("front"), self.frame("wrist")], axis=1)))
                self.next_video_s += 1 / VIDEO_FPS
        self.commanded = waypoints[-1].astype(np.float64)


def run(arguments: argparse.Namespace) -> dict:
    policy = policies()[arguments.policy]
    config, limits = load_setup(arguments.setup, policy)
    frequency = float(config.get("frequency", policy.frequency))
    settle_s = float(config.get("settle_seconds", 0.5))
    actions_per_chunk = config.get("actions_per_chunk")
    camera_for_slot = {slot: SIM_CAMERAS.get(device, device) for slot, device in config["cameras"].items()}
    rig = SimRig(np.asarray(arguments.start, dtype=np.float64))
    mapping = policy.mapping(config["mapping"]["scale"], config["mapping"]["offset"], rig.joints)
    lower, upper = joint_bounds(limits, policy, rig.joints)
    max_step = float(limits["max_speed"]) / frequency
    out = Path(arguments.out)
    out.mkdir(parents=True, exist_ok=True)
    cube_start = rig.object_position("cube")
    client = policy.connect(arguments.server, arguments.server_timeout)
    records = []
    try:
        rig.hold(0.5)
        for chunk in range(arguments.chunks):
            measured = rig.joint_positions()
            state = SimpleNamespace(q_meas=measured, q_cmd=rig.commanded)
            frames = {slot: SimpleNamespace(rgb=rig.frame(camera)) for slot, camera in camera_for_slot.items()}
            model_state = mapping.to_model(measured)
            request = policy.request(state, frames, model_state, config, arguments.task, frequency)
            started = time.monotonic()
            raw_actions = client.infer(request)
            inference_s = time.monotonic() - started
            targets = mapping.to_robot(raw_actions, rig.commanded)
            played = targets[:actions_per_chunk] if actions_per_chunk else targets
            waypoints = constrain_actions(played, rig.commanded, lower, upper, max_step)
            clipped = np.abs(waypoints[1:] - played).max(axis=0)
            rig.play(waypoints, 1 / frequency)
            rig.hold(settle_s)
            record = {
                "chunk": chunk,
                "inference_s": round(inference_s, 3),
                "server_s": getattr(client, "server_seconds", None),
                "model_state": np.round(model_state, 2).tolist(),
                "model_actions_first": np.round(raw_actions[0], 2).tolist(),
                "model_actions_last": np.round(raw_actions[-1], 2).tolist(),
                "q_start": np.round(measured, 4).tolist(),
                "q_end": np.round(rig.joint_positions(), 4).tolist(),
                "limit_clipping_rad": np.round(clipped, 4).tolist(),
                "cube": rig.object_position("cube"),
            }
            records.append(record)
            print(json.dumps(record), flush=True)
    finally:
        client.close()
        save_video(rig.video, out / "video.mp4", fps=VIDEO_FPS)
        (out / "chunks.jsonl").write_text("".join(json.dumps(record) + "\n" for record in records))
    cube_end = rig.object_position("cube")
    plate = rig.object_position("plate")
    return {
        "policy": policy.name,
        "task": arguments.task,
        "chunks": len(records),
        "sim_seconds": round(rig.time_s, 2),
        "cube_moved_m": round(float(np.linalg.norm(np.subtract(cube_end, cube_start))), 4),
        "cube_to_plate_xy_m": round(float(np.linalg.norm(np.subtract(cube_end[:2], plate[:2]))), 4),
        "video": str(out / "video.mp4"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--policy", choices=sorted(policies()), required=True)
    parser.add_argument("--setup", type=Path, required=True, help="rig directory or setup.toml: mapping and limits")
    parser.add_argument("--server", required=True, help="the policy's ws:// or wss:// server URL")
    parser.add_argument("--server-timeout", type=float, default=600, help="seconds; allows a cold start")
    parser.add_argument("--task", default="Pick up the red cube and put it on the blue plate")
    parser.add_argument("--chunks", type=int, default=10)
    parser.add_argument("--start", type=float, nargs=6, default=REST_POSE, help="start pose, robot radians")
    parser.add_argument("--out", type=Path, default=Path("runs/chunk_sim"))
    print(json.dumps(run(parser.parse_args())))


if __name__ == "__main__":
    main()
