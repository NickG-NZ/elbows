"""Closed-loop LEGO pickup evaluation using camera observations and the policy's own issued commands."""

import json
import sys
import time
import xml.etree.ElementTree as ET
from collections import deque
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import torch
from elbows_learn.reactive.latent_head import LatentActionHead
from elbows_sim.core.spec import SceneSpec
from elbows_sim.robots.so101.robot import STOCK_URDF, so101_robot
from elbows_sim.scenes import ARM_TABLETOP_PICK

from elbows_sim import make_sim

FPS = 30
BRICKS = ("blue", "pink", "green")
BRICK_HALF_HEIGHT_M = 0.006
JAW_BRICK_SLIDING_FRICTION = 1.15
# The fixed jaw is part of the wrist-roll follower. Exclude the servo housing on the same link.
JAW_MESHES = {"fixed_jaw": "wrist_roll_follower_so101_v1.stl", "moving_jaw": "moving_jaw_so101_v1.stl"}
BASKET = np.array([0.245, 0.115])
RADIUS = 0.062
REVISION = "62878e2925e59b7a89ec14463ce89932624c490d"


def inside_basket(positions):
    """Score brick centers in metres, with clearance for the brick and rim."""
    return (
        (np.linalg.norm(positions[..., :2] - BASKET, axis=-1) < RADIUS - 0.017)
        & (positions[..., 2] > 0.004)
        & (positions[..., 2] < 0.03)
    )


def scene_file(path, brick_names=BRICKS):
    tree = ET.parse(ARM_TABLETOP_PICK)
    world = tree.find("worldbody")
    world.find("site[@name='robot_mount']").set("pos", "-0.035 0 0")
    world.remove(world.find("body[@name='cube']"))
    world.remove(world.find("body[@name='plate']"))
    tree.find(".//texture[@name='wood']").set("rgb1", "0.055 0.055 0.055")
    tree.find(".//material[@name='table']").attrib.update(reflectance="0", specular="0")
    camera = world.find("camera[@name='front']")
    # Fit the back and right table edges with a 5° rightward bearing and a 25° tilt from vertical.
    camera.attrib.update(
        pos="0.42954 -0.00174 0.48", xyaxes="-0.00332 0.99908 0.04274 -0.90477 -0.02120 0.42538", fovy="49"
    )
    ET.SubElement(
        tree.find("asset"), "material", name="wall_paint", rgba="0.86 0.87 0.87 1", emission="0.32", specular="0"
    )
    for wall in world.findall("geom"):
        if wall.get("name", "").startswith("wall_"):
            del wall.attrib["rgba"]
            wall.set("material", "wall_paint")
    # Frame the dark tabletop with two visible walls. Keep the original physical room boundaries.
    for name, pos, size in (
        ("backdrop_back", "-0.10 0 0.30", "0.005 0.8 0.30"),
        ("backdrop_side", "0.25 0.29 0.30", "0.8 0.005 0.30"),
    ):
        ET.SubElement(
            world,
            "geom",
            name=name,
            type="box",
            pos=pos,
            size=size,
            material="wall_paint",
            contype="0",
            conaffinity="0",
        )
    contact = ET.SubElement(tree.getroot(), "contact")
    colors = ("0.03 0.19 0.83", "0.98 0.52 0.41", "0.30 0.84 0.18")
    for i, name in enumerate(brick_names):
        color = colors[i % len(colors)]
        body = ET.SubElement(world, "body", name=name, pos=f"0.2 0 {BRICK_HALF_HEIGHT_M}")
        ET.SubElement(body, "freejoint")
        ET.SubElement(
            body,
            "geom",
            type="box",
            name=f"{name}_brick",
            size=f"0.016 0.008 {BRICK_HALF_HEIGHT_M}",
            rgba=color + " 1",
            mass="0.003",
            friction="1.0 0.01 0.001",
        )
        for jaw in JAW_MESHES:
            ET.SubElement(
                contact,
                "pair",
                geom1=jaw,
                geom2=f"{name}_brick",
                condim="3",
                friction=f"{JAW_BRICK_SLIDING_FRICTION} {JAW_BRICK_SLIDING_FRICTION} 0.01 0.001 0.001",
            )
    tray = ET.SubElement(world, "body", name="basket", pos=f"{BASKET[0]} {BASKET[1]} 0")
    tan = "0.63 0.44 0.24 1"
    ET.SubElement(tray, "geom", name="basket_floor", type="cylinder", size=f"{RADIUS} 0.002", pos="0 0 0.002", rgba=tan)
    for angle in np.arange(24) * 2 * np.pi / 24:
        pos = f"{RADIUS * np.cos(angle)} {RADIUS * np.sin(angle)} 0.012"
        ET.SubElement(
            tray,
            "geom",
            type="box",
            size="0.002 0.0083 0.012",
            pos=pos,
            quat=f"{np.cos(angle / 2)} 0 0 {np.sin(angle / 2)}",
            rgba=tan,
        )
    tree.write(path)


def pickup_robot(work):
    tree = ET.parse(STOCK_URDF)
    tree.find("material[@name='3d_printed']/color").set("rgba", "0.82 0.83 0.80 1")
    for jaw, mesh in JAW_MESHES.items():
        geom = tree.find(f".//collision/geometry/mesh[@filename='assets/{mesh}']/../..")
        geom.set("name", jaw)
    for mesh in tree.iter("mesh"):
        mesh.set("filename", str(STOCK_URDF.parent / mesh.attrib["filename"]))
    path = work / "pickup_arm.urdf"
    tree.write(path)
    return so101_robot(path, actuators="actuators_robotd.toml")


def pickup_scene(work, joints, brick_names=BRICKS):
    xml = work / "scene.xml"
    scene_file(xml, brick_names)
    return SceneSpec(
        "lego_pick",
        {"mjcf": xml},
        tuple(joints),
        frames=(*brick_names, "gripper_frame_link"),
        bodies=tuple(brick_names),
        cameras=("front",),
        physics_dt=1 / (FPS * 6),
        decimation=6,
        robot=pickup_robot(work),
    )


def reset_pickup(sim, starts, shifted_ids, *, brick_jitter_xy=None, objects=None):
    ids = torch.arange(len(starts))
    commands = torch.as_tensor(np.asarray(starts), dtype=torch.float32)
    sim.reset(ids)
    sim.set_joint_state(ids, commands, torch.zeros_like(commands))
    if objects is None:
        objects = dict(zip(BRICKS, ((0.175, -0.067, 0.0), (0.175, -0.025, 0.0), (0.222, -0.033, 0.0)), strict=True))
    for name, (x, y, yaw) in objects.items():
        state = sim.body_state(name).clone()
        state[:, :7] = torch.tensor([x, y, BRICK_HALF_HEIGHT_M, np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])
        state[shifted_ids, 0] += 0.012
        state[shifted_ids, 1] -= 0.01
        if brick_jitter_xy is not None:
            state[:, :2] += torch.as_tensor(brick_jitter_xy, dtype=state.dtype)
        sim.set_body_state(name, ids, state)
    action = sim.action_of(commands)
    for _ in range(10):
        sim.set_action(action)
        sim.step()


class Policy:
    def __init__(self, work, cfg):
        from flux_action.models.video_vae import load_video_vae
        from huggingface_hub import hf_hub_download

        encoder = hf_hub_download(
            "black-forest-labs/flux-3-action-base", "video_vae.safetensors", revision=REVISION, local_files_only=True
        )
        self.vae = load_video_vae(encoder, device="cuda")
        ck = torch.load(work / "head.pt", weights_only=True, map_location="cuda")
        if (ck["history"], ck["horizon"], ck["label"]) != (8, 1, "eight_ticks_90"):
            raise ValueError("expected the validation-selected dense-history one-step checkpoint")
        state = ck["state_dict"]
        self.head = LatentActionHead(*(state[k] for k in ("robot_mean", "robot_scale", "delta_scale"))).cuda().eval()
        self.head.load_state_dict(state)
        self.scale, self.offset = np.array(cfg["scale"]), np.array(cfg["offset"])
        self.resize = {}

    def encode(self, rgb):
        # Exact area-weighted spatial resampling before training's square resize and gray right tile.
        batch = torch.as_tensor(np.asarray(rgb), device="cuda").permute(0, 3, 1, 2).float()
        h, w = batch.shape[-2:]
        for n in (h, w):
            if n not in self.resize:
                edges = torch.arange(257, device="cuda") * (n / 256)
                pixels = torch.arange(n, device="cuda")
                overlap = torch.minimum(edges[1:, None], pixels + 1) - torch.maximum(edges[:-1, None], pixels)
                self.resize[n] = overlap.clamp_min(0) / (n / 256)
        batch = (self.resize[h] @ batch @ self.resize[w].T).round().to(torch.bfloat16)
        canvas = torch.cat((batch, torch.full_like(batch, 128)), dim=-1).div_(127.5).sub_(1)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return self.vae.encode_frame(canvas)[:, :, 0, :, :8].float()

    def act(self, old, newest, states, commands):
        history = np.concatenate((states * self.scale + self.offset, commands * self.scale + self.offset), -1)
        robot = torch.as_tensor(history, device="cuda", dtype=torch.float32).flatten(1)
        delta = self.head(torch.stack((old, newest), 1), robot).cpu().numpy()
        if not np.isfinite(delta).all():
            raise ValueError("nonfinite predicted command")
        return commands[:, -1] + delta / self.scale


def trial(work, cfg, policy, live):
    out = work / "out"
    scene = pickup_scene(work, cfg["joints"])
    lo, hi = np.array(cfg["lower"]), np.array(cfg["upper"])
    demo_starts = np.array([[-0.49, -98.13, 99.38, 46.33, 3.49, 1.43], [3.75, -98.30, 99.20, 71.82, 48.18, 1.17]])
    starts = list(np.clip((demo_starts - policy.offset) / policy.scale, lo, hi))
    names = ["demo-pose-a", "demo-pose-b"]
    if live is not None:
        starts.append(live["q"].reshape(-1, 6)[-1])
        names.append("rig-pose")
    starts.append(starts[0])
    names.append("hold-control")
    count = len(names)
    sim = make_sim("mujoco", scene, num_envs=count)
    ids = torch.arange(count)
    cmd = np.array(starts)
    reset_pickup(sim, starts, [1])

    def brick_positions():
        return np.stack([sim.frame_pos(b).numpy() for b in BRICKS], 1)

    initial = brick_positions()
    hist_q, hist_cmd, hist_maps = deque(maxlen=8), deque(maxlen=8), deque(maxlen=8)
    traces = [[] for _ in names]
    tracking = np.zeros((count, 6), dtype=int)
    faults = [None] * count
    bounds_clipped = np.zeros(count, dtype=int)
    writers = [
        imageio.get_writer(
            out / f"{n}.mp4",
            fps=FPS,
            codec="libx264",
            macro_block_size=1,
            output_params=["-threads", "1", "-movflags", "+faststart"],
        )
        for n in names
    ]
    try:
        for i in range(cfg["seconds"] * FPS + 8):
            q = sim.joint_pos().numpy().astype(float)
            rgb = sim.render("front", ids, width=400, height=300).numpy()
            hist_q.append(q.copy())
            hist_cmd.append(cmd.copy())
            hist_maps.append(policy.encode(rgb))
            raw = cmd.copy()
            if len(hist_maps) == 8:
                raw = policy.act(hist_maps[0], hist_maps[-1], np.stack(hist_q, 1), np.stack(hist_cmd, 1))
            requested = np.clip(raw, lo, hi)
            next_cmd = cmd + np.clip(requested - cmd, -cfg["speed"] / FPS, cfg["speed"] / FPS)
            next_cmd[-1] = starts[-1]
            for j in range(count):
                if faults[j] is not None:
                    next_cmd[j] = cmd[j]
                elif j != count - 1 and np.any(np.abs(next_cmd[j] - raw[j]) > 1e-6):
                    bounds_clipped[j] += 1
            action = sim.action_of(torch.tensor(next_cmd, dtype=torch.float32))
            applied = sim.target_of(action).numpy().copy()
            sim.set_action(action)
            sim.step()
            measured = sim.joint_pos().numpy().copy()
            bricks = brick_positions()
            tip = sim.frame_pos("gripper_frame_link").numpy()
            tracking = np.where(np.abs(measured - next_cmd) > np.deg2rad(cfg["tracking_error_deg"]), tracking + 1, 0)
            for j in range(count):
                if faults[j] is None and np.any(tracking[j] >= np.ceil(FPS * cfg["tracking_error_s"])):
                    faults[j] = {
                        "tick": i,
                        "reason": "sustained joint tracking error",
                        "joint": cfg["joints"][int(tracking[j].argmax())],
                    }
                    next_cmd[j] = np.clip(measured[j], lo, hi)
                traces[j].append(
                    {
                        "tick": i,
                        "q": q[j].tolist(),
                        "cmd": cmd[j].tolist(),
                        "raw": raw[j].tolist(),
                        "applied": applied[j].tolist(),
                        "next_cmd": next_cmd[j].tolist(),
                        "q_after": measured[j].tolist(),
                        "bricks": bricks[j].tolist(),
                        "tip": tip[j].tolist(),
                    }
                )
                writers[j].append_data(rgb[j])
            cmd = next_cmd
            if i % 90 == 0:
                print(f"Simulated tick {i}, faults={faults}", flush=True)
    finally:
        for writer in writers:
            writer.close()
        sim.close()
    result = {}
    for j, name in enumerate(names):
        positions = np.array([r["bricks"] for r in traces[j]])
        inside = inside_basket(positions)
        lift = positions[:, :, 2] - initial[j, :, 2]
        placed = inside[-15:].all(0) & (lift.max(0) > 0.015)
        result[name] = {
            "initial_q": np.asarray(starts[j]).tolist(),
            "fault": faults[j],
            "clipped_ticks": int(bounds_clipped[j]),
            "max_lift_mm": np.round(lift.max(0) * 1000, 1).tolist(),
            "placed": placed.tolist(),
            "max_brick_travel_mm": np.round(np.linalg.norm(positions - initial[j], axis=-1).max(0) * 1000, 1).tolist(),
            "max_arm_excursion_deg": float(
                np.rad2deg(np.abs(np.array([r["q_after"] for r in traces[j]])[:, :5] - starts[j][:5]).max())
            ),
        }
        (out / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in traces[j]))
    return result


def check_readout(policy):
    """Compare the rollout path against the original held-out feature cache at identical episode ticks."""
    data = Path("/data/lego-064c9e2-side256-v1")
    errors = []
    for episode in (3, 27, 59, 91):
        stored = torch.load(data / "flux-side-62878e2-observed-v1" / f"{episode}.pt", weights_only=True)
        with np.load(data / f"{episode}.npz") as source:
            frames = source["rgb"]
            ticks = np.array([7, len(frames) // 2])
            ix = ticks[:, None] + np.arange(-7, 1)
            measured, issued = source["state"][ix], source["action"][ix]
            encoded = policy.encode(frames[ix[:, [0, -1]].flatten()]).reshape(2, 2, 96, 8, 8)
        features = stored["maps"][ix[:, [0, -1]]].float().cuda()
        reference = policy.head(features, stored["robot"][ix].flatten(1).cuda()).cpu().numpy()
        q, cmd = (measured - policy.offset) / policy.scale, (issued - policy.offset) / policy.scale
        proposed = policy.act(encoded[:, 0], encoded[:, 1], q, cmd)
        errors.extend(np.abs((proposed - cmd[:, -1]) * policy.scale - reference))
    return {
        "windows": len(errors),
        "max_difference_native": float(np.max(errors)),
        "mean_difference_native": float(np.mean(errors)),
    }


@torch.inference_mode()
def main(work, sim):
    torch.set_num_threads(2)
    cfg = json.loads((work / "settings.json").read_text())
    (work / "out").mkdir()
    policy = Policy(work, cfg)
    parity = check_readout(policy)
    live = np.load(work / "live.npz") if (work / "live.npz").exists() else None
    report = {"settings": cfg, "simulated_hz": FPS, "readout_parity": parity}
    if sim:
        report["trials"] = trial(work, cfg, policy, live)
    if live is not None:
        start = time.perf_counter()
        if "pairs" in live:
            images, pairs = live["images"], live["pairs"]
        else:
            images, pairs = live["rgb"][[0, -1]], np.array([[0, 1]])
        maps = torch.cat([policy.encode(images[i : i + 4]) for i in range(0, len(images), 4)])
        q = live["q"].reshape(-1, 8, 6)
        cmd = live["cmd"].reshape(-1, 8, 6)
        targets = policy.act(maps[pairs[:, 0]], maps[pairs[:, 1]], q, cmd)
        deltas = np.rad2deg(targets - cmd[:, -1])
        report["live_readonly"] = {
            "windows": len(deltas),
            "median_delta_deg": np.median(deltas, axis=0).tolist(),
            "max_abs_delta_deg": np.abs(deltas).max(axis=0).tolist(),
            "peak_to_peak_actual_cmd_deg": np.rad2deg(np.ptp(cmd[:, -1], axis=0)).tolist(),
            "offline_batch_seconds": time.perf_counter() - start,
        }
        records = [
            {
                "q_meas": measured[-1].tolist(),
                "q_cmd": issued[-1].tolist(),
                "proposed_target": target.tolist(),
                "state_stamp_ns": int(stamp),
            }
            for measured, issued, target, stamp in zip(
                q, cmd, targets, live["stamp_ns"].reshape(-1, 8)[:, -1], strict=True
            )
        ]
        (work / "out" / "shadow.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    (work / "out/result.json").write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2] == "sim")
