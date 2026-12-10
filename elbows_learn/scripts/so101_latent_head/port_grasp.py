"""Infer the first pickup position from recorded jaw closure and test it in the 35 mm scene."""

import argparse
import json
import tempfile
import xml.etree.ElementTree as ET
from dataclasses import replace
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import torch
from placement import LIFT_HEIGHT_M, BrickContacts, score_placement
from rollout import BRICK_HALF_HEIGHT_M, FPS, pickup_scene
from scripted_expert import TIP
from sim_lift_data import lift_score

from elbows_sim import make_sim


def gripper_pose(sim, q):
    joints = torch.as_tensor(q[None], dtype=torch.float32)
    sim.set_joint_state(torch.tensor([0]), joints, torch.zeros_like(joints))
    return sim.frame_pos(TIP)[0].numpy(), sim.frame_rot(TIP)[0].numpy()


def tool_offset(sim, expert_dir):
    """Estimate the held brick center in the tool frame from both known scripted pinches."""
    offsets = []
    for layout in "ab":
        rows = [json.loads(s) for s in (expert_dir / f"start-{layout}.jsonl").read_text().splitlines()]
        for row in [r for r in rows if r["phase"] == "grasp"][-4:]:
            origin, rotation = gripper_pose(sim, np.array(row["measured"]))
            offsets.append(rotation.T @ (np.array(row["bricks"]["green"]) - origin))
    return np.median(offsets, axis=0)


def infer_grasp(sim, measured, jaw, offset):
    # Hysteresis in the recording's 0..100 gripper units. Ignore the closed initial rest.
    openings = np.flatnonzero(jaw >= 20)
    if not len(openings):
        return None
    opened = int(openings[0])
    closures = np.flatnonzero(jaw[opened:] <= 12)
    if not len(closures):
        return None
    closed = opened + int(closures[0])
    last_open = int(np.flatnonzero(jaw[:closed] >= 20)[-1])
    window = np.arange(max(0, last_open - 6), min(len(jaw), closed + 5))
    poses = [gripper_pose(sim, measured[t]) for t in window]
    centers = np.stack([origin + rotation @ offset for origin, rotation in poses])
    i = int(np.argmin(centers[:, 2]))
    axis = poses[i][1][:, 0]
    return {
        "last_open": last_open,
        "closed": closed,
        "minimum_tick": int(window[i]),
        "pinch_xyz_m": centers[i].tolist(),
        "yaw_rad": float(np.arctan2(axis[1], axis[0]) + np.pi / 2),
    }


def replay(sim, cfg, q, commands, grasp, start, end, surface=0.0, *, retarget=False, example=None, release_tick=None):
    ids = torch.tensor([0])
    lower, upper = np.array(cfg["lower"]), np.array(cfg["upper"])
    start_q = np.clip(q[start], lower, upper)
    vel = (q[start] - q[start - 1]) * FPS if start else np.zeros(6)
    if retarget:
        vel = np.zeros(6)
    sim.reset(ids)
    sim.set_joint_state(
        ids, torch.tensor(start_q[None], dtype=torch.float32), torch.tensor(vel[None], dtype=torch.float32)
    )
    body = sim.body_state("blue").clone()
    x, y, _ = grasp["pinch_xyz_m"]
    yaw = grasp["yaw_rad"]
    resting_z = surface + BRICK_HALF_HEIGHT_M
    body[0, :7] = torch.tensor([x, y, resting_z, np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])
    sim.set_body_state("blue", ids, body)
    # Localize one object. Keep the other two free bricks outside the replayed reach.
    for name, position in (("green", (0.45, -0.25, resting_z)), ("pink", (0.45, -0.21, resting_z))):
        body = sim.body_state(name).clone()
        body[0, :3] = torch.tensor(position)
        sim.set_body_state(name, ids, body)
    active = np.clip(commands[start], lower, upper)
    if retarget:
        active = start_q.copy()
    trim = np.zeros(5)
    examples = []
    errors = np.zeros(6, dtype=int)
    stop = None
    blocks, tips, contacts = [], [], []
    mesh_contacts, jaw_targets = [], []
    # This diagnostic uses the MuJoCo backend. Only contacts on the target brick
    # count, so an airborne brick on the rim or touching the arm cannot pass.
    model, data = sim.model, sim.datas[0]
    brick_id = model.body("blue").id
    jaws = {model.body(n).id for n in ("gripper_link", "moving_jaw_so101_v1_link")}
    probe = BrickContacts(sim, "blue")
    for t in range(start, end):
        target = np.clip(commands[t + 1], lower, upper)
        measured = sim.joint_pos()[0].numpy()
        if retarget:
            # Offline reference follower. It can look ahead in the recorded motion. The exported
            # observation is causal. Save the issued target and the target after actuator clipping.
            target = q[t + 1].copy()
            following = q[min(t + 2, end), :5]
            preceding = q[max(t, start), :5]
            target[:5] += following - preceding
            trim = np.clip(trim + 0.055 * (target[:5] - measured[:5]), -0.085, 0.085)
            target[:5] += trim
            target[5] = max(0.01, target[5])
            target = np.clip(target, measured - 0.14, measured + 0.14)
        previous = active.copy()
        active = np.clip(active + np.clip(target - active, -cfg["speed"] / FPS, cfg["speed"] / FPS), lower, upper)
        if example is not None:
            examples.append(
                (sim.render("front", width=400, height=300)[0].numpy(), measured.copy(), previous, active.copy())
            )
        sim.set_action(sim.action_of(torch.tensor(active[None], dtype=torch.float32)))
        sim.step()
        measured = sim.joint_pos()[0].numpy()
        err = np.abs(measured - active)
        errors = np.where(err > np.deg2rad(cfg["tracking_error_deg"]), errors + 1, 0)
        blocks.append(sim.body_state("blue")[0, :3].numpy())
        tips.append(sim.frame_pos(TIP)[0].numpy())
        geom_pairs = data.contact.geom[: data.ncon]
        pairs = model.geom_bodyid[geom_pairs]
        partners = {int(b) for pair in pairs if brick_id in pair for b in pair if b != brick_id}
        contacts.append(partners == jaws)
        mesh_contacts.append(probe.read())
        jaw_targets.append(active[5])
        if np.any(errors >= np.ceil(FPS * cfg["tracking_error_s"])):
            stop = {"tick": t, "joint": cfg["joints"][errors.argmax()]}
            break
    only_jaw_meshes, jaw_support, tray_floor = np.asarray(mesh_contacts).T
    if examples:
        frames, q_before, previous, issued = map(np.stack, zip(*examples, strict=True))
        np.savez_compressed(
            example.with_suffix(".npz"),
            rgb=frames,
            q=q_before,
            active=previous,
            command=issued,
            actuator_target=sim.target_of(sim.action_of(torch.as_tensor(issued, dtype=torch.float32))).numpy(),
            brick_after=np.stack(blocks),
            tip_after=np.stack(tips),
            only_both_jaws_after=contacts,
            jaw_support_after=jaw_support,
            tray_floor_only_after=tray_floor,
            source_tick=np.arange(start, start + len(frames)),
        )
        with imageio.get_writer(
            example.with_suffix(".mp4"),
            fps=FPS,
            codec="libx264",
            macro_block_size=1,
            output_params=["-movflags", "+faststart"],
        ) as writer:
            for frame in frames:
                writer.append_data(frame)
    block_positions, tool_positions = np.stack(blocks), np.stack(tips)
    airborne = (block_positions[:, 2] > resting_z + LIFT_HEIGHT_M) & np.asarray(contacts)
    boundaries = np.diff(np.r_[False, airborne, False].astype(int))
    runs = np.flatnonzero(boundaries == -1) - np.flatnonzero(boundaries == 1)
    contact_ticks = int(runs.max(initial=0))
    return {
        "first_tick": start,
        "last_tick": start + len(blocks) - 1,
        "tracking_stop": stop,
        "longest_airborne_two_jaw_ticks": contact_ticks,
        **lift_score(block_positions, tool_positions, resting_z),
        **score_placement(
            block_positions,
            tool_positions,
            airborne & only_jaw_meshes,
            jaw_support,
            tray_floor,
            jaw_targets,
            start,
            surface,
            # At controller transition t the recorded reference is sample t+1.
            release_tick - 1 if release_tick is not None else None,
        ),
    }


def raised_work_surface(scene, height, path):
    tree = ET.parse(scene.assets["mjcf"])
    world = tree.find("worldbody")
    # Keep the base on its mount. Raise the pickup work surface and basket together.
    ET.SubElement(
        world,
        "geom",
        type="box",
        name="pickup_surface",
        pos=f"0.28 0 {height / 2}",
        size=f"0.22 0.30 {height / 2}",
        material="table",
    )
    basket = world.find("body[@name='basket']")
    xy = basket.attrib["pos"].split()[:2]
    basket.set("pos", " ".join([*xy, str(height)]))
    tree.write(path)
    return replace(scene, assets={**scene.assets, "mjcf": path})


def main(cache, rollout, output, export_clips=False):
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    cfg = json.loads((rollout / "base-35mm-inference/result.json").read_text())["settings"]
    scale, offset = np.array(cfg["scale"]), np.array(cfg["offset"])
    report, trajectories = {}, {}
    with tempfile.TemporaryDirectory() as tmp:
        scene = pickup_scene(Path(tmp), cfg["joints"])
        sim = make_sim("mujoco", scene, num_envs=1)
        try:
            pinch = tool_offset(sim, rollout / "scripted-expert-35mm")
            for ep in (3, 27, 59, 91):
                robot = (
                    torch.load(cache / f"{ep}.pt", map_location="cpu", weights_only=True)["robot"].numpy().astype(float)
                )
                q = (robot[:, :6] - offset) / scale
                commands = (robot[:, 6:] - offset) / scale
                grasp = infer_grasp(sim, q, robot[:, 5], pinch)
                if grasp is None:
                    raise ValueError(f"Missing first closure in pilot episode {ep}")
                reopen = np.flatnonzero(robot[grasp["closed"] :, 5] >= 20)
                end = min(len(robot) - 1, grasp["closed"] + int(reopen[0]) if len(reopen) else len(robot) - 1)
                trajectories[ep] = (q, commands, end)
                report[ep] = {
                    **grasp,
                    "pinch_minus_rest_height_mm": 1000 * (grasp["pinch_xyz_m"][2] - BRICK_HALF_HEIGHT_M),
                    "from_start": replay(sim, cfg, q, commands, grasp, 0, end),
                    "from_near_close": replay(sim, cfg, q, commands, grasp, max(0, grasp["last_open"] - 12), end),
                }
            for ep, (q, commands, end) in trajectories.items():
                grasp = report[ep]
                height = (
                    float(np.median([v["pinch_minus_rest_height_mm"] for k, v in report.items() if k != ep])) / 1000
                )
                corrected = raised_work_surface(scene, height, Path(tmp) / f"raised-{ep}.xml")
                adjusted = make_sim("mujoco", corrected, num_envs=1)
                try:
                    grasp["surface_fit_from_other_episodes_mm"] = 1000 * height
                    grasp["corrected_pinch_height_error_mm"] = grasp["pinch_minus_rest_height_mm"] - 1000 * height
                    grasp["raised_near_close"] = replay(
                        adjusted, cfg, q, commands, grasp, max(0, grasp["last_open"] - 12), end, height
                    )
                    start = max(0, grasp["last_open"] - 12)
                    grasp["retarget_from_start"] = replay(
                        adjusted, cfg, q, commands, grasp, 0, end, height, retarget=True
                    )
                    held = replay(adjusted, cfg, q, commands, grasp, start, end, height, retarget=True)
                    grasp["retarget_near_close"] = held
                    if (
                        export_clips
                        and held["lifted"]
                        and held["longest_airborne_two_jaw_ticks"] >= 3
                        and held["tracking_stop"] is None
                    ):
                        name = f"episode-{ep}-first-grasp"
                        verified = replay(
                            adjusted,
                            cfg,
                            q,
                            commands,
                            grasp,
                            start,
                            end,
                            height,
                            retarget=True,
                            example=output.parent / name,
                        )
                        if verified != held:
                            raise ValueError("Rendered demonstration did not reproduce the headless replay")
                        grasp["diagnostic_clip"] = name
                finally:
                    adjusted.close()
        finally:
            sim.close()
    with output.open("x") as f:
        json.dump({"tool_to_brick_m": pinch.tolist(), "episodes": report}, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cache", type=Path, default=Path("runs/so101-lego-dense/test-features"))
    parser.add_argument("--rollout", type=Path, default=Path("runs/so101-lego-rollout"))
    parser.add_argument(
        "--export-clips", action="store_true", help="Save successful retargeted diagnostic segments as MP4 and NPZ"
    )
    args = parser.parse_args()
    main(args.cache, args.rollout, args.output, args.export_clips)
