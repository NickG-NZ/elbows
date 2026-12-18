"""Closed-loop placement and matched target-movement tests. The learner sees RGB and joint history."""

import copy
import json
import math
import sys
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import torch
from placement import LIFT_HEIGHT_M, BrickContacts, score_placement
from rollout import BASKET, BRICK_HALF_HEIGHT_M, FPS, RADIUS
from scripted_expert import TIP
from varied_bc import HISTORY, goal_features, load_policy
from varied_pickup import HEIGHT, WIDTH, environment, execute, reset_case, visible_mask


def paired_cases(case):
    """Keep arm, colors and distractors fixed; move or rotate the same nearest brick."""
    target = case["target"]
    initial = np.asarray(case["objects"][target])
    neighbors = [np.array(v[:2]) for n, v in case["objects"].items() if n != target]
    variants = {"original": case}
    rng = np.random.default_rng(case["seed"])
    for angle in rng.permutation(np.arange(16) * np.pi / 8):
        xy = initial[:2] + 0.035 * np.array([np.cos(angle), np.sin(angle)])
        radius = np.linalg.norm(xy - BASKET)
        if (xy < [0.145, -0.115]).any() or (xy > [0.29, 0.085]).any() or radius < RADIUS + 0.027:
            continue
        if any(np.linalg.norm(xy - v) < 0.043 or radius >= np.linalg.norm(v - BASKET) for v in neighbors):
            continue
        moved = copy.deepcopy(case)
        moved["objects"][target][:2] = xy.tolist()
        variants["moved"] = moved
        break
    turned = copy.deepcopy(case)
    delta = math.radians(30 if case["seed"] % 2 else -30)
    turned["objects"][target][2] = (initial[2] + delta + np.pi / 2) % np.pi - np.pi / 2
    variants["rotated"] = turned
    return variants


@torch.inference_mode()
def rollout(net, case, video=None, stride=4, expert_prefix=(), before_command=None, *, requested_target=None):
    sim, _, rig, _ = environment(len(case["objects"]))
    reset_case(sim, case)
    target = requested_target or min(
        case["objects"], key=lambda n: np.linalg.norm(np.array(case["objects"][n][:2]) - BASKET)
    )
    cue_args = ()
    mask = None
    select_command = getattr(net, "select_command", None)
    if select_command is not None and stride != 1:
        raise ValueError("A per-tick command policy must receive a fresh observation every tick")
    if (mode := getattr(net, "goal_cue", None)) is not None:
        target = requested_target or case["target"]
        mask = np.zeros((HEIGHT, WIDTH), bool) if mode == "blank" else visible_mask(sim, target)
        if select_command is None:
            cue_args = (torch.from_numpy(goal_features(mask, mode))[None],)
    probe = BrickContacts(sim, target)
    q = sim.joint_pos()[0].numpy().copy()
    active = q.copy()
    lower, upper = np.array(rig["plan"]["q_min"]), np.array(rig["plan"]["q_max"])
    cap = rig["safety"]["max_speed_rad_s"] / FPS
    robot = []
    blocks = []
    tips = []
    contacts = []
    targets = []
    error_ticks = np.zeros(6, int)
    limited = 0
    stop = None
    approach = None
    closing = None
    initial_estimate = None
    for i in range(360):
        robot.append(np.r_[q, active])
        policy_tick = i - len(expert_prefix)
        infer = policy_tick >= 0 and policy_tick % stride == 0
        if i == 0 or infer or video is not None:
            rgb = sim.render("front", width=WIDTH, height=HEIGHT)[0].numpy()
            if getattr(net, "wrist", False):
                wrist = sim.render("wrist", width=WIDTH, height=HEIGHT)[0].numpy()
                if video is not None:
                    video.append_data(np.concatenate((rgb, wrist), axis=1))
                rgb = np.concatenate((rgb, wrist), axis=-1)
            elif video is not None:
                video.append_data(rgb)
        if i == 0:
            if select_command is None:
                first = torch.from_numpy(rgb.copy())[None]
            else:
                net.begin_episode(rgb[..., :3], mask)
        if infer and select_command is not None:
            chunk = select_command(rgb, q)[None]
        elif infer:
            live = torch.from_numpy(rgb.copy())[None]
            history = torch.from_numpy(np.array([robot[max(0, i + d)] for d in HISTORY], dtype=np.float32))[None]
            delta, pose = net(first, live, history, *cue_args)
            if requested_target is not None and i == 0:
                xy = pose[0, :2].numpy() * [0.06, 0.07] + [0.22, -0.02]
                distances = {n: float(1000 * np.linalg.norm(xy - p[:2])) for n, p in case["objects"].items()}
                initial_estimate = {
                    "xy_m": xy.tolist(),
                    "nearest_block": min(distances, key=distances.get),
                    "target_error_mm": distances[target],
                }
            chunk = q[None] + delta[0, :stride].numpy()
        desired = expert_prefix[i] if policy_tick < 0 else chunk[policy_tick % stride]
        if not np.isfinite(desired).all():
            raise FloatingPointError("Nonfinite policy command")
        nxt = np.clip(np.clip(desired, active - cap, active + cap), lower, upper)
        if before_command is not None and before_command(sim, i, q, active, nxt, error_ticks):
            return {"handoff_tick": i}
        if closing is None and active[5] >= 0.35 > nxt[5]:
            pos = sim.frame_pos(TIP)[0].numpy()
            brick = sim.frame_pos(target)[0].numpy()
            axis = sim.frame_rot(target)[0, :2, 1].numpy()
            closing = {
                "tick": i,
                "tool_to_expert_pinch_xy_mm": float(1000 * np.linalg.norm(pos[:2] - brick[:2] - 0.011 * axis)),
            }
            if requested_target is not None:
                distances = {
                    n: float(
                        1000
                        * np.linalg.norm(
                            pos[:2] - sim.frame_pos(n)[0, :2].numpy() - 0.011 * sim.frame_rot(n)[0, :2, 1].numpy()
                        )
                    )
                    for n in case["objects"]
                }
                closing["nearest_block"] = min(distances, key=distances.get)
                closing["distances_mm"] = distances
        limited += int(np.any(np.abs(nxt - desired) > 1e-6))
        active = nxt
        sim.set_action(sim.action_of(torch.as_tensor(active[None], dtype=torch.float32)))
        sim.step()
        q = sim.joint_pos()[0].numpy().copy()
        blocks.append(sim.body_state(target)[0, :3].numpy().copy())
        tips.append(sim.frame_pos(TIP)[0].numpy().copy())
        contacts.append(probe.read())
        targets.append(active[5])
        if i == 151:
            axis = sim.frame_rot(TIP)[0, :2, 0].numpy()
            approach = {"tip_xy": tips[-1][:2].tolist(), "jaw_angle": float(np.arctan2(axis[1], axis[0]) - np.pi / 2)}
        error = np.abs(q - active) > np.deg2rad(rig["safety"]["max_tracking_error_deg"])
        error_ticks = np.where(error, error_ticks + 1, 0)
        if error_ticks.max() >= np.ceil(FPS * rig["safety"]["tracking_error_s"]):
            stop = i
            break
    only, jaws, floor = np.asarray(contacts).T
    b, t = np.asarray(blocks), np.asarray(tips)
    airborne = only & (b[:, 2] > BRICK_HALF_HEIGHT_M + LIFT_HEIGHT_M)
    score = score_placement(b, t, airborne, jaws, floor, targets, 0, 0.0, 0)
    return {
        **score,
        "placed": bool(score["placed"] and stop is None),
        "tracking_stop": stop,
        "peak_mm": float(1000 * (b[:, 2].max() - BRICK_HALF_HEIGHT_M)),
        "min_tip_distance_mm": float(1000 * np.linalg.norm(t - b, axis=1).min()),
        "limit_ticks": limited,
        "approach": approach,
        "closing": closing,
        **({"initial_estimate": initial_estimate} if initial_estimate is not None else {}),
        "steps": len(b),
        "expert_prefix_ticks": len(expert_prefix),
    }


def evaluate(case, checkpoint, out, paired, clip, stride=4, archive=None, handoff="start"):
    torch.set_num_threads(1)
    net = load_policy(checkpoint)
    variants = paired_cases(case) if paired else {"original": case}
    prefix = ()
    if handoff != "start":
        if paired:
            raise ValueError("Expert prefix must match the original scene")
        with np.load(archive) as expert_clip:
            start = int(np.flatnonzero(expert_clip["phase"] == handoff)[0])
            prefix = expert_clip["command"][:start]
    records = {}
    for name, c in variants.items():
        expert = execute(c)
        if clip and name == "original":
            with imageio.get_writer(
                out / "rollout.mp4",
                fps=30,
                codec="libx264",
                macro_block_size=1,
                output_params=["-movflags", "+faststart"],
            ) as writer:
                policy = rollout(net, c, writer, stride, prefix)
        else:
            policy = rollout(net, c, stride=stride, expert_prefix=prefix)
        records[name] = {"target": c["objects"][case["target"]], "policy": policy, "expert": expert["status"]}
    (out / "scores.json").write_text(json.dumps({"seed": case["seed"], "results": records}, allow_nan=False))


if __name__ == "__main__":
    evaluate(
        json.loads(Path(sys.argv[1]).read_text()),
        Path(sys.argv[2]),
        Path(sys.argv[3]),
        sys.argv[4] == "1",
        sys.argv[5] == "1",
        int(sys.argv[6]),
        Path(sys.argv[7]) if len(sys.argv) > 7 else None,
        sys.argv[8] if len(sys.argv) > 8 else "start",
    )
