"""Paired camera substitutions, command-feedback replay, and physical policy takeovers in MuJoCo."""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from rollout import BASKET, FPS, Policy, check_readout, inside_basket, pickup_scene, reset_pickup

from elbows_sim import make_sim

CACHE = Path("/data/lego-064c9e2-side256-v1/flux-side-62878e2-observed-v1")
TEST = (3, 27, 59, 91)
LAGS = torch.arange(-7, 1)
VISUAL = [-7, 0]
HORIZON = 30


def mae(errors):
    absolute = np.abs(np.asarray(errors))
    return {"arm": float(absolute[..., :5].mean()), "gripper": float(absolute[..., 5].mean())}


def camera_pairs(maps, ticks):
    return maps[ticks[:, None] + torch.tensor(VISUAL)].float().cuda()


def feedback_replay(policy, robot, maps, ticks):
    """Integrate both predictions from the same initial command for identical horizons."""
    lower = torch.tensor([-100.0] * 5 + [0.0], device="cuda")
    upper = torch.full_like(lower, 100.0)
    initial = robot[ticks[:, None] + LAGS, 6:].clone()
    own = initial.clone()
    integrated = initial[:, -1].clone()
    endpoint = {}
    for k in range(HORIZON):
        t = ticks + k
        obs = camera_pairs(maps, t)
        history = robot[t[:, None] + LAGS]
        expert_delta = policy.head(obs, history.flatten(1))
        predicted_history = history.clone()
        predicted_history[:, :, 6:] = own
        self_delta = policy.head(obs, predicted_history.flatten(1))
        # Work in the original normalized command space; apply identical range bounds to both accumulators.
        integrated = (integrated + expert_delta).clamp(lower, upper)
        proposed = (own[:, -1] + self_delta).clamp(lower, upper)
        own = torch.cat((own[:, 1:], proposed[:, None]), dim=1)
        if k in (0, 7, 29):
            target = robot[t + 1, 6:]
            endpoint[k + 1] = {
                name: mae((value - target).cpu().numpy())
                for name, value in (
                    ("recorded_command_history", integrated),
                    ("self_command_history", proposed),
                    ("hold_start", initial[:, -1]),
                )
            }
    return endpoint


def public_replays(policy, scene, starts):
    """Only substitute images or command inputs. The original labels and measured joints stay aligned."""
    out = {}
    for ep in TEST:
        data = torch.load(CACHE / f"{ep}.pt", weights_only=True, map_location="cpu")
        robot = data["robot"].float().cuda()
        maps = data["maps"]
        ticks = torch.arange(7, len(robot) - HORIZON, HORIZON)
        entry = {"windows": len(ticks), "endpoint_mae_native": feedback_replay(policy, robot, maps, ticks)}
        out[ep] = entry
        if ep not in (3, 91):
            continue
        # Render the starting hold and first movement at recorded joint poses. Object poses in the
        # public dataset are unknown. This substitution includes scene appearance and object layout.
        stop = int(torch.where((robot[1:, 6:] - robot[:-1, 6:]).abs().amax(1) > 0.1)[0][0]) + 1
        last = min(stop + 30, len(robot) - 2)
        q = (robot[: last + 1, :6].cpu().numpy() - policy.offset) / policy.scale
        layout = "a" if ep == 3 else "b"
        sim = make_sim("mujoco", scene, num_envs=1)
        try:
            ids = torch.tensor([0])
            reset_pickup(sim, [starts[layout]], [0] if layout == "b" else [])
            frames = []
            for pose in q:
                q_t = torch.tensor(pose[None], dtype=torch.float32)
                sim.set_joint_state(ids, q_t, torch.zeros_like(q_t))
                frames.append(sim.render("front", width=400, height=300)[0].numpy())
            simulated = torch.cat([policy.encode(frames[i : i + 8]) for i in range(0, len(frames), 8)]).cpu()
        finally:
            sim.close()
        sensitivity = {}
        for key, t in (
            ("starting_hold", torch.arange(7, stop - 1)),
            ("first_motion", torch.arange(stop - 1, last + 1)),
        ):
            obs = robot[t[:, None] + LAGS].flatten(1)
            target = robot[t + 1, 6:] - robot[t, 6:]
            real = policy.head(camera_pairs(maps, t), obs)
            render = policy.head(camera_pairs(simulated, t), obs)
            sensitivity[key] = {
                "windows": len(t),
                "real_error": mae((real - target).cpu()),
                "render_error": mae((render - target).cpu()),
                "change_in_prediction": mae((real - render).cpu()),
            }
        entry["first_second_factorial"] = {
            name: feedback_replay(policy, robot, camera, torch.tensor([7]))
            for name, camera in (("real", maps), ("render", simulated))
        }
        entry["first_change_over_point_one_native"] = stop
        entry["matched_pose_camera_test_native"] = sensitivity
    return out


def takeovers(work, policy, cfg, scene, starts):
    # At each handoff, the policy receives the previous eight genuine measurements and active commands.
    # The continuously scripted branch supplies teacher-forced predictions and a platform replay control.
    records = {k: [json.loads(s) for s in (work / f"{k}.jsonl").read_text().splitlines()] for k in starts}
    commands = {k: np.array([r["command"] for r in rec]) for k, rec in records.items()}
    branches = []
    for layout, rec in records.items():
        branches.extend([(layout, "script", None), (layout, "approach", 8)])
        for label, phase in (("close", "grasp"), ("lift", "lift"), ("release", "open")):
            first_tick = next(row["tick"] for row in rec if row["phase"] == phase)
            branches.append((layout, label, first_tick))
    sim = make_sim("mujoco", scene, num_envs=len(branches))
    try:
        active = np.array([starts[k] for k, _, _ in branches])
        reset_pickup(sim, active, [j for j, (k, _, _) in enumerate(branches) if k == "b"])
        initial = sim.body_state("green")[:, :3].numpy().copy()
        hist_q = []
        hist_cmd = []
        hist_map = []
        faults = [None] * len(branches)
        tracking = np.zeros_like(active, dtype=int)
        traces = [[] for _ in branches]
        steps = max(len(rec) for rec in records.values())
        for tick in range(steps):
            q = sim.joint_pos().numpy()
            frame = sim.render("front", width=400, height=300).numpy()
            hist_q = (hist_q + [q])[-8:]
            hist_cmd = (hist_cmd + [active.copy()])[-8:]
            hist_map = (hist_map + [policy.encode(frame)])[-8:]
            scripted = np.stack([commands[k][min(tick, len(commands[k]) - 1)] for k, _, _ in branches])
            pred = active.copy()
            if tick >= 7:
                pred = policy.act(hist_map[0], hist_map[-1], np.stack(hist_q, 1), np.stack(hist_cmd, 1))
            requested = np.clip(pred, cfg["lower"], cfg["upper"])
            limited = active + np.clip(requested - active, -cfg["speed"] / FPS, cfg["speed"] / FPS)
            next_cmd = scripted.copy()
            for j, (_, _, at) in enumerate(branches):
                if at is not None and tick >= at:
                    next_cmd[j] = active[j] if faults[j] is not None else limited[j]
            sim.set_action(sim.action_of(torch.tensor(next_cmd, dtype=torch.float32)))
            sim.step()
            measured = sim.joint_pos().numpy()
            tracking = np.where(np.abs(measured - next_cmd) > np.deg2rad(cfg["tracking_error_deg"]), tracking + 1, 0)
            brick = sim.body_state("green")[:, :3].numpy()
            tip = sim.frame_pos("gripper_frame_link").numpy()
            for j, (layout, _, at) in enumerate(branches):
                traces[j].append(
                    {
                        "tick": tick,
                        "brick": brick[j].tolist(),
                        "tip": tip[j].tolist(),
                        "grip_rad": float(measured[j, 5]),
                        "cmd": next_cmd[j].tolist(),
                        "raw": pred[j].tolist(),
                        "error_native": ((pred[j] - scripted[j]) * policy.scale).tolist(),
                        "velocity_error_native": (
                            (active[j] + active[j] - hist_cmd[-2][j] - scripted[j]) * policy.scale
                        ).tolist()
                        if tick
                        else [0.0] * 6,
                    }
                )
                if faults[j] is None and np.any(tracking[j] >= np.ceil(FPS * cfg["tracking_error_s"])):
                    faults[j] = tick
                    if at is not None and tick >= at:
                        next_cmd[j] = np.clip(measured[j], cfg["lower"], cfg["upper"])
            active = next_cmd.copy()
            if tick % 75 == 0:
                print(f"Simulated {tick}/{steps}", flush=True)
    finally:
        sim.close()
    out = {}
    references = {layout: traces[j] for j, (layout, _, at) in enumerate(branches) if at is None}
    for j, (layout, label, at) in enumerate(branches):
        rows = traces[j][: len(records[layout])]
        pos = np.array([r["brick"] for r in rows])
        dist = np.linalg.norm(pos - np.array([r["tip"] for r in rows]), axis=1)
        lift = (pos[:, 2] - initial[j, 2]) * 1000
        result = {
            "first_policy_tick": at,
            "tracking_stop_tick": faults[j],
            "peak_lift_mm": float(lift.max()),
            "final_basket_distance_mm": float(np.linalg.norm(pos[-1, :2] - BASKET) * 1000),
            "placed": bool(lift.max() > 15 and inside_basket(pos[-15:]).all()),
            "final_grip_rad": rows[-1]["grip_rad"],
            "final_tool_distance_mm": float(dist[-1] * 1000),
        }
        out[f"{layout}_{label}"] = result
        if at is not None:
            reference = references[layout]
            result["first_tick_delta_deg"] = (
                np.rad2deg(np.array(rows[at]["raw"]) - np.array(rows[at - 1]["cmd"]))
            ).tolist()
            result["expert_first_tick_delta_deg"] = np.rad2deg(commands[layout][at] - commands[layout][at - 1]).tolist()
            for dt in (0, 7, 29):
                tick = at + dt
                result[f"tool_error_vs_script_mm_at_{dt + 1}_ticks"] = float(
                    np.linalg.norm(np.array(rows[tick]["tip"]) - reference[tick]["tip"]) * 1000
                )
            result["jaw_motion_first_8_ticks_deg"] = float(
                np.rad2deg(rows[at + 7]["grip_rad"] - rows[at - 1]["grip_rad"])
            )
            result["expert_jaw_motion_first_8_ticks_deg"] = float(
                np.rad2deg(reference[at + 7]["grip_rad"] - reference[at - 1]["grip_rad"])
            )
            result["lift_at_handoff_mm"] = float(lift[at - 1])
        else:
            result["max_replay_brick_error_mm"] = float(
                np.max(np.linalg.norm(pos - np.array([r["bricks"]["green"] for r in records[layout]]), axis=1)) * 1000
            )
            result["teacher_forced_by_phase"] = {}
            for phase in dict.fromkeys(r["phase"] for r in records[layout]):
                chosen = [
                    r for r, ref in zip(rows, records[layout], strict=True) if r["tick"] >= 8 and ref["phase"] == phase
                ]
                result["teacher_forced_by_phase"][phase] = {
                    "windows": len(chosen),
                    **{
                        name: mae([r[field] for r in chosen])
                        for name, field in (("model", "error_native"), ("velocity", "velocity_error_native"))
                    },
                }
    return out


@torch.inference_mode()
def main(work):
    torch.set_num_threads(2)
    cfg = json.loads((work / "settings.json").read_text())
    starts = json.loads((work / "starts.json").read_text())
    policy = Policy(work, cfg)
    scene = pickup_scene(work, cfg["joints"])
    result = {
        "sha256": cfg["sha256"],
        "parity": check_readout(policy),
        "recordings": public_replays(policy, scene, starts),
        "simulation": takeovers(work, policy, cfg, scene, starts),
    }
    (work / "diagnosis.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
