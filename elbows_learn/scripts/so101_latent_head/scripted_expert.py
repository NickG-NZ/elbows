"""Privileged, contact-based pick and place in the LEGO BC evaluation scene. Simulation only."""

import argparse
import json
import tempfile
import tomllib
from contextlib import ExitStack
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import torch
from elbows_sim.core.sim import Sim
from placement import LIFT_HEIGHT_M, BrickContacts, score_placement
from rollout import BASKET, BRICK_HALF_HEIGHT_M, BRICKS, FPS, inside_basket, pickup_scene, reset_pickup

from elbows_sim import make_sim

TIP = "gripper_frame_link"
# Initial simulation targets from the two demonstration-pose policy trials, in radians.
STARTS = {
    "a": [-0.010192381947027353, -1.76, 1.54, 0.8338684281388223, 0.16452296765654695, -0.2219343462162703],
    "b": [0.07800292306398485, -1.76, 1.54, 1.2909611087494886, 1.485550866838988, -0.2278809761385878],
}
SETUP = Path(__file__).resolve().parents[3] / "hardware/setups/so101/setup.toml"
OPEN = 0.45


class UnreachablePose(ValueError):
    """A requested manipulation waypoint is outside the IK tolerance."""


class TrackingStop(RuntimeError):
    """A joint exceeded the rig's tracking-error limit."""


class ArmIK:
    """Solve for the gripper reference and jaw orientation using a separate kinematics instance."""

    def __init__(self, sim: Sim, rig: dict):
        self.sim = sim
        self.ids = torch.tensor([0])
        self.zero = torch.zeros(1, 6)
        self.lower = np.maximum(rig["plan"]["q_min"], sim.target_of(-torch.ones(1, 6))[0].numpy())[:5]
        self.upper = np.minimum(rig["plan"]["q_max"], sim.target_of(torch.ones(1, 6))[0].numpy())[:5]

    def pose(self, q):
        self.sim.set_joint_state(self.ids, torch.tensor(np.r_[q, OPEN][None], dtype=torch.float32), self.zero)
        rot = self.sim.frame_rot(TIP)[0].numpy().astype(float)
        return np.r_[self.sim.frame_pos(TIP)[0].numpy(), 0.06 * rot[:, 2], 0.045 * rot[:, 0]]

    def solve(self, xyz, tilt_deg, seed=None, *, yaw=0.0, verify=False):
        # Pitch in the radial plane of this five-axis arm. Close across the brick's short side.
        radial = np.asarray(xyz[:2]) - self.sim.frame_pos("base_link")[0].numpy()[:2]
        radial /= np.linalg.norm(radial)
        tilt = np.deg2rad(tilt_deg)
        down = np.r_[radial * np.sin(tilt), -np.cos(tilt)]
        axis = np.array([-np.sin(yaw), np.cos(yaw), 0.0])
        jaw = axis - down * np.dot(axis, down)
        jaw /= np.linalg.norm(jaw)
        goal = np.r_[xyz, 0.06 * down, 0.045 * jaw]
        q = np.array([0.0, -0.45, 0.78, 1.4, 0.0]) if seed is None else seed.copy()
        for _ in range(70):
            error = goal - self.pose(q)
            jac = np.stack([(self.pose(q + d) - self.pose(q - d)) / 0.002 for d in 0.001 * np.eye(5)], axis=1)
            update = np.linalg.solve(jac.T @ jac + 1e-5 * np.eye(5), jac.T @ error)
            new_q = np.clip(q + np.clip(update, -0.2, 0.2), self.lower, self.upper)
            if np.linalg.norm(new_q - q) < 1e-5:
                break
            q = new_q
        if verify:
            pose = self.pose(q)
            if np.linalg.norm(xyz - pose[:3]) > 0.009 or np.dot(pose[6:] / 0.045, jaw) < 0.94:
                raise UnreachablePose("Waypoint position or jaw orientation out of tolerance")
        return q


@dataclass
class Stage:
    name: str
    joints: np.ndarray
    ramp: int
    dwell: int


@dataclass(frozen=True)
class Grasp:
    """Tool height above the table and offset along the long brick axis, in metres."""

    height: float = 0.010
    along: float = 0.0
    diagonal: bool = True


DEFAULT_GRASP = Grasp()


def grasp_candidates():
    # Start with a shallow, centered pinch. The fin contact patch can sit off-center on a rotated brick.
    for height in (0.010, 0.006):
        for along in (0.0, -0.006, 0.006):
            for diagonal in (True, False):
                yield Grasp(height, along, diagonal)


def pick_plan(ik: ArmIK, brick: np.ndarray, yaw=0.0, verify=False, *, grasp=DEFAULT_GRASP):
    long_axis = np.array([np.cos(yaw), np.sin(yaw)])
    jaw_axis = np.array([-np.sin(yaw), np.cos(yaw)])
    # The reference frame is on the fixed jaw. Preserve this offset over the tray too.
    offset = 0.011 * jaw_axis + grasp.along * long_axis
    pinch_xyz = np.r_[brick[:2] + offset, grasp.height]
    destination = BASKET + offset
    travel = destination - pinch_xyz[:2]
    lift_xy = pinch_xyz[:2] + 0.30 * travel if grasp.diagonal else pinch_xyz[:2]
    fraction = 0.80 if grasp.diagonal else 0.55
    crossing_xy = (1 - fraction) * pinch_xyz[:2] + fraction * destination

    above = ik.solve(pinch_xyz + [0, 0, 0.060], 22, yaw=yaw, verify=verify)
    pinch = ik.solve(pinch_xyz, 22, above, yaw=yaw, verify=verify)
    lift = ik.solve(np.r_[lift_xy, grasp.height + 0.042], 22, pinch, yaw=yaw, verify=verify)
    crossing = ik.solve(np.r_[crossing_xy, 0.080], 26, lift, yaw=yaw, verify=verify)
    over_basket = ik.solve(np.r_[destination, 0.047], 31, crossing, yaw=yaw, verify=verify)
    withdraw = ik.solve(np.r_[destination, 0.105], 35, over_basket, yaw=yaw, verify=verify)
    return [
        Stage("approach", np.r_[above, OPEN], 89, 15),
        Stage("descend", np.r_[pinch, OPEN], 38, 15),
        Stage("grasp", np.r_[pinch, 0.005], 19, 6),
        Stage("lift", np.r_[lift, -0.015], 24, 0),
        Stage("carry", np.r_[crossing, -0.015], 25, 0),
        Stage("carry", np.r_[over_basket, -0.015], 24, 14),
    ], withdraw


def run(
    sim: Sim,
    ik: ArmIK,
    rig: dict,
    layout: str,
    video=None,
    *,
    initial_q=None,
    brick_jitter_xy=None,
    check_placement=False,
    objects=None,
    requested_target=None,
):
    start = np.array(STARTS[layout] if initial_q is None else initial_q)
    shifted_ids = [0] if layout == "b" else []

    def reset(scene):
        reset_pickup(scene, [start], shifted_ids, brick_jitter_xy=brick_jitter_xy, objects=objects)

    reset(sim)
    names = BRICKS if objects is None else tuple(objects)
    if requested_target is not None and requested_target not in names:
        raise ValueError(f"Unknown requested block {requested_target!r}")
    target = requested_target or min(
        names, key=lambda name: np.linalg.norm(sim.frame_pos(name)[0].numpy()[:2] - BASKET)
    )
    initial = sim.body_state(target)[0, :3].numpy().astype(float)
    yaw = 0.0 if objects is None else objects[target][2]

    def execute_plan(scene, plan, check, writer=None):
        return follow_plan(
            scene,
            rig,
            names,
            target,
            *plan,
            start,
            scene.joint_pos()[0].numpy().copy(),
            check_placement=check,
            video=writer,
        )

    # This expert plans demonstrations from a known reset. Never rewind the execution scene or record
    # frames from a rejected preview. Live DAgger handoffs enter follow_plan directly.
    selected = None
    previews = []
    best_clearance = -np.inf
    for grasp in grasp_candidates():
        candidate = asdict(grasp)
        try:
            plan = pick_plan(ik, initial, yaw, verify=objects is not None, grasp=grasp)
        except UnreachablePose:
            previews.append({**candidate, "status": "ik"})
            continue
        if selected is None:
            selected = (grasp, plan)
        reset(ik.sim)
        try:
            preview, _ = execute_plan(ik.sim, plan, True)
        except TrackingStop:
            previews.append({**candidate, "status": "tracking_stop"})
            continue
        placed = preview["success"] and preview["placement_check"]["placed"]
        clearance = preview["min_table_clearance_m"]
        previews.append(
            {**candidate, "status": "placed" if placed else "failed_placement", "min_table_clearance_m": clearance}
        )
        if placed and clearance > best_clearance:
            selected = (grasp, plan)
            best_clearance = clearance
            # Prefer demonstrations without visible brick/table penetration on approach or landing.
            if clearance >= -0.001:
                break
    if selected is None:
        raise UnreachablePose("No reachable grasp and transfer path")
    grasp, plan = selected
    result, rows = execute_plan(sim, plan, check_placement, video)
    result["planning"] = {"selected": asdict(grasp), "previews": previews}
    return result, rows


def follow_plan(
    sim, rig, names, target, stages, withdraw, previous, command, *, check_placement=True, video=None, error_ticks=None
):
    """Execute from the current physics state, preserving the active target and tracking counters at handoff."""
    initial = sim.body_state(target)[0, :3].numpy().copy()
    probe = BrickContacts(sim, target)
    contacts = []
    min_clearance = probe.table_clearance_m()
    trim = np.zeros(5)
    previous_q = sim.joint_pos()[0].numpy().copy()
    release = None
    trace = []
    safety = rig["safety"]
    error_limit = np.deg2rad(safety["max_tracking_error_deg"])
    error_ticks = np.zeros(6, dtype=int) if error_ticks is None else error_ticks.copy()

    def step(phase, goal):
        nonlocal trim, command, error_ticks, previous_q, min_clearance
        q = sim.joint_pos()[0].numpy()
        # Frame and q_before are the observations available when issuing this tick's command.
        if video is not None:
            video.append_data(sim.render("front", width=400, height=300)[0].numpy())
        # Integral trim counters gravity. Damp the underdamped wrist using its measured motion per tick.
        trim = np.clip(trim + 0.055 * (goal[:5] - q[:5]), -0.085, 0.085)
        requested = goal.copy()
        requested[:5] += trim - 2.5 * (q[:5] - previous_q[:5])
        previous_q = q.copy()
        requested = np.clip(requested, q - 0.14, q + 0.14)
        max_step = safety["max_speed_rad_s"] / FPS
        command = np.clip(requested, command - max_step, command + max_step)
        command = np.clip(command, rig["plan"]["q_min"], rig["plan"]["q_max"])
        action = sim.action_of(torch.as_tensor(command[None], dtype=torch.float32))
        sim.set_action(action)
        sim.step()
        if check_placement:
            contacts.append(probe.read())
            min_clearance = min(min_clearance, probe.table_clearance_m())
        measured = sim.joint_pos()[0].numpy()
        error = np.abs(command - measured)
        error_ticks = np.where(error > error_limit, error_ticks + 1, 0)
        if np.any(error_ticks >= np.ceil(FPS * safety["tracking_error_s"])):
            raise TrackingStop(f"Tracking stop at tick {len(trace)} during {phase}")
        trace.append(
            {
                "tick": len(trace),
                "phase": phase,
                "q_before": q.tolist(),
                "command": command.tolist(),
                "applied": sim.target_of(action)[0].tolist(),
                "measured": measured.tolist(),
                "tip": sim.frame_pos(TIP)[0].tolist(),
                "bricks": {name: sim.body_state(name)[0, :3].tolist() for name in names},
            }
        )

    for stage in stages:
        for tick in range(stage.ramp + stage.dwell):
            f = min((tick + 1) / stage.ramp, 1.0)
            f = f * f * (3 - 2 * f)
            goal = (1 - f) * previous + f * stage.joints
            brick = sim.body_state(target)[0, :3].numpy()
            distance = np.linalg.norm(brick[:2] - BASKET)
            separation = np.linalg.norm(brick - sim.frame_pos(TIP)[0].numpy())
            if (
                stage.name in ("lift", "carry")
                and distance < 0.035
                and brick[2] > 0.025
                and separation < 0.027
                and probe.read()[1]
            ):
                release = {"tick": len(trace), "brick": brick.tolist(), "tool_distance_m": float(separation)}
                break
            step(stage.name, goal)
        if release:
            break
        previous = stage.joints

    release_pose = sim.joint_pos()[0].numpy().astype(float)
    for _ in range(25):
        step("open", np.r_[release_pose[:5], OPEN])
    for tick in range(75):
        f = min((tick + 1) / 42, 1.0)
        f = f * f * (3 - 2 * f)
        step("withdraw", np.r_[(1 - f) * release_pose[:5] + f * withdraw, OPEN])

    positions = np.array([record["bricks"][target] for record in trace])
    settled = positions[-FPS:]
    lift = float(positions[:, 2].max() - initial[2])
    cleared = float(np.linalg.norm(np.array(trace[-1]["tip"]) - positions[-1]))
    max_settled_motion = float(np.linalg.norm(settled - settled[-1], axis=1).max())
    tracking_errors = np.array([r["command"] for r in trace]) - np.array([r["measured"] for r in trace])
    success = bool(
        release
        and lift > 0.015
        and inside_basket(settled).all()
        and max_settled_motion < 0.001
        and cleared > 0.06
        and trace[-1]["measured"][5] > 0.35
    )
    result = {
        "target": target,
        "success": success,
        "release": release,
        "peak_lift_mm": lift * 1000,
        "final_brick_m": positions[-1].tolist(),
        "final_basket_center_distance_mm": float(np.linalg.norm(positions[-1, :2] - BASKET) * 1000),
        "final_tool_distance_mm": cleared * 1000,
        "seconds": len(trace) / FPS,
        "final_second_max_motion_mm": max_settled_motion * 1000,
        "max_tracking_error_deg": float(np.rad2deg(np.abs(tracking_errors)).max()),
    }
    if check_placement:
        result["min_table_clearance_m"] = min_clearance
        only_jaws, supported, on_floor = np.asarray(contacts).T
        release_tick = next(i for i, row in enumerate(trace) if row["phase"] == "open")
        result["placement_check"] = score_placement(
            positions,
            np.array([r["tip"] for r in trace]),
            only_jaws & (positions[:, 2] > BRICK_HALF_HEIGHT_M + LIFT_HEIGHT_M),
            supported,
            on_floor,
            [r["command"][5] for r in trace],
            0,
            0.0,
            release_tick,
        )
    return result, trace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--no-video", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    rig = tomllib.loads(SETUP.read_text())["robotd"]
    results = {}
    with tempfile.TemporaryDirectory() as tmp, ExitStack() as resources:
        scene = pickup_scene(Path(tmp), rig["joints"])
        planner = make_sim("mujoco", replace(scene, frames=(*scene.frames, "base_link")), num_envs=1)
        resources.callback(planner.close)
        ik = ArmIK(planner, rig)
        for layout in STARTS:
            with ExitStack() as trial:
                sim = make_sim("mujoco", scene, num_envs=1)
                trial.callback(sim.close)
                video = None
                if not args.no_video:
                    video = trial.enter_context(
                        imageio.get_writer(
                            args.output / f"start-{layout}.mp4",
                            fps=FPS,
                            codec="libx264",
                            macro_block_size=1,
                            output_params=["-movflags", "+faststart"],
                        )
                    )
                results[layout], trace = run(sim, ik, rig, layout, video, check_placement=True)
                (args.output / f"start-{layout}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in trace))
    (args.output / "result.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    print(json.dumps(results, indent=2))
    if not all(r["success"] and r["placement_check"]["placed"] for r in results.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
