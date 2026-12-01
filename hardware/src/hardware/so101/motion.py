"""Run a pre-programmed joint motion on the SO-101: preview it in the sim, then run it on the arm.

    uv run so101-move --setup hardware/setups/so101 --preview   # sim video, starting from the arm's pose
    uv run so101-move --setup hardware/setups/so101             # on the arm
    uv run so101-move --setup hardware/setups/so101 --motion my_motion.toml

A motion is a TOML file of joint waypoints in sim degrees (see motions/demo.toml). Both runs follow the same
trajectory: a slow approach from wherever the arm is to the first waypoint, the waypoints, and a return to
the starting pose, each segment with a smooth (cosine) start and stop and stretched to stay under
--max-speed. Targets outside the calibrated ranges (less --margin) are refused before anything moves.

On the arm, safeguards: first a hold check (every servo holds its position with goals streaming for 0.4 s;
a servo that drifts is chasing a stale internal target, as after a calibration, and needs a power cycle);
every goal is set to the servo's current position before torque goes on; each
servo's speed (Goal_Speed) and torque (Torque_Limit) are capped; if a joint lags its target by more than
--abort-error for 0.3 s (a collision, or too little torque), or on Ctrl-C, the arm holds where it is. At the
end it holds until you release torque, so support it then.
"""

from __future__ import annotations

import argparse
import math
import time
import tomllib
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .. import feetech
from ..calibration import Calibration
from ..feetech import TICKS_PER_REV, FeetechBus
from ..setup import Setup
from .calibrate import KIND, VERSION, Arm, find_port, wrap

MOTIONS = Path(__file__).parent / "motions"
CONTROL_HZ = 50
ABORT_AFTER_S = 0.3
HOLD_CHECK_S, HOLD_CHECK_DEG = 0.4, 3.0


@dataclass
class Segment:
    start: np.ndarray  # deg, per joint
    end: np.ndarray
    duration: float  # s, moving
    hold: float  # s, at `end`


class Trajectory:
    """Joint targets (deg) over time through a list of segments, each with a cosine speed profile."""

    def __init__(self, joints: list[str], segments: list[Segment]):
        self.joints, self.segments = joints, segments
        self.duration = sum(s.duration + s.hold for s in segments)

    def __call__(self, t: float) -> np.ndarray:
        for s in self.segments:
            if t < s.duration:
                return s.start + (s.end - s.start) * (1 - math.cos(math.pi * t / s.duration)) / 2
            t -= s.duration
            if t < s.hold:
                return s.end.copy()
            t -= s.hold
        return self.segments[-1].end.copy()

    def peak_speed(self) -> np.ndarray:
        """Each joint's highest speed (deg/s): pi/2 * distance / duration for a cosine profile."""
        return np.max([np.abs(s.end - s.start) * math.pi / 2 / s.duration for s in self.segments], axis=0)


def load_motion(path: Path, joints: list[str]) -> list[tuple[np.ndarray | None, float, float]]:
    """Waypoints as (target deg per joint, or None for 'unchanged'; move time; hold time)."""
    with path.open("rb") as f:
        doc = tomllib.load(f)
    default_hold = float(doc.get("hold", 0.5))
    out = []
    for k, wp in enumerate(doc.get("waypoint", [])):
        unknown = set(wp.get("q", {})) - set(joints)
        if unknown:
            raise SystemExit(f"{path}: waypoint {k + 1} names unknown joints {sorted(unknown)}; joints are {joints}")
        target = np.array([wp["q"].get(j, np.nan) for j in joints], dtype=float)
        out.append((target, float(wp.get("t", 3.0)), float(wp.get("hold", default_hold))))
    if not out:
        raise SystemExit(f"{path}: no [[waypoint]]")
    return out


def build(
    joints: list[str],
    start: np.ndarray,
    waypoints: list[tuple[np.ndarray, float, float]],
    max_speed: float,
    end: np.ndarray | None = None,
) -> Trajectory:
    """start -> waypoints -> end (default: start), joints a waypoint leaves out (NaN) keeping their previous
    target, every segment stretched so no joint exceeds `max_speed` deg/s."""
    q = start.astype(float)
    legs = []
    for target, t, hold in waypoints:
        reached = np.where(np.isnan(target), q, target)
        legs.append((q, reached, t, hold))
        q = reached
    legs.append((q, (start if end is None else end).astype(float), 0.0, 0.5))
    segments = []
    for a, b, t, hold in legs:
        needed = float(np.max(np.abs(b - a))) * math.pi / 2 / max_speed
        segments.append(Segment(a, b, max(t, needed, 0.5), hold))
    return Trajectory(joints, segments)


class Mapping:
    """Sim degrees <-> servo ticks for one calibration (`joint_ranges`, see calibrate.py)."""

    def __init__(self, cal: Calibration, margin_deg: float):
        d = cal.data
        self.joints: list[str] = d["joints"]
        self.ids: list[int] = d["ids"]
        self.sim_center = np.array(d["sim_center"])
        self.direction = np.array(d["direction"])
        lo_t, hi_t = np.array(d["min"]), np.array(d["max"])
        m = round(margin_deg * TICKS_PER_REV / 360)
        self.tick_lo, self.tick_hi = lo_t + m, hi_t - m  # where goals are clamped
        a = self.to_deg(self.tick_lo, wrapped=False)
        b = self.to_deg(self.tick_hi, wrapped=False)
        self.deg_lo, self.deg_hi = np.minimum(a, b), np.maximum(a, b)  # allowed targets, sim degrees

    def to_ticks(self, q_deg: np.ndarray) -> np.ndarray:
        t = self.sim_center + self.direction * np.round(q_deg * TICKS_PER_REV / 360).astype(int)
        return np.clip(t, self.tick_lo, self.tick_hi)

    def to_deg(self, ticks: np.ndarray, wrapped: bool = True) -> np.ndarray:
        d = np.asarray(ticks) - self.sim_center
        if wrapped:
            d = np.array([wrap(int(x)) for x in d])
        return self.direction * d * 360.0 / TICKS_PER_REV

    def violations(self, traj: Trajectory) -> list[str]:
        out = []
        for k, s in enumerate(traj.segments):
            for j, q in enumerate(s.end):
                if not self.deg_lo[j] <= q <= self.deg_hi[j]:
                    out.append(
                        f"segment {k + 1}: {self.joints[j]} {q:+.1f} deg is outside "
                        f"{self.deg_lo[j]:+.1f} .. {self.deg_hi[j]:+.1f} (calibrated range less the margin)"
                    )
        return out


# --- preview in the sim ---------------------------------------------------------------------------


def preview(traj: Trajectory, out: Path) -> dict:
    """Run the trajectory through the sim's physics (SO-101 position servos, gravity, contacts) and write a
    video. Returns each joint's worst tracking error and how many control steps had contacts."""
    import imageio.v2 as imageio
    import mujoco
    import torch
    from elbows_sim.backends.mujoco_cpu import MujocoSim
    from elbows_sim.core.spec import SceneSpec
    from elbows_sim.formats import urdf_joints
    from elbows_sim.robots import so101_robot
    from elbows_sim.scenes import ARM_TABLETOP

    robot = so101_robot()
    names = tuple(j.name for j in urdf_joints(robot.urdf))
    if set(names) != set(traj.joints):
        raise SystemExit(f"sim joints {names} != calibrated joints {traj.joints}")
    order = [traj.joints.index(n) for n in names]  # sim order -> trajectory index
    scene = SceneSpec("so101_move", {"mjcf": ARM_TABLETOP}, names, physics_dt=0.005, decimation=4, robot=robot)
    sim = MujocoSim(scene, num_envs=1)
    ids = torch.zeros(1, dtype=torch.long)
    q0 = torch.tensor(np.radians(traj(0.0)[order]), dtype=torch.float32)[None]
    sim.set_joint_state(ids, q0, torch.zeros_like(q0))

    renderer = mujoco.Renderer(sim.model, height=480, width=640)
    dt = sim.control_dt
    worst = np.zeros(len(names))
    self_contact_steps = scene_contact_steps = 0
    frames = []
    out.parent.mkdir(parents=True, exist_ok=True)
    for k in range(int(traj.duration / dt) + 1):
        target = np.radians(traj(k * dt)[order])
        sim.set_action(sim.action_of(torch.tensor(target, dtype=torch.float32)[None]))
        sim.step()
        q = sim.joint_pos()[0].numpy()
        worst = np.maximum(worst, np.degrees(np.abs(q - np.radians(traj((k + 1) * dt)[order]))))
        c = sim.robot_contacts()[0]
        self_contact_steps += int(c[0] > 0)
        scene_contact_steps += int(c[1] > 0)
        if k % 2 == 0:  # 25 fps
            renderer.update_scene(sim.datas[0], camera="front")
            frames.append(renderer.render().copy())
    renderer.close()
    sim.close()
    imageio.mimsave(out, frames, fps=CONTROL_HZ / 2)
    return {
        "worst_error_deg": dict(zip(names, worst.round(1).tolist(), strict=True)),
        "self_contact_steps": self_contact_steps,
        "scene_contact_steps": scene_contact_steps,
    }


# --- run on the arm ---------------------------------------------------------------------------------


def _arm_servos(arm: Arm, speed_cap_deg: float, torque_limit: int) -> np.ndarray:
    """Goal = present, speed and torque caps, torque on. Returns the present positions."""
    bus, present = arm.bus, np.array(arm.positions())
    speed = round(speed_cap_deg * TICKS_PER_REV / 360)
    for i, p in zip(arm.ids, present, strict=True):
        bus.write(i, feetech.GOAL_POSITION, int(p) % TICKS_PER_REV)  # before torque: no jump
        bus.write(i, feetech.GOAL_SPEED, speed)
        bus.write(i, feetech.ACCELERATION, 0)
        bus.write(i, feetech.TORQUE_LIMIT, torque_limit)
    for i in arm.ids:
        bus.write(i, feetech.TORQUE_ENABLE, 1)
    return present


def hold_check(
    arm: Arm,
    speed_cap_deg: float,
    torque_limit: int,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> dict[str, float]:
    """Hold every servo at its present position for HOLD_CHECK_S, re-sending the goals as a run does, then
    turn torque off. Returns how far (deg) each joint drifted; it stops early once any drifts too far."""
    start = _arm_servos(arm, speed_cap_deg, torque_limit)
    goals = {i: int(p) % TICKS_PER_REV for i, p in zip(arm.ids, start, strict=True)}
    drift = np.zeros(len(arm.ids))
    t0 = clock()
    try:
        while clock() - t0 < HOLD_CHECK_S and drift.max() <= HOLD_CHECK_DEG:
            arm.bus.sync_write(feetech.GOAL_POSITION, goals)
            drift = np.maximum(drift, np.abs(np.array(arm.positions()) - start) * 360 / TICKS_PER_REV)
            sleep(1 / CONTROL_HZ)
    finally:
        release(arm)
    return dict(zip(arm.names, drift.round(1).tolist(), strict=True))


def run(
    arm: Arm,
    mapping: Mapping,
    traj: Trajectory,
    speed_cap_deg: float,
    torque_limit: int,
    abort_deg: float,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> dict:
    """Stream the trajectory to the servos at CONTROL_HZ. Leaves torque on, holding the last goal (or, after
    an abort, where the arm stopped); the caller releases it."""
    bus, ids = arm.bus, mapping.ids
    _arm_servos(arm, speed_cap_deg, torque_limit)

    worst = np.zeros(len(ids))
    lagging_since: float | None = None
    status = "done"
    t0 = clock()
    try:
        while (t := clock() - t0) <= traj.duration:
            goal = mapping.to_ticks(traj(t))
            bus.sync_write(feetech.GOAL_POSITION, {i: int(g) % TICKS_PER_REV for i, g in zip(ids, goal, strict=True)})
            present = np.array(arm.positions())
            err = np.abs(mapping.to_deg(present) - mapping.to_deg(goal))
            worst = np.maximum(worst, err)
            if (err > abort_deg).any():
                lagging_since = t if lagging_since is None else lagging_since
                if t - lagging_since >= ABORT_AFTER_S:
                    j = int(np.argmax(err))
                    status = f"aborted at {t:.1f} s: {mapping.joints[j]} {err[j]:.0f} deg behind its target"
                    break
            else:
                lagging_since = None
            sleep(max(0.0, t0 + (math.floor(t * CONTROL_HZ) + 1) / CONTROL_HZ - clock()))
    except KeyboardInterrupt:
        status = "stopped (Ctrl-C)"
    if status != "done":  # hold where the arm is
        present = np.array(arm.positions())
        bus.sync_write(feetech.GOAL_POSITION, {i: int(p) % TICKS_PER_REV for i, p in zip(ids, present, strict=True)})
    return {"status": status, "worst_error_deg": dict(zip(mapping.joints, worst.round(1).tolist(), strict=True))}


def release(arm: Arm) -> None:
    for i in arm.ids:
        arm.bus.write(i, feetech.TORQUE_ENABLE, 0)


# --- command line -------------------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--setup", required=True, type=Path, help="setup directory, e.g. hardware/setups/so101")
    p.add_argument("--device", default="motor_bus", help="Feetech bus's table in setup.toml (default: motor_bus)")
    p.add_argument("--motion", type=Path, default=MOTIONS / "demo.toml", help="waypoint file (default: demo)")
    p.add_argument("--preview", action="store_true", help="run it in the sim and write a video instead")
    p.add_argument("--out", type=Path, default=Path("hardware/outputs/so101_move.mp4"), help="preview video")
    p.add_argument("--max-speed", type=float, default=30.0, help="deg/s, per joint (default 30)")
    p.add_argument("--margin", type=float, default=5.0, help="deg kept clear of each calibrated end (default 5)")
    p.add_argument("--torque-limit", type=int, default=600, help="servo torque cap, 0.1 %% units (default 600)")
    p.add_argument("--abort-error", type=float, default=15.0, help="deg of lag that stops the run (default 15)")
    args = p.parse_args(argv)

    setup = Setup.load(args.setup)
    device = setup.device(args.device)
    cal = Calibration.load(setup.calibration_path(args.device), KIND, VERSION)
    mapping = Mapping(cal, args.margin)
    joints = mapping.joints

    port = None
    try:
        port = find_port(device["usb_serial"])
    except SystemExit:
        if not args.preview:
            raise
    arm = Arm(FeetechBus.open(port), dict(zip(joints, mapping.ids, strict=True))) if port else None
    try:
        if arm:
            arm.check_connected()
            start = mapping.to_deg(np.array(arm.positions()))
            print("Arm now at (deg): " + ", ".join(f"{j} {q:+.1f}" for j, q in zip(joints, start, strict=True)))
        else:
            start = np.nan_to_num(load_motion(args.motion, joints)[0][0])
            print("Arm not connected: the preview starts at the first waypoint.")
        # Return to where the arm started, or as near as the margin allows (a resting arm may sit on a stop).
        home = np.clip(start, mapping.deg_lo, mapping.deg_hi)
        traj = build(joints, start, load_motion(args.motion, joints), args.max_speed, end=home)
        if bad := mapping.violations(traj):
            raise SystemExit("Refusing, targets out of range:\n  " + "\n  ".join(bad))
        speeds = ", ".join(f"{j} {v:.0f}" for j, v in zip(joints, traj.peak_speed(), strict=True))
        print(f"{args.motion.name}: {len(traj.segments)} segments, {traj.duration:.0f} s; peak deg/s: {speeds}")

        if args.preview:
            if arm:
                arm.bus.close()
                arm = None
            report = preview(traj, args.out)
            print(f"Video: {args.out}")
            print("Worst tracking error (deg): " + ", ".join(f"{j} {e}" for j, e in report["worst_error_deg"].items()))
            for kind in ("self", "scene"):
                n = report[f"{kind}_contact_steps"]
                print(f"{kind}-contacts: " + (f"in {n} steps, check the video" if n else "none"))
            return

        print(f"Torque limit {args.torque_limit / 10:.0f} %, speed cap {args.max_speed:.0f} deg/s per joint.")
        if input("Clear the arm's path, then type 'go' to run it: ").strip().lower() != "go":
            print("Not run.")
            return
        drift = hold_check(arm, args.max_speed * 1.5, args.torque_limit)
        if bad := {j: d for j, d in drift.items() if d > HOLD_CHECK_DEG}:
            raise SystemExit(
                "Hold check failed, torque off: "
                + ", ".join(f"{j} drifted {d:.0f} deg" for j, d in bad.items())
                + ". The servo is chasing a stale internal target, not its goal (seen after calibrating).\n"
                "Power-cycle the servos (unplug their 12 V supply for a few seconds) and try again."
            )
        print("Hold check passed (" + ", ".join(f"{j} {d:.1f}" for j, d in drift.items()) + " deg).")
        report = run(arm, mapping, traj, args.max_speed * 1.5, args.torque_limit, args.abort_error)
        print(report["status"].capitalize() + ".")
        print("Worst tracking error (deg): " + ", ".join(f"{j} {e}" for j, e in report["worst_error_deg"].items()))
        try:
            input("Holding. Support the arm, then press Enter to release torque: ")
        except (KeyboardInterrupt, EOFError):
            pass
        release(arm)
        print("Torque off.")
    finally:
        if arm:
            arm.bus.close()
