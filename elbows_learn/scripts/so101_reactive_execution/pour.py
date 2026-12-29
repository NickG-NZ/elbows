"""SO-101 pour with a tilt-triggered ice release. SI internally, mL in the trace.

One-way coupling. Simulated joint feedback drives a rigidly attached pitcher.
A reduced-order fluid model accounts for retention, airborne water, receiver
capacity and cube immersion. Neither contents nor pitcher load the wrist.
"""

import argparse
import json
import math
import xml.etree.ElementTree as ET
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from carry import HZ, PARAMETERS, SUBSTEPS, CarryPolicy
from nominal_scene import camera, load_tabletop, tabletop

RATE = HZ * SUBSTEPS
DT = 1 / RATE
G = 9.81
ML = 1e6
RADIUS = 0.030
HEIGHT = 0.092
START = 200 / ML
GLASS = np.array([0.398, 0.073, 0.005])
R = 0.026
AREA = math.pi * R**2
DEPTH = 0.076
CAPACITY = DEPTH * AREA
SIDE = 0.031
ICE_RATIO = 0.917
RELEASE = math.radians(66)
LIP = np.array([-0.0195, RADIUS, HEIGHT / 2])
JET_Y = 0.122
JET_DOWN = 0.12
CUBE = np.array([0, 0.014, 0.074])
UPRIGHT = -math.pi / 2


def rx(theta):
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


# The SO-101 tool frame points along the jaws and has a small fixed cant.
TOOL = np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]]) @ rx(-0.0486)
OFFSET = np.array([0.065, -0.0079, 0])


def world():
    root = tabletop()
    camera(root.find("worldbody"), (0.788, -0.237, 0.222), (0.365, 0.023, 0.141), 38)
    return load_tabletop(ET.ElementTree(root), "pour")


def plan() -> torch.Tensor:
    """Time-indexed wrist reference, with the other five joints held steady."""
    t = np.arange(0, 9.5, 1 / HZ)
    u = np.clip((t - 0.55) / 1.35, 0, 1)
    # Hermite lead-in meets the steady pour at 8.5 degrees per second.
    a = 37 * u**2 * (3 - 2 * u) + 1.35 * 8.5 * u**2 * (u - 1)
    a += np.clip((t - 1.90) * 8.5, 0, 34.8)
    v = np.clip((t - 6.26) / 1.65, 0, 1)
    a *= 1 - v**2 * (3 - 2 * v)
    q = torch.tensor([0, -0.50311, 0.64466, -0.14155, UPRIGHT, 0.15]).repeat(len(t), 1)
    q[:, 4] += torch.tensor(np.radians(a))
    return q


PoseTrace = tuple[np.ndarray, np.ndarray, np.ndarray]


def motion(reference: torch.Tensor) -> PoseTrace:
    """Sample the measured tool pose at every 2.5 ms physics step."""
    sim = world()
    try:
        ids = torch.tensor([0])
        sim.reset(ids)
        sim.set_joint_state(ids, reference[:1], torch.zeros_like(reference[:1]))
        servo = CarryPolicy(torch.zeros(1, PARAMETERS), reference[:1], torch.zeros(1))
        d = sim.datas[0]
        idx = sim.model.body("gripper_frame_link").id
        joint = []
        origins = []
        frames = []
        for target in reference:
            sim.set_action(sim.action_of(servo.servo(target[None], sim.joint_pos())))
            for _ in range(SUBSTEPS):
                sim.step()
                frame = d.xmat[idx].reshape(3, 3) @ TOOL
                frames.append(frame)
                origins.append(d.xpos[idx] + frame @ OFFSET)
                joint.append(sim.joint_pos()[0].numpy())
        return np.stack(joint), np.stack(origins), np.stack(frames)
    finally:
        sim.close()


# Integrate vertical columns of the cylindrical jug cut by the horizontal
# plane through its lowest rim point. Weight each strip by its chord length.
_Y = np.linspace(-RADIUS, RADIUS, 257)
_STRIP = 2 * np.sqrt(RADIUS**2 - _Y**2)
_STRIP *= math.pi * RADIUS**2 / _STRIP.sum()


def retained(angle: float) -> float:
    return float(_STRIP @ np.maximum(HEIGHT - (RADIUS - _Y) * math.tan(angle), 0))


def immersion(water: float, bottom: float) -> float:
    """Submerged depth of a vertical cube, including the rise it causes."""
    rise = (water - AREA * bottom) / (AREA - SIDE**2)
    return max(0.0, min(rise, SIDE, DEPTH - bottom))


@dataclass
class Jet:
    launch: int
    start: np.ndarray
    volume: float

    def position(self, step):
        t = (step - self.launch) * DT
        return self.start + np.array([0, JET_Y * t, -JET_DOWN * t - 0.5 * G * t * t])


def rollout(poses: PoseTrace, ice: bool = True, release: float = RELEASE) -> dict[str, np.ndarray]:
    """Use the same outlet for both pours. Ice starts in a separate pocket at the lip."""
    joint, origin, frame = poses
    source = START
    water = spilled = 0.0
    airborne = deque()
    bottom = None
    displaced = 0.0
    velocity = 0.0
    rows = []
    for i, (o, f) in enumerate(zip(origin, frame, strict=True)):
        tilt = math.atan2(f[1, 2], f[2, 2])
        lip = o + f @ LIP
        out = max(0.0, source - retained(tilt)) * (1 - math.exp(-DT / 0.09))
        if out > 0:
            # Reject misaligned streams separately from overflow at the receiving rim.
            fall = lip[2] - GLASS[2] - DEPTH
            flight = (math.sqrt(JET_DOWN**2 + 2 * G * fall) - JET_DOWN) / G
            if math.hypot(lip[0] - GLASS[0], lip[1] + JET_Y * flight - GLASS[1]) > R:
                raise ValueError("Stream misses rim")
            source -= out
            airborne.append(Jet(i, lip, out))
        while airborne:
            p = airborne[0].position(i)
            if p[2] > GLASS[2] + (water + displaced) / AREA:
                break
            if math.hypot(*(p[:2] - GLASS[:2])) > R:
                raise ValueError("Stream misses glass")
            water += airborne.popleft().volume
        cube = o + f @ CUBE
        if ice and bottom is None and tilt >= release:
            xy = cube[:2].copy()
            if np.linalg.norm(np.abs(xy - GLASS[:2]) + SIDE / 2) > R:
                raise ValueError("Ice misses glass")
            bottom = cube[2] - GLASS[2] - SIDE / 2
        displaced = 0.0
        if bottom is not None:
            # Vertical ballistic entry, then buoyancy and quadratic drag.
            fraction = immersion(water, bottom) / SIDE
            velocity += DT * (
                G * (fraction / ICE_RATIO - 1) - fraction * (68 * velocity * abs(velocity) + 10 * velocity)
            )
            bottom += velocity * DT
            if bottom < 0:
                bottom, velocity = 0.0, 0.0
            cube = np.array([*xy, bottom + SIDE / 2 + GLASS[2]])
            displaced = immersion(water, bottom) * SIDE**2
        excess = max(0, water + displaced - CAPACITY)
        water -= excess
        spilled += excess
        rows.append(
            {
                "angle_deg": math.degrees(tilt),
                "pitcher_ml": source * ML,
                "glass_ml": water * ML,
                "air_ml": sum(j.volume for j in airborne) * ML,
                "spill_ml": spilled * ML,
                "ice_ml": displaced * ML,
                "free_ml": max(0, CAPACITY - water - displaced) * ML,
                "lip": lip,
                "cube": cube,
                "released": bottom is not None,
                "flow_ml_s": out * RATE * ML,
            }
        )
    return {key: np.array([row[key] for row in rows]) for key in rows[0]} | {
        "joints": joint,
        "origin": origin,
        "frame": frame,
    }


def first(mask):
    events = np.flatnonzero(mask)
    return int(events[0]) if events.size else None


def response(reference: torch.Tensor, contact: int, delay_ticks: int) -> tuple[torch.Tensor, int]:
    """Replay the identical prefix, then roll back at the first eligible controller tick."""
    if delay_ticks < 0:
        raise ValueError("Cannot command before observing the contact")
    command = min(len(reference), math.ceil((contact + 1) / SUBSTEPS) + delay_ticks)
    q = reference.clone()
    q[command:, 4] = (q[command - 1, 4] - 0.045 * torch.arange(1, len(q) - command + 1)).clamp(min=UPRIGHT)
    return q, command


def report(data: dict[str, np.ndarray]) -> dict[str, float | None]:
    def time(mask):
        i = first(mask)
        return None if i is None else (i + 1) * DT

    return {
        "release_s": time(data["released"]),
        "water_contact_s": time(data["ice_ml"] > 0),
        "overflow_s": time(data["spill_ml"] > 0),
        "peak_displacement_ml": data["ice_ml"].max(),
        "final_displacement_ml": data["ice_ml"][-1],
        "poured_ml": START * ML - data["pitcher_ml"][-1],
        "retained_ml": data["glass_ml"][-1],
        "free_ml": data["free_ml"][-1],
        "spill_ml": data["spill_ml"][-1],
        "peak_roll_deg": data["angle_deg"].max(),
    }


def experiment():
    q = plan()
    poses = motion(q)
    plain = rollout(poses, ice=False)
    dropped = rollout(poses)
    contact = first(dropped["ice_ml"] > 0)
    if contact is None:
        raise RuntimeError("Ice never reached the water")
    traces = {"plain": plain, "ice": dropped}
    results = {name: report(data) for name, data in traces.items()}
    results["capacity_ml"] = CAPACITY * ML
    results["rollback"] = []
    for ticks in (0, 5, 6, 7, 8, 10, 15, 20):
        q_back, command = response(q, contact, ticks)
        data = rollout(motion(q_back))
        step = command * SUBSTEPS
        results["rollback"].append(
            {
                "delay_ticks": ticks,
                "command_s": command / HZ,
                "after_entry_ms": (step - contact - 1) * DT * 1000,
                "air_at_command_ml": data["air_ml"][step - 1],
                **report(data),
            }
        )
        if ticks == 5:
            traces["rollback"] = data
            results["filmed_command_s"] = command / HZ
    return traces, results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--video", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.out.mkdir(exist_ok=True, parents=True)
    traces, results = experiment()
    for name, data in traces.items():
        np.savez_compressed(args.out / f"{name}.npz", **data)
    (args.out / "summary.json").write_text(json.dumps(results, indent=2) + "\n")
    for case in results["rollback"]:
        print(f"{case['after_entry_ms']:.0f} ms after immersion, {case['spill_ml']:.2f} mL spilled", flush=True)
    if args.video:
        from pour_view import video

        video(args.out / "ice-pour.mp4", traces, results["filmed_command_s"])


if __name__ == "__main__":
    main()
