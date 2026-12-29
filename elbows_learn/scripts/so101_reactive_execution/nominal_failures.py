"""Run matched nominal SO-101 plans without a reactive controller."""

import argparse
import json
import math
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
from carry import HZ, PARAMETERS, SUBSTEPS, CarryPolicy
from elbows_sim.core.sim import Sim
from nominal_scene import TARGET, TASKS, make_world
from torch import Tensor

LEVEL_NAMES = {"umbrellas": "lean_deg", "shutter": "damping_ns_per_m", "grasp": "mass_kg"}
LEVELS = {"umbrellas": (0, 14), "shutter": (16, 0.3), "grasp": (0.020, 0.100)}


RATE = HZ * SUBSTEPS
VIAL_GRIP = 0.174
TIGHT_GRIP = 0.150


def plan(task: str, grip: float = VIAL_GRIP) -> Tensor:
    """Joint targets for the loaded SO-101. No scene state, event times or disturbance parameters."""
    if task not in TASKS:
        raise ValueError(task)
    if task == "umbrellas":
        reach = [0, -1.25905, 1.02718, 0.23188, -1.57, 0.55]
        ready = [0, -0.50311, 0.64466, -0.14154, -1.57, 0.55]
        grip = 0.06
        grasp = [*ready[:5], grip]
        lift = [0, -0.39194, -0.0178, 0.40974, -1.57, grip]
        clear = [0.52, -0.49901, -0.01624, 0.51524, -1.57, grip]
        poses = [(25, reach), (55, ready), (10, ready), (22, grasp), (15, grasp), (50, lift), (80, clear), (40, clear)]
    elif task == "shutter":
        reach = [0, -0.3993, -0.13693, 0.75623, -1.57, 0.04]
        poses = [
            (35, reach),
            (28, [0, -0.53872, 0.2728, 0.40592, -1.57, 0.04]),
            (36, [0, -0.57381, 0.58085, 0.21297, -1.57, 0.04]),
            (36, [0, -0.50131, 0.8088, -0.00749, -1.57, 0.04]),
            (36, [0, -0.29265, 0.94311, -0.27046, -1.57, 0.04]),
            (30, [0, -0.03963, 0.95349, -0.45386, -1.57, 0.04]),
            (18, [0, 0.05051, 0.90168, -0.4122, -1.57, 0.04]),
            (28, [0, -0.29265, 0.94311, -0.27046, -1.57, 0.04]),
            (40, [0, -0.90149, 0.91442, 0.38707, -1.57, 0.04]),
        ]
    else:
        reach = [0, -0.86238, 1.29624, 0.01614, -1.57, 0.55]
        ready = [0, -0.12623, 0.82396, -0.24773, -1.57, 0.55]
        hold = [*ready[:5], grip]
        lift = [0, -0.47488, 0.5499, 0.14498, -1.57, grip]
        over = [0.76, *lift[1:]]
        down = [0.76, -0.21514, 0.86157, -0.29643, -1.57, grip]
        released = [*down[:5], 0.55]
        withdraw = [0.76, -1.0116, 1.12573, 0.28587, -1.57, 0.55]
        poses = [
            (20, reach),
            (50, ready),
            (10, ready),
            (24, hold),
            (12, hold),
            (47, lift),
            (103, over),
            (98, down),
            (10, down),
            (24, released),
            (19, released),
            (40, withdraw),
            (30, withdraw),
        ]
    # Each segment specifies a duration in ticks and a six-joint endpoint in radians.
    q = torch.tensor(poses[0][1])
    parts = []
    for ticks, p in poses:
        u = torch.arange(1, ticks + 1)[:, None] / ticks
        goal = torch.tensor(p)
        parts.append(q + (goal - q) * u.square() * (3 - 2 * u))
        q = goal
    return torch.cat(parts)


def contact_trace(sim, task: str) -> Callable[[], dict]:
    """Use actual collision pairs at the physics rate, including the step before an impact."""
    m, d = sim.model, sim.datas[0]
    body = m.body({"shutter": "panel", "umbrellas": "neighbor", "grasp": "item"}[task]).id
    item = body if task == "shutter" else m.body("item").id
    jaw_ids = {m.geom(name).id for name in ("fixed_jaw", "moving_jaw")}
    table = m.geom("table").id
    sill = m.geom("sill").id if task == "shutter" else -1
    dof = m.jnt_dofadr[m.body_jntadr[body]]
    bodies = m.geom_bodyid

    def read():
        points = d.contact.geom[: d.ncon]
        touching = set()
        neighbors = set()
        for a, b in points:
            if bodies[a] == item:
                touching.add(b)
            if bodies[b] == item:
                touching.add(a)
            if bodies[a] == body:
                neighbors.add(b)
            if bodies[b] == body:
                neighbors.add(a)
        sample = {
            "height": d.xpos[item, 2],
            "both": jaw_ids <= touching,
            "jaw": bool(jaw_ids & touching),
            "table": table in touching,
        }
        if task == "shutter":
            sample.update(speed=d.qvel[dof], impact=sill in touching, arm_contact=any(bodies[g] != 0 for g in touching))
        else:
            sample["tilt"] = math.degrees(math.acos(np.clip(d.xmat[body, 8], -1, 1)))
            if task == "umbrellas":
                sample["supported"] = any(bodies[g] == item for g in neighbors)
                sample["arm_hit"] = any(bodies[g] not in (0, item) for g in neighbors)
            else:
                sample["distance"] = np.linalg.norm(d.xpos[body, :2] - TARGET)
                sample["speed"] = np.linalg.norm(d.qvel[dof : dof + 3])
                sample["force"] = sim.robot_contact_force()[0].item()
        return sample

    return read


def simulate(
    task: str,
    level: float,
    *,
    parked: bool = False,
    grip: float = VIAL_GRIP,
    capture: Callable[[int, Sim], None] | None = None,
) -> dict[str, np.ndarray]:
    """Track the same 50 Hz plan in both variants. Nothing acts on the props after reset."""
    q = plan(task, grip)
    sim = make_world(task, level)
    try:
        ids = torch.arange(1)
        sim.reset(ids)
        sim.set_joint_state(ids, q[:1], torch.zeros_like(q[:1]))
        tracker = CarryPolicy(torch.zeros(1, PARAMETERS), q[:1], torch.zeros(1))
        read = contact_trace(sim, task)
        samples = []
        for target in q:
            reference = q[:1] if parked else target[None]
            command = tracker.servo(reference, sim.joint_pos())
            sim.set_action(sim.action_of(command))
            for _ in range(SUBSTEPS):
                sim.step()
                samples.append(read())
                if capture is not None:
                    capture(len(samples), sim)
        trace = {key: np.array([row[key] for row in samples]) for key in samples[0]}
        if not all(np.isfinite(v).all() for v in trace.values()):
            raise RuntimeError("Non-finite physical state")
        return trace
    finally:
        sim.close()


def first(mask: np.ndarray) -> int:
    """Index of the first true sample, or one past the trace if absent."""
    return int(mask.argmax()) if mask.any() else len(mask)


def seconds(idx: int, n: int) -> float | None:
    return (idx + 1) / RATE if idx < n else None


def report(task: str, data: dict[str, np.ndarray]) -> dict:
    """Measure outcomes independently of the reference and any video timing."""
    height = data["height"]
    n = len(height)
    if task == "umbrellas":
        tilt = data["tilt"]
        contact = np.flatnonzero(data["supported"])
        return {
            "initial_deg": tilt[RATE - 1],
            "final_deg": tilt[-1],
            "peak_deg": tilt.max(),
            "support_at_rest": bool(data["supported"][RATE - 1]),
            "last_support_s": seconds(contact[-1], n) if len(contact) else None,
            "lift_s": seconds(first((height > 0.03) & data["both"]), n),
            "crossed_20_s": seconds(first(tilt > 20), n),
            "crossed_45_s": seconds(first(tilt > 45), n),
            "direct_arm_hit": bool(data["arm_hit"].any()),
            "lift_m": height.max(),
            "extracted": bool((height[-RATE // 2 :] > 0.05).all() and data["both"][-RATE // 2 :].all()),
        }
    if task == "shutter":
        impact = first(data["impact"])
        touch = first(data["arm_contact"])
        last = np.flatnonzero(data["arm_contact"][:impact])
        return {
            "travel_m": height[0] - height[-1],
            "first_touch_s": seconds(touch, n),
            "impact_s": seconds(impact, n),
            "free_run_s": (impact - last[-1] - 1) / RATE if len(last) and impact < n else None,
            "impact_mps": data["speed"][impact - 1] if 0 < impact < n else None,
            "peak_mps": data["speed"][:impact].max(initial=0),
        }
    lift = first((height > 0.03) & data["both"] & ~data["table"])
    # Ignore chatter on the pad during closure. Once a lift is confirmed,
    # check both jaws all the way from the preceding liftoff to touchdown.
    before = np.flatnonzero(data["table"][:lift])
    off = before[-1] + 1 if len(before) else 0
    t = np.arange(n)
    land = first((t > lift) & data["table"])
    lost = first((t >= off) & (t < land) & ~data["jaw"]) if lift < n else n
    return {
        "lift_m": height.max(),
        "lift_s": seconds(lift, n),
        "lost_s": seconds(lost, n),
        "release_height_m": height[lost] if lost < n else None,
        "landing_s": seconds(land, n),
        "impact_mps": data["speed"][land - 1] if land < n else None,
        "supported": bool(land < n and data["both"][off : land + 1].all()),
        "final_deg": data["tilt"][-1],
        "target_error_m": data["distance"][-1],
        "peak_robot_contact_n": data["force"].max(),
        "peak_carry_contact_n": data["force"][lift:land].max() if lift < land else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--task", choices=TASKS)
    parser.add_argument("--video", action="store_true", help="Render side-by-side playback and the combined reel")
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.out.mkdir(parents=True, exist_ok=True)
    movies = []
    results = {}
    for task in (args.task,) if args.task else TASKS:
        levels = LEVELS[task]
        results[task] = {}
        if args.video:
            from nominal_video import render_pair

            path = args.out / f"{task}.mp4"
            traces = render_pair(path, task, levels, simulate, report, len(plan(task)) * SUBSTEPS)
            movies.append(path)
        else:
            traces = [simulate(task, level) for level in levels]
        for level, label, trace in zip(levels, ("control", "challenge"), traces, strict=True):
            parked = simulate(task, level, parked=True)
            results[task][label] = {
                LEVEL_NAMES[task]: level,
                "moving": report(task, trace),
                "parked": report(task, parked),
            }
            np.savez_compressed(args.out / f"{task}-{label}.npz", **trace)
        if task == "grasp":
            results[task]["grip_rad"] = VIAL_GRIP
            tighter = simulate(task, levels[1], grip=TIGHT_GRIP)
            results[task]["tighter"] = {"grip_rad": TIGHT_GRIP, "mass_kg": levels[1], **report(task, tighter)}
        print(task, json.dumps(results[task]), flush=True)
    (args.out / f"{args.task or 'summary'}.json").write_text(json.dumps(results, indent=2) + "\n")
    if len(movies) > 1:
        from nominal_video import combine

        combine(movies, args.out / "nominal-failures.mp4")


if __name__ == "__main__":
    main()
