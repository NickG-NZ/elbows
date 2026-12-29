"""Measure whether the SO-101 can move from a pull cord to the descending rail."""

import argparse
import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from carry import HZ, SUBSTEPS
from cord_scene import CORD, LINKS, OPEN, SILL, scene
from elbows_sim.core.sim import Sim

RATE = HZ * SUBSTEPS
DAMPING = 6.0
FAST_DAMPING = 4.2
TRIGGER = 0.23
Trace = dict[str, np.ndarray]
Control = Callable[[Sim, torch.Tensor, float, float], torch.Tensor]


@dataclass(frozen=True)
class Trial:
    damping: float = DAMPING
    mass: float = 0.087
    stiffness: float = 5.6
    cord: float = CORD
    wait: int = 24
    pull: int = 42
    brake: float | None = None


def interpolate(start: torch.Tensor | list[float], segments: list[tuple[int, list[float]]]) -> torch.Tensor:
    """Interpolate each joint segment in control ticks and radians."""
    q = torch.tensor(start) if isinstance(start, list) else start
    parts = []
    for ticks, p in segments:
        u = torch.arange(1, ticks + 1)[:, None] / ticks
        goal = torch.tensor(p)
        parts.append(q + (goal - q) * u.square() * (3 - 2 * u))
        q = goal
    return torch.cat(parts)


def nominal(trial: Trial | None = None) -> torch.Tensor:
    """Approach with open jaws, straddle the string above its knob, pull and withdraw."""
    trial = trial or Trial()
    start = [0, -1.05338, 0.09704, 0.95634, -1.57, 0.39]
    reach = [0, -0.49107, -0.20779, 0.69885, -1.57, 0.39]
    clear = [0, -1.15683, 0.9373, 0.68954, -1.57, 0.31]
    return interpolate(
        start,
        [
            (trial.wait, start),
            (56, reach),
            (27, [*reach[:5], 0.026]),
            (trial.pull, [0, -0.8669, 0.61206, 0.25484, -1.57, 0.026]),
            (29, [0, -0.91703, 1.08518, -0.16815, -1.57, 0.026]),
            (18, [*clear[:5], 0.026]),
            (17, clear),
            (250 + 24 - trial.wait + 42 - trial.pull, clear),
        ],
    )


def catch(start: torch.Tensor) -> torch.Tensor:
    """Pan clear of the released string, reach under the rail, yield, lower and withdraw."""

    def brace(lift, elbow, wrist):
        return [0.20, lift, elbow, wrist, -1.57, 0.026]

    low = brace(0.29, 0.835, -0.805)
    clear = [0, -1.15683, 0.9373, 0.68954, -1.57, 0.31]
    return interpolate(
        start,
        [
            (10, brace(-0.26, 0.65, -0.22)),
            (14, brace(-0.57514, 0.84807, 0.04707)),
            (14, brace(-0.15058, 0.79753, -0.32694)),
            (19, brace(-0.15058, 0.79753, -0.32694)),
            (23, brace(-0.02226, 0.83963, -0.49736)),
            (30, brace(0.13282, 0.85222, -0.66503)),
            (28, low),
            (14, brace(0.322, 0.835, -0.837)),
            (32, brace(-0.34, 1.41, -0.51)),
            (44, clear),
            (25, clear),
        ],
    )


def apply_catch(ref: torch.Tensor, tick: int) -> None:
    """Replace the rest of the reference with the teacher response within this horizon."""
    response = catch(ref[tick - 1])
    n = min(len(response), len(ref) - tick)
    ref[tick : tick + n] = response[:n]


def reader(sim):
    m, d = sim.model, sim.datas[0]
    bar = m.geom("bar").id
    sill = m.geom("sill").id
    table = m.geom("table").id
    knob = m.geom("knob").id
    rope = {m.geom(f"string{i}").id for i in range(LINKS)}
    jaws = {m.geom(name).id for name in ("fixed_jaw", "moving_jaw")}
    rail = m.body("rail").id
    hand = m.body("gripper_frame_link").id
    dof = m.jnt_dofadr[m.joint("down").id]
    fixtures = {0, rail, *(m.body(f"link{i}").id for i in range(LINKS))}
    robot = {i for i, b in enumerate(m.geom_bodyid) if b not in fixtures}

    def read():
        held = set()
        cord = impact = under = rail_contact = table_hit = False
        for idx, (a, b) in enumerate(d.contact.geom[: d.ncon]):
            table_hit |= (a == table and b in robot) or (b == table and a in robot)
            if a == bar or b == bar:
                other = b if a == bar else a
                rail_contact |= other in robot
                normal_z = d.contact[idx].frame[2] * (1 if a == bar else -1)
                under |= other in jaws and normal_z < -0.5
            if b in jaws:
                a, b = b, a
            if a in jaws:
                if b == knob:
                    held.add(a)
                cord |= b in rope
            impact |= {a, b} == {bar, sill}
        return {
            "height": d.xpos[rail, 2],
            "speed": d.qvel[dof],
            "knob": d.geom_xpos[knob].copy(),
            "hand": d.xpos[hand].copy(),
            "both": len(held) == 2,
            "held": bool(held),
            "cord": cord,
            "table_hit": table_hit,
            "under": under,
            "rail_contact": rail_contact,
            "load": sim.robot_contact_force()[0].item() if rail_contact else 0.0,
            "impact": impact,
        }

    return read


def simulate(
    *,
    delay: int | None = None,
    damping: float = DAMPING,
    parked: bool = False,
    capture: Callable[[int, Sim], None] | None = None,
) -> tuple[Trace, int | None]:
    """Drive the stock joint servos at 50 Hz. A delay of None disables intervention."""
    return run(Trial(damping=damping), delay=delay, parked=parked, capture=capture)


def run(
    trial: Trial,
    *,
    control: Control | None = None,
    delay: int | None = None,
    parked: bool = False,
    capture: Callable[[int, Sim], None] | None = None,
) -> tuple[Trace, int | None]:
    """The soft-close damper engages past the spring centre, at 112 mm of travel."""
    if control is not None and (delay is not None or parked):
        raise ValueError("Choose just one controller")
    if delay is not None and delay < 0:
        raise ValueError("Delay must be non-negative")
    ref = nominal(trial)
    sim = scene(trial.damping, mass=trial.mass, stiffness=trial.stiffness, cord=trial.cord)
    try:
        ids = torch.tensor([0])
        sim.reset(ids)
        sim.set_joint_state(ids, ref[:1], ref[:1] * 0)
        read = reader(sim)
        joint = sim.model.joint("down")
        pos, dof = joint.qposadr[0], joint.dofadr[0]
        state = sim.datas[0]
        rows = []
        trigger = None
        for t in range(len(ref)):
            if control is None and trigger is None and t and rows[-1]["speed"] > TRIGGER:
                trigger = t
            if delay is not None and trigger is not None and t == trigger + delay:
                apply_catch(ref, t)
            command = ref[0 if parked else t]
            if control is not None:
                command = control(sim, command, state.qpos[pos], state.qvel[dof])
            sim.set_action(sim.action_of(command[None]))
            for _ in range(SUBSTEPS):
                if trial.brake is not None:
                    sim.model.dof_damping[dof] = trial.brake if state.qpos[pos] >= 0.112 else trial.damping
                sim.step()
                rows.append(read())
                if capture is not None:
                    capture(len(rows), sim)
        data = {key: np.array([row[key] for row in rows]) for key in rows[0]}
        if not all(np.isfinite(series).all() for series in data.values()):
            raise RuntimeError("Non-finite shutter trajectory")
        return data, trigger
    finally:
        sim.close()


def report(data: Trace, trigger: int | None, delay: int | None = None):
    """Record the first underside contact separately from braking and landing quality."""

    def seconds(i):
        return (int(i) + 1) / RATE

    def when(index):
        return seconds(index[0]) if index.size else None

    impacts = np.flatnonzero(data["impact"])
    end = impacts[0] if impacts.size else len(data["speed"])
    catches = np.flatnonzero(data["under"][:end])
    pulling = np.flatnonzero(data["held"][:end])
    gap = data["height"] - SILL
    speed = data["speed"]
    response = trigger + delay if trigger is not None and delay is not None else None
    result = {
        "pull_s": when(pulling),
        "release_s": seconds(pulling[-1]) if pulling.size else None,
        "trigger_s": trigger / HZ if trigger is not None else None,
        "response_s": response / HZ if response is not None and response * SUBSTEPS < len(speed) else None,
        "peak_mps": speed.max(),
        "rail_touch_s": when(np.flatnonzero(data["rail_contact"])),
        "catch_s": when(catches),
        "sill_s": when(impacts),
        "sill_mps": speed[end - 1] if 0 < end < len(speed) else None,
        "final_gap_m": max(0.0, gap[-1]),
        "peak_contact_n": data["load"].max(),
        "travel_m": OPEN - data["height"][-1],
    }
    if catches.size:
        i = catches[0]
        result.update(
            catch_gap_m=gap[i],
            catch_mps=speed[i - 1],
            rebound_m=np.max(gap[i:end] - np.minimum.accumulate(gap[i:end])),
            cord_recontact=bool((data["cord"][i:] | data["held"][i:]).any()),
        )
    return result


def experiment(out: Path, capture=None):
    out.mkdir(exist_ok=True, parents=True)
    results = {}
    for key, damping, delays in [("main", DAMPING, (0, 1, 2, 4, 6, 7, 8)), ("fast", FAST_DAMPING, (0, 1, 2))]:
        trials = {}
        for delay in (None, *delays):
            name = "nominal" if delay is None else f"catch_{delay}"
            filmed = key == "main" and delay in (None, 0)
            draw = capture(name) if filmed and capture else None
            data, trigger = simulate(delay=delay, damping=damping, capture=draw)
            if filmed:
                np.savez_compressed(out / f"{name}.npz", **data)
            trials[name] = report(data, trigger, delay)
        results[key] = {"damping_ns_per_m": damping, "trials": trials}
        print(key, json.dumps(trials["catch_0"]), flush=True)
    (out / "summary.json").write_text(json.dumps(results, indent=2) + "\n")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--video", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.video:
        from cord_video import render_pair

        render_pair(args.out, experiment, len(nominal()) * SUBSTEPS)
    else:
        experiment(args.out)


if __name__ == "__main__":
    main()
