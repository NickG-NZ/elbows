"""Trace the SO-101 jaws and replay a frozen arm trajectory with a tighter jaw target in simulation."""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
import torch
from dagger_collect import expert_from_start, learner_takeover
from placement import LIFT_HEIGHT_M, BrickContacts, score_placement
from rollout import BRICK_HALF_HEIGHT_M, FPS
from scripted_expert import TIP
from varied_bc import load_policy
from varied_eval import rollout
from varied_pickup import environment, reset_case

TIGHT_TARGET = -0.08  # radians, within the simulated command range


class JawProbe:
    def __init__(self, sim, target):
        self.sim = sim
        self.model = sim.model
        self.data = sim.datas[0]
        self.jaws = [self.model.geom(name).id for name in ("fixed_jaw", "moving_jaw")]
        self.brick = self.model.geom(f"{target}_brick").id
        self.motor = self.model.actuator("gripper").id

    def read(self):
        m, d = self.model, self.data
        normal = np.zeros(2)
        wrench = np.empty(6)
        for i, pair in enumerate(d.contact.geom[: d.ncon]):
            if self.brick not in pair:
                continue
            other = pair[1] if pair[0] == self.brick else pair[0]
            if other in self.jaws:
                mujoco.mj_contactForce(m, d, i, wrench)
                normal[self.jaws.index(other)] += max(0, wrench[0])
        # Query each mesh from the opposite side. Measuring the global minimum would include the hinge.
        rot = self.sim.frame_rot(TIP)[0].numpy().astype(float)
        axis = rot[:, 0].copy()
        axis /= np.linalg.norm(axis)
        tip = self.sim.frame_pos(TIP)[0].numpy()
        origin = tip - 0.001 * rot[:, 2]
        rays = [
            mujoco.mj_rayMesh(m, d, jaw, origin - 0.12 * direction, direction)
            for jaw, direction in zip(self.jaws, (axis, -axis), strict=True)
        ]
        aperture = 1000 * (sum(rays) - 0.24) if min(rays) >= 0 else None
        return normal.tolist(), aperture, float(d.actuator_force[self.motor])


def replay(case, commands, tighten_from=None):
    sim, _, rig, _ = environment(len(case["objects"]))
    reset_case(sim, case)
    target = case["target"]
    contacts = BrickContacts(sim, target)
    probe = JawProbe(sim, target)
    last = sim.joint_pos()[0].numpy().copy()
    cap = rig["safety"]["max_speed_rad_s"] / FPS
    error_ticks = np.zeros(6, int)
    stop = None
    rows = []
    for i, recorded in enumerate(commands):
        command = np.array(recorded, copy=True)
        if tighten_from is not None and i >= tighten_from:
            command[5] = np.clip(min(command[5], TIGHT_TARGET), last[5] - cap, last[5] + cap)
        sim.set_action(sim.action_of(torch.as_tensor(command[None], dtype=torch.float32)))
        sim.step()
        measured = sim.joint_pos()[0].numpy()
        normal, aperture, torque = probe.read()
        block = sim.frame_pos(target)[0].numpy()
        tip = sim.frame_pos(TIP)[0].numpy()
        axis = sim.frame_rot(target)[0, :2, 1].numpy()
        xy = np.linalg.norm(tip[:2] - block[:2] - 0.011 * axis)
        rows.append(
            {
                "command_rad": float(command[5]),
                "measured_rad": float(measured[5]),
                "gap_mm": aperture,
                "normal_N": normal,
                "motor_Nm": torque,
                "target_xyz": block.tolist(),
                "tip_xyz": tip.tolist(),
                "pinch_error_xy_mm": float(1000 * xy),
                "contacts": contacts.read(),
            }
        )
        last = command
        error = np.abs(command - measured) > np.deg2rad(rig["safety"]["max_tracking_error_deg"])
        error_ticks = np.where(error, error_ticks + 1, 0)
        if error_ticks.max() >= np.ceil(FPS * rig["safety"]["tracking_error_s"]):
            stop = i
            break
    only_jaws, supported, floor = np.asarray([r["contacts"] for r in rows]).T
    block = np.asarray([r["target_xyz"] for r in rows])
    tip = np.asarray([r["tip_xyz"] for r in rows])
    airborne = only_jaws & (block[:, 2] > BRICK_HALF_HEIGHT_M + LIFT_HEIGHT_M)
    score = score_placement(block, tip, airborne, supported, floor, [r["command_rad"] for r in rows], 0, 0.0, 0)
    score.update(placed=bool(score["placed"] and stop is None), tracking_stop=stop)
    return {"score": score, "rows": rows}


def compare(case, correction, base=None):
    torch.set_num_threads(1)
    prefix = ()
    if base:
        prefix, handoff = learner_takeover(case, load_policy(base))
        if not handoff:
            raise ValueError("Missing matched handoff")
    commands = []

    def record(sim, tick, q, active, nxt, error_ticks):
        commands.append(nxt.copy())
        return False

    live = rollout(load_policy(correction), case, stride=1, expert_prefix=prefix, before_command=record)
    nominal = replay(case, commands)
    if any(nominal["score"][k] != live[k] for k in nominal["score"]):
        raise ValueError(f"Command replay differs from live rollout on {case['seed']}")
    if base:
        # Retention test. Preserve the entire approach and the initial established grasp.
        lift = nominal["score"]["first_airborne_tick"]
        trigger = None if lift is None else lift + 3
    else:
        # Diagnostic uses simulator truth to request closure as the learner first gets near the target.
        trigger = next(
            (
                i + 1
                for i, r in enumerate(nominal["rows"])
                if i >= 90 and r["pinch_error_xy_mm"] <= 30 and r["tip_xyz"][2] <= 0.030 and r["target_xyz"][2] <= 0.010
            ),
            None,
        )
    tight = replay(case, commands, trigger) if trigger is not None else None
    out = {"seed": case["seed"], "nominal": nominal, "trigger": trigger, "tight": tight}
    if base:
        # An earlier squeeze gives the servo time to respond before the object goes airborne.
        contact_tick = next(
            (i + 1 for i, row in enumerate(nominal["rows"]) if i >= len(prefix) and min(row["normal_N"]) > 0.001),
            None,
        )
        out["contact_trigger"] = contact_tick
        out["tight_on_contact"] = replay(case, commands, contact_tick) if contact_tick is not None else None
    else:
        result, expert = expert_from_start(case)
        ref = replay(case, [r["command"] for r in expert])
        if ref["score"]["placed"] != result["placement_check"]["placed"]:
            raise ValueError("Expert replay differs")
        out["expert"] = ref
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", type=Path)
    parser.add_argument("correction", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--base", type=Path, help="Reproduce the base-policy prefix for a matched recovery")
    args = parser.parse_args()
    report = compare(json.loads(args.case.read_text()), args.correction, args.base)
    args.output.write_text(json.dumps(report, allow_nan=False))
