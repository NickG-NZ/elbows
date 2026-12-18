"""Map a verified old DAgger correction or replan from a learner handoff under current physics."""

import sys
from pathlib import Path

import numpy as np
import torch
from dagger_collect import correct, learner_takeover, verified
from placement_replay import replay, save_archive
from rollout import FPS
from scripted_expert import TIP, TrackingStop, UnreachablePose, grasp_candidates
from varied_bc import load_policy
from varied_pickup import environment, reset_case


def restore_handoff(sim, rig, case, prefix):
    reset_case(sim, case)
    limit = np.deg2rad(rig["safety"]["max_tracking_error_deg"])
    errors = np.zeros(6, dtype=int)
    for command in prefix:
        sim.set_action(sim.action_of(torch.as_tensor(command[None], dtype=torch.float32)))
        sim.step()
        q = sim.joint_pos()[0].numpy().copy()
        errors = np.where(np.abs(q - command) > limit, errors + 1, 0)
        if (errors >= np.ceil(FPS * rig["safety"]["tracking_error_s"])).any():
            raise TrackingStop("Tracking stop in learner prefix")
    tip = sim.frame_pos(TIP)[0].numpy()
    brick = sim.frame_pos(case["target"])[0].numpy()
    axis = sim.frame_rot(case["target"])[0, :2, 1].numpy()
    return {
        "q": q,
        "active": prefix[-1],
        "errors": errors,
        "tool_z_mm": float(tip[2] * 1000),
        "xy_mm": float(1000 * np.linalg.norm(tip[:2] - brick[:2] - 0.011 * axis)),
        "brick_z_mm": float(brick[2] * 1000),
    }


def map_recovery(case, folder, checkpoint, dest, *, archived_handoff=False):
    sim, _, rig, _ = environment(len(case["objects"]))
    target = case["target"]
    audit = {"kind": "recovery", "method": "original_commands"}
    source = folder / "recovery.npz"
    if source.is_file():
        with np.load(source) as old:
            cmd, phase = old["command"], old["phase"]
            start = int(old["expert_start_tick"])
            recorded_prefix = cmd[:start]
        reset_case(sim, case)
        score, _ = replay(sim, rig, target, cmd, phase)
        audit["original_replay"] = score
    else:
        score = {"status": "unreproduced_stock_handoff"}
        audit["original_replay"] = score
    if score["status"] != "placed":
        if archived_handoff:
            audit["method"] = "replanned_archived_handoff"
            if not source.is_file():
                return {**audit, "status": "unreproduced_stock_handoff"}
            prefix = recorded_prefix
            try:
                take = restore_handoff(sim, rig, case, prefix)
            except TrackingStop:
                return {**audit, "status": "tracking_stop"}
            if not (
                take["q"][5] > 0.22 and 4 <= take["xy_mm"] <= 55 and take["tool_z_mm"] < 65 and take["brick_z_mm"] < 10
            ):
                return {**audit, "status": "no_eligible_handoff"}
        else:
            audit["method"] = "replanned_learner_handoff"
            prefix, handoff = learner_takeover(case, load_policy(checkpoint))
            if not handoff:
                return {**audit, "status": "no_eligible_handoff"}
        start = len(prefix)
        for grasp in grasp_candidates():
            take = restore_handoff(sim, rig, case, prefix)
            try:
                result, rows = correct(case, take, grasp=grasp)
            except (UnreachablePose, TrackingStop):
                continue
            if verified(result):
                cmd = np.asarray([*prefix, *(row["command"] for row in rows)], np.float32)
                phase = np.asarray(["learner"] * start + [row["phase"] for row in rows])
                score = {"final_brick_m": result["final_brick_m"]}
                break
        else:
            return {**audit, "status": "failed_recovery", "expert_start_tick": start}
    reset_case(sim, case)
    result, arrays = replay(sim, rig, target, cmd, phase, capture=True)
    if result["status"] != "placed":
        # A prior lift or contact loss in the learner prefix invalidates the whole-episode score.
        return {**audit, **result, "expert_start_tick": start}
    np.testing.assert_allclose(result["final_brick_m"], score["final_brick_m"], atol=1e-4, rtol=0)
    arrays["active"] = np.vstack([np.asarray(case["initial_q"], np.float32), cmd[:-1]])
    file = f"{case['seed']}-recovery.npz"
    save_archive(dest / "train" / file, arrays)
    return {**audit, **result, "file": file, "expert_start_tick": start}


def convert_extra(runs, dest, folder, checkpoint, *, retry_recovery=False):
    import json

    from remap_pickup import DAGGER, EARLY_LIFT, map_episode

    case = json.loads((folder / "case.json").read_text())
    if retry_recovery:
        path = dest / "recovery-records" / f"{case['seed']}.json"
        prev = json.loads(path.read_text())
        rec = map_recovery(case, folder, checkpoint, dest, archived_handoff=True)
        if rec["status"] == "placed":
            record = {**case, **rec, "previous_status": prev["status"]}
        else:
            record = {**prev, "archived_handoff_retry": rec["status"]}
        results = [("recovery-records", record)]
    else:
        original = folder / "ordinary.npz"
        # Pilot archives supply complete command streams; lift and paired archives supply verification anchors.
        ordinary = map_episode(runs, dest, case, original if original.exists() else None)
        results = [("alternate-records" if case["source"] == EARLY_LIFT else "records", {**case, **ordinary})]
        if case["source"] == DAGGER:
            results.append(("recovery-records", {**case, **map_recovery(case, folder, checkpoint, dest)}))
    for name, record in results:
        path = dest / name / f"{case['seed']}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(record, allow_nan=False) + "\n")
        tmp.replace(path)


if __name__ == "__main__":
    convert_extra(*(Path(s) for s in sys.argv[1:5]), retry_recovery="--retry-recovery" in sys.argv[5:])
