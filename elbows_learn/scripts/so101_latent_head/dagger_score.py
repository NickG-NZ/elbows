"""Prespecified, independently drawn reachable evaluation scenes and unassisted 30 Hz rollouts."""

import json
import sys
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import torch
from dagger_collect import correct, learner_takeover, verified
from scripted_expert import UnreachablePose
from varied_bc import load_policy
from varied_eval import rollout
from varied_pickup import execute, sample_case


def fresh(shard):
    count = 1 + shard // 4
    for i in range(2000):
        case = sample_case(1_400_000_000 + shard * 2000 + i, count)
        expert = execute(case)
        if expert["status"] == "placed":
            return {**case, "target": expert["target"], "sampled": i + 1, "expert_check": expert["check"]}
    raise RuntimeError("No reachable fresh evaluation scene in this partition")


def score(case, checkpoint, clip=False):
    torch.set_num_threads(1)
    net = load_policy(checkpoint)
    if clip:
        with imageio.get_writer(
            "rollout.mp4", fps=30, codec="libx264", macro_block_size=1, output_params=["-movflags", "+faststart"]
        ) as video:
            policy = rollout(net, case, video=video, stride=1)
    else:
        policy = rollout(net, case, stride=1)
    return {"seed": case["seed"], "count": len(case["objects"]), "policy": policy}


def matched_recovery(case):
    """Give each arm the same base-policy trajectory up to an eligible approach error."""
    torch.set_num_threads(1)
    base = load_policy("base.pt")
    prefix, state = learner_takeover(case, base)
    result = {"seed": case["seed"], "eligible": bool(state)}
    if not state:
        return result
    result.update(tick=state["tick"], xy_mm=state["xy_mm"])
    if "recorded_handoff" in case:
        ref = case["recorded_handoff"]
        result["recorded_tick_difference"] = state["tick"] - ref["tick"]
        result["recorded_gap_difference_mm"] = state["xy_mm"] - ref["xy_mm"]
        result["recorded_joint_difference_deg"] = float(np.rad2deg(np.max(np.abs(state["q"] - ref["q"]))))
    try:
        response, _ = correct(case, state)
        result["expert_placed"] = bool(verified(response))
    except UnreachablePose:
        result["expert_placed"] = False
    except RuntimeError as err:
        if "Tracking stop" not in str(err):
            raise
        result["expert_placed"] = False

    def verify_handoff(sim, tick, q, active, nxt, tracking_errors):
        if tick == len(prefix):
            np.testing.assert_allclose(q, state["q"], atol=1e-5, rtol=0)
            np.testing.assert_allclose(active, state["active"], atol=1e-5, rtol=0)
            np.testing.assert_array_equal(tracking_errors, state["errors"])
        return False

    for name in ("base", "ordinary", "correction"):
        net = base if name == "base" else load_policy(f"{name}.pt")
        policy = rollout(net, case, stride=1, expert_prefix=prefix, before_command=verify_handoff)
        policy["base_prefix_ticks"] = policy.pop("expert_prefix_ticks")
        result[name] = policy
    return result


if __name__ == "__main__":
    if sys.argv[1] == "fresh":
        result = fresh(int(sys.argv[2]))
    elif sys.argv[1] == "recovery":
        result = matched_recovery(json.loads(Path("scene.json").read_text()))
    elif sys.argv[1] in ("group", "group-video"):
        scene = json.loads(Path("scene.json").read_text())
        result = {}
        for path in sorted(Path(".").glob("*.pt")):
            result[path.stem] = score(scene, path, clip=path.stem == "correction" and sys.argv[1] == "group-video")
    else:
        raise ValueError("Unexpected evaluation mode")
    Path("result.json").write_text(json.dumps(result, allow_nan=False))
