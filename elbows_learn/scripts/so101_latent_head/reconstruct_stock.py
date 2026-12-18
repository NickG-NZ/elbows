"""Run inside the archived stock-jaw code checkout to reproduce partial lift and DAgger command streams."""

import json
import sys
from pathlib import Path

import numpy as np


def save_if_matched(folder, role, prefix, rows, expected):
    cmd = np.asarray([*prefix, *(row["command"] for row in rows)], np.float32)
    phase = np.asarray(["learner"] * len(prefix) + [row["phase"] for row in rows])
    with np.load(expected) as old:
        if "ticks" in old:
            from varied_bc import HISTORY, HORIZONS

            ticks = old["ticks"]
            if (role == "recovery" and ticks[0] != len(prefix)) or ticks[-1] != len(cmd) - 1:
                return False
            q = np.asarray([r["q_before"] for r in rows], np.float32)
            obs = ticks - len(prefix)
            future = np.minimum(ticks[:, None] + HORIZONS, len(cmd) - 1)
            active = cmd[np.maximum(ticks[:, None] + HISTORY - 1, 0)]
            matches = (
                np.allclose(q[obs], old["robot"][:, -1, :6], atol=1e-4, rtol=0)
                and np.allclose(active, old["robot"][:, :, 6:], atol=1e-4, rtol=0)
                and np.allclose(cmd[future] - q[obs, None], old["delta"], atol=1e-4, rtol=0)
            )
        else:
            matches = np.allclose(cmd[: len(old["command"])], old["command"], atol=1e-4, rtol=0)
    if matches:
        np.savez(folder / (role + ".npz"), command=cmd, phase=phase, expert_start_tick=len(prefix))
    return matches


def main():
    folder = Path(sys.argv[1])
    case = json.loads((folder / "case.json").read_text())
    from scripted_expert import run

    if case["source"].endswith("/expert-v1"):
        import tempfile
        import tomllib
        from dataclasses import replace

        from rollout import pickup_scene
        from scripted_expert import SETUP, ArmIK

        from elbows_sim import make_sim

        with tempfile.TemporaryDirectory() as tmp:
            rig = tomllib.loads(SETUP.read_text())["robotd"]
            scene = pickup_scene(Path(tmp), rig["joints"])
            sim = make_sim("mujoco", scene, num_envs=1)
            planner = make_sim("mujoco", replace(scene, frames=(*scene.frames, "base_link")), num_envs=1)
            try:
                _, rows = run(
                    sim,
                    ArmIK(planner, rig),
                    rig,
                    case["layout"],
                    initial_q=case["initial_q"],
                    brick_jitter_xy=case["brick_jitter_xy"],
                )
                save_if_matched(folder, "ordinary", [], rows, folder / "source.npz")
            finally:
                sim.close()
                planner.close()
        return
    from varied_pickup import environment

    if "brick_jitter_xy" in case:
        sim, ik, rig, _ = environment(3)
        _, rows = run(
            sim,
            ik,
            rig,
            case["layout"],
            initial_q=case["initial_q"],
            brick_jitter_xy=case["brick_jitter_xy"],
            check_placement=True,
        )
        save_if_matched(folder, "ordinary", [], rows, folder / "source.npz")
        return
    from dagger_collect import correct, expert_from_start, learner_takeover
    from varied_bc import load_policy

    _, rows = expert_from_start(case)
    save_if_matched(folder, "ordinary", [], rows, folder / "source-ordinary.npz")
    net = load_policy(sys.argv[2])
    prefix, handoff = learner_takeover(case, net)
    if handoff:
        try:
            _, rows = correct(case, handoff)
        except (ValueError, RuntimeError) as error:
            if "Waypoint" not in str(error) and "Tracking stop" not in str(error):
                raise
            return
        save_if_matched(folder, "recovery", prefix, rows, folder / "source-correction.npz")


if __name__ == "__main__":
    main()
