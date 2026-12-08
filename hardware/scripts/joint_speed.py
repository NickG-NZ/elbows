"""Measure one SO-101 joint moving from its current pose, through robotd."""

import argparse
import csv
import math
import time
import tomllib
from datetime import datetime
from pathlib import Path

import numpy as np

from elbows_rt import MAX_WAYPOINTS, Node, Plan


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--joint", required=True, help="joint name in setup.toml")
    parser.add_argument("--delta-deg", required=True, type=float, help="signed displacement in degrees")
    parser.add_argument("--speed-deg-s", type=float, help="commanded speed (default: setup speed limit)")
    parser.add_argument("--setup", type=Path, default=Path("hardware/setups/so101"))
    parser.add_argument("--execute", action="store_true", help="send the move to an enabled robot in Hold")
    args = parser.parse_args()
    with (args.setup / "setup.toml").open("rb") as config:
        rig = tomllib.load(config)["robotd"]
    joints = rig["joints"]
    if args.joint not in joints:
        parser.error(f"choose a joint from {', '.join(joints)}")
    idx = joints.index(args.joint)
    limit = math.degrees(rig["safety"]["max_speed_rad_s"])
    speed = limit if args.speed_deg_s is None else args.speed_deg_s
    if not 0 < speed <= limit or not math.isfinite(args.delta_deg) or args.delta_deg == 0:
        parser.error(f"provide a finite nonzero displacement and speed in (0, {limit:.4f}] deg/s")
    duration = abs(args.delta_deg) / speed
    if duration > 4 * (MAX_WAYPOINTS - 1):
        parser.error("requested duration exceeds one robotd plan")
    node = Node(rig["name"], "joint_speed")
    states = node.subscriber("state")
    publisher = node.publisher("plan") if args.execute else None
    state = states.wait(1.0)
    if state is None or state.n_joints != len(joints):
        raise SystemExit("Missing or incompatible robotd state.")
    if args.execute and state.mode != "hold":
        raise SystemExit(f"Robot is {state.mode}. Enable it and wait for Hold before running.")
    start = state.q_cmd.copy() if state.mode == "hold" else state.q_meas.copy()
    end = start.copy()
    end[idx] += math.radians(args.delta_deg)
    if not rig["plan"]["q_min"][idx] <= end[idx] <= rig["plan"]["q_max"][idx]:
        parser.error("endpoint exceeds the configured joint range")
    print(
        f"{args.joint}: {math.degrees(start[idx]):.1f} to {math.degrees(end[idx]):.1f} deg "
        f"at {speed:.1f} deg/s over {duration:.3f} s"
    )
    if publisher is None:
        return

    steps = max(1, math.ceil(duration / 4))
    dt_ns = max(1, round(duration * 1e9 / steps))
    seq = state.plan_seq + 1
    plan = Plan(seq, state.stamp_ns, state.stamp_ns, dt_ns, np.linspace(start, end, steps + 1))
    log = args.setup / "recordings" / f"joint_speed_{datetime.now():%Y%m%d_%H%M%S_%f}.csv"
    log.parent.mkdir(parents=True, exist_ok=True)
    peak = 0.0
    seen = False
    finish_ns = state.stamp_ns + steps * dt_ns + 500_000_000
    rejected = state.plans_rejected
    with log.open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "stamp_ns",
                "mode",
                "plan_seq",
                *[f"{j}_{key}" for key in ("cmd_rad", "meas_rad", "velocity_rad_s") for j in joints],
            ]
        )
        print(f"Recording {log}", flush=True)
        deadline = time.monotonic() + duration + 2
        try:
            publisher.publish(plan)
            while True:
                writer.writerow(
                    [state.stamp_ns, state.mode, state.plan_seq, *state.q_cmd, *state.q_meas, *state.qd_meas]
                )
                if state.plans_rejected != rejected or state.mode not in ("running", "hold"):
                    raise SystemExit(f"Run interrupted, robotd mode {state.mode}.")
                if state.plan_seq == seq:
                    seen = True
                    peak = max(peak, abs(math.degrees(state.qd_meas[idx])))
                elif seen:
                    raise SystemExit("Plan was superseded or interrupted.")
                if state.stamp_ns >= finish_ns:
                    break
                state = states.wait(0.25)
                if state is None or time.monotonic() > deadline:
                    raise SystemExit("Timed out waiting for robotd telemetry.")
        except BaseException:
            reply = node.call("hold")
            if not reply["ok"]:
                print(f"Hold request failed: {reply}")
            raise
    if not seen:
        raise SystemExit("No telemetry acknowledged the plan.")
    print(f"Peak measured speed {peak:.1f} deg/s; final measured angle {math.degrees(state.q_meas[idx]):.1f} deg.")


if __name__ == "__main__":
    main()
