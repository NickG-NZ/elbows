"""Measure SO-101 joint speeds during a relative move or a move to a hand-taught pose."""

import argparse
import csv
import math
import time
import tomllib
from datetime import datetime
from pathlib import Path

import numpy as np

from elbows_rt import MAX_WAYPOINTS, JointState, Node, Plan, StateSubscriber


def fresh_state(states: StateSubscriber, n_joints: int) -> JointState:
    states.latest()  # Discard telemetry queued while waiting for the operator.
    state = states.wait(1.0)
    if state is None or state.n_joints != n_joints:
        raise SystemExit("Missing or incompatible robotd state.")
    return state


def capture_target(states: StateSubscriber, rig: dict, execute: bool) -> np.ndarray:
    joints = rig["joints"]
    if fresh_state(states, len(joints)).mode != "disabled":
        raise SystemExit("Start teach mode with robotd running and torque disabled.")
    input("Hold the arm at the TARGET pose and press Enter to save it: ")
    state = fresh_state(states, len(joints))
    if state.mode != "disabled":
        raise SystemExit("Target capture requires torque disabled.")
    target = state.q_meas.copy()
    valid = (target >= rig["plan"]["q_min"]) & (target <= rig["plan"]["q_max"])
    if not valid.all():
        raise SystemExit("Target outside configured limits: " + ", ".join(np.asarray(joints)[~valid]))
    print("Saved target (deg): " + ", ".join(f"{j} {q:.1f}" for j, q in zip(joints, np.degrees(target), strict=True)))
    if execute:
        input(
            f"Hold the arm at START. In another terminal run 'robotctl --robot {rig['name']} enable'. "
            "Once it holds steady, clear the arm and press Enter to move: "
        )
    else:
        input("Hold the arm at START and press Enter to preview the move: ")
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--teach", action="store_true", help="capture a whole-arm target with torque disabled")
    mode.add_argument("--joint", help="joint name in setup.toml")
    parser.add_argument("--delta-deg", type=float, help="signed displacement in degrees")
    parser.add_argument("--speed-deg-s", type=float, help="commanded speed (default: setup speed limit)")
    parser.add_argument("--setup", type=Path, default=Path("hardware/setups/so101"))
    parser.add_argument("--execute", action="store_true", help="send the move to an enabled robot in Hold")
    args = parser.parse_args()
    with (args.setup / "setup.toml").open("rb") as config:
        rig = tomllib.load(config)["robotd"]
    joints = rig["joints"]
    if args.teach and args.delta_deg is not None:
        parser.error("--delta-deg applies only to --joint")
    if not args.teach and args.joint not in joints:
        parser.error(f"choose a joint from {', '.join(joints)}")
    if not args.teach and (args.delta_deg is None or not math.isfinite(args.delta_deg) or args.delta_deg == 0):
        parser.error("--joint requires a finite, nonzero --delta-deg")
    limit = math.degrees(rig["safety"]["max_speed_rad_s"])
    speed = limit if args.speed_deg_s is None else args.speed_deg_s
    if not 0 < speed <= limit:
        parser.error(f"provide a speed in (0, {limit:.4f}] deg/s")
    node = Node(rig["name"], "joint_speed")
    states = node.subscriber("state")
    publisher = node.publisher("plan") if args.execute else None
    target = capture_target(states, rig, args.execute) if args.teach else None
    state = fresh_state(states, len(joints))
    if args.execute and state.mode != "hold":
        raise SystemExit(f"Robot is {state.mode}. Enable it and wait for Hold before running.")
    start = state.q_cmd.copy() if state.mode == "hold" else state.q_meas.copy()
    if target is None:
        idx = joints.index(args.joint)
        end = start.copy()
        end[idx] += math.radians(args.delta_deg)
        if not rig["plan"]["q_min"][idx] <= end[idx] <= rig["plan"]["q_max"][idx]:
            parser.error("endpoint exceeds the configured joint range")
    else:
        end = target
    duration = float(np.max(np.abs(np.degrees(end - start)))) / speed
    if not 0 < duration <= 4 * (MAX_WAYPOINTS - 1):
        parser.error("move has zero displacement or exceeds the duration of one robotd plan")
    print(f"Move over {duration:.3f} s at up to {speed:.1f} deg/s:")
    report_indices = range(len(joints)) if args.teach else [joints.index(args.joint)]
    for i in report_indices:
        print(f"  {joints[i]}: {math.degrees(start[i]):.1f} to {math.degrees(end[i]):.1f} deg")
    if publisher is None:
        return

    steps = max(1, math.ceil(duration / 4))
    dt_ns = max(1, round(duration * 1e9 / steps))
    seq = state.plan_seq + 1
    plan = Plan(seq, state.stamp_ns, state.stamp_ns, dt_ns, np.linspace(start, end, steps + 1))
    log = args.setup / "recordings" / f"joint_speed_{datetime.now():%Y%m%d_%H%M%S_%f}.csv"
    log.parent.mkdir(parents=True, exist_ok=True)
    peak = np.zeros(len(joints))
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
                    peak = np.maximum(peak, np.abs(np.degrees(state.qd_meas)))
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
    for i in report_indices:
        print(f"{joints[i]} peak {peak[i]:.1f} deg/s, final measured angle {math.degrees(state.q_meas[i]):.1f} deg.")


if __name__ == "__main__":
    main()
