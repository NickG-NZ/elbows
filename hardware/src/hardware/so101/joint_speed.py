"""Measure SO-101 joint speeds during a relative move or a move to a hand-taught pose."""

import argparse
import math
import select
import shutil
import subprocess
import time
import tomllib
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

import numpy as np

from elbows_rt import MAX_WAYPOINTS, JointState, Node, Plan, StateSubscriber


@contextmanager
def record_move(setup: Path):
    """Wait for robotlog's subscriptions and MCAP writer before publishing a plan."""
    binary = Path(__file__).resolve().parents[4] / "elbows_rt/target/release/robotlog"
    executable = binary if binary.is_file() else shutil.which("robotlog")
    if not executable:
        raise SystemExit("Build robotlog with cargo build --release --manifest-path elbows_rt/Cargo.toml -p robotlog")
    with subprocess.Popen(
        [executable, "--setup", setup], stdout=subprocess.PIPE, text=True, start_new_session=True
    ) as recorder:
        try:
            if not select.select([recorder.stdout], [], [], 10)[0]:
                raise SystemExit("Timed out waiting for robotlog. Check robotd and rebuild robotlog.")
            ready = recorder.stdout.readline().rstrip()
            if not ready.startswith("robotlog: recording "):
                raise SystemExit("robotlog failed to start recording")
            print(ready, flush=True)
            yield recorder
        finally:
            if recorder.poll() is None:
                recorder.terminate()
            code = recorder.wait()
        if code:
            raise SystemExit(f"robotlog exited with status {code}. Check its recording diagnostics.")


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


def ramped_waypoints(start: np.ndarray, end: np.ndarray, speed: float, ramp_seconds: float) -> tuple[np.ndarray, int]:
    """Sample a shared trapezoidal velocity profile. Angles are radians, speed is rad/s."""
    travel = float(np.max(np.abs(end.astype(float) - start)))
    cruise_time = travel / speed  # time the move would take at constant full speed
    if not 0 < cruise_time <= 4 * (MAX_WAYPOINTS - 1):
        raise ValueError("move has zero displacement or exceeds the duration of one robotd plan")
    # Even on long moves, reserve at least four waypoint intervals for each ramp.
    intervals = MAX_WAYPOINTS - 1
    full_speed_ramp = max(ramp_seconds, 4 * cruise_time / (intervals - 4))
    rise = min(full_speed_ramp, math.sqrt(cruise_time * full_speed_ramp))
    flat = max(0.0, cruise_time - full_speed_ramp)
    duration = 2 * rise + flat
    if not duration <= np.iinfo(np.uint32).max * 1e-9 * intervals:
        raise ValueError("ramped move exceeds the duration of one robotd plan")
    dt_ns = max(1, math.ceil(duration * 1e9 / intervals))

    # Integrate the first half of the velocity profile, then mirror it to brake.
    t = np.linspace(0, duration, intervals + 1)
    half = np.minimum(t, duration - t)
    area = np.minimum(half, rise) ** 2 / (2 * rise) + np.maximum(half - rise, 0)
    progress = area / (rise + flat)
    progress = np.where(t <= duration / 2, progress, 1 - progress)
    waypoints = start + progress[:, None] * (end.astype(float) - start)
    return waypoints.astype(np.float32), dt_ns


def minimum_jerk_waypoints(
    joints: list[str],
    start: np.ndarray,
    end: np.ndarray,
    seconds: float,
    speed: float,
    plan_limits: dict,
    fit_duration: bool,
) -> tuple[np.ndarray, np.ndarray, int]:
    """For fitted moves, add 15% to the feasible duration and recompute the servo inverse."""
    from hardware.so101.plan_minimum_jerk import so101_feedforward

    intervals = MAX_WAYPOINTS - 1
    max_dt = 2**32 - 1
    lower = np.minimum(start, plan_limits["q_min"])
    upper = np.maximum(start, plan_limits["q_max"])

    def candidate(dt_ns: int):
        path = so101_feedforward(joints, start, end, intervals * dt_ns * 1e-9, MAX_WAYPOINTS)
        commands = path.command.astype(np.float32)
        peak = np.max(np.abs(np.diff(commands.astype(float), axis=0))) / (dt_ns * 1e-9)
        issue = ""
        if not np.all((commands >= lower) & (commands <= upper)):
            issue = "feedforward command exceeds joint position limits"
        elif peak > speed:
            issue = f"feedforward requires {math.degrees(peak):.1f} deg/s"
        return (commands, path.position.astype(np.float32), dt_ns), issue

    high = max(1, math.ceil(seconds * 1e9 / intervals))
    result, issue = candidate(high)
    if not fit_duration:
        if issue:
            raise ValueError(f"{issue}; increase the move duration or use --fit-duration")
        return result

    low = high
    while issue:
        low = high
        if high == max_dt:
            raise ValueError(f"no feasible move found within one robotd plan: {issue}")
        high = min(2 * high, max_dt)
        _, issue = candidate(high)
    while (high - low) * intervals > 1_000_000:
        mid = (high + low) // 2
        _, issue = candidate(mid)
        if issue:
            low = mid
        else:
            high = mid

    buffered_dt = math.ceil(high * 1.15)
    if buffered_dt > max_dt:
        raise ValueError("move with 15% time buffer exceeds the duration of one robotd plan")
    result, issue = candidate(buffered_dt)
    if issue:
        raise ValueError(f"buffered trajectory: {issue}")
    return result


def simulate(
    joints: list[str],
    waypoints: np.ndarray,
    dt_ns: int,
    safety: dict,
    video: Path,
    state_targets: np.ndarray | None = None,
) -> None:
    """Replay robotd's piecewise-linear interpolation, then hold the target for 0.5 s."""
    import imageio.v2 as imageio
    import torch
    from elbows_sim.backends.mujoco_cpu import MujocoSim
    from elbows_sim.core.spec import SceneSpec
    from elbows_sim.robots import so101_robot
    from elbows_sim.scenes import ARM_TABLETOP

    robot = so101_robot(actuators="actuators_robotd.toml")
    robot = replace(
        robot, actuators={j: replace(a, max_speed=safety["max_speed_rad_s"]) for j, a in robot.actuators.items()}
    )
    scene = SceneSpec(
        "speed_test",
        {"mjcf": ARM_TABLETOP},
        tuple(joints),
        cameras=("front",),
        robot=robot,
        decimation=1,
    )
    sim = MujocoSim(scene, num_envs=1)
    env = torch.tensor([0])
    samples = torch.from_numpy(waypoints)
    references = samples if state_targets is None else torch.from_numpy(state_targets)
    q0 = references[:1]
    dt = dt_ns * 1e-9
    duration = (len(samples) - 1) * dt
    longest_lag = lag = 0.0
    try:
        sim.set_joint_state(env, q0, torch.zeros_like(q0))
        contacts = (sim.robot_contacts()[0] > 0).int()
        worst = torch.zeros_like(q0)
        video.parent.mkdir(parents=True, exist_ok=True)
        with imageio.get_writer(video, fps=25) as writer:
            for step in range(math.ceil((duration + 0.5) / sim.control_dt)):
                if step % round(1 / (25 * sim.control_dt)) == 0:
                    writer.append_data(sim.render("front", env, width=640, height=480)[0].numpy())
                pos = min(step * sim.control_dt / dt, len(samples) - 1)
                left = min(int(pos), len(samples) - 2)
                target = torch.lerp(samples[left], samples[left + 1], pos - left)[None]
                sim.set_action(sim.action_of(target))
                sim.step()
                reference = torch.lerp(references[left], references[left + 1], pos - left)[None]
                error = (sim.joint_pos() - reference).abs()
                worst = torch.maximum(worst, error)
                lag = lag + sim.control_dt if error.max().rad2deg() > safety["max_tracking_error_deg"] else 0.0
                longest_lag = max(longest_lag, lag)
                contacts += (sim.robot_contacts()[0] > 0).int()
        print(f"Simulated contact samples: self {contacts[0]}, table {contacts[1]}.")
        print(
            "Peak simulated tracking error (deg): "
            + ", ".join(f"{j} {v:.1f}" for j, v in zip(joints, worst[0].rad2deg(), strict=True))
        )
        print(
            f"Longest continuous tracking error above {safety['max_tracking_error_deg']:g} deg: "
            f"{longest_lag:.3f} s (fault threshold {safety['tracking_error_s']:g} s)."
        )
        print(f"Simulation video: {video}")
    finally:
        sim.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--teach", action="store_true", help="capture a pose and fit a one-second minimum-jerk move")
    mode.add_argument("--joint", help="joint name in setup.toml")
    parser.add_argument("--delta-deg", type=float, help="signed displacement in degrees")
    parser.add_argument("--speed-deg-s", type=float, help="commanded speed (default: setup speed limit)")
    profile = parser.add_mutually_exclusive_group()
    profile.add_argument(
        "--minimum-jerk-seconds",
        type=float,
        help="move duration in seconds. Feedforward assumes a second-order servo response",
    )
    profile.add_argument(
        "--ramp-seconds",
        type=float,
        help="use a ramp with this acceleration time (single-joint default: 0.5 s)",
    )
    parser.add_argument(
        "--fit-duration",
        action="store_true",
        help="fit the move to speed and position limits, then add a 15%% time buffer",
    )
    parser.add_argument(
        "--setup",
        type=Path,
        default=Path("hardware/setups/so101"),
        help="SO-101 setup directory (default: %(default)s)",
    )
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--sim", action="store_true", help="run the move in tabletop physics and save a video")
    parser.add_argument("--video", type=Path, default=Path("hardware/outputs/joint_speed_sim.mp4"))
    action.add_argument("--execute", action="store_true", help="send the move to an enabled robot in Hold")
    args = parser.parse_args()
    if args.teach and args.minimum_jerk_seconds is None and args.ramp_seconds is None:
        args.minimum_jerk_seconds = 1.0
        args.fit_duration = True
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
    if args.ramp_seconds is not None and not 0 < args.ramp_seconds < math.inf:
        parser.error("--ramp-seconds must be finite and positive")
    if args.fit_duration and args.minimum_jerk_seconds is None:
        parser.error("--fit-duration requires --minimum-jerk-seconds")
    if (
        args.minimum_jerk_seconds is not None
        and not 0 < args.minimum_jerk_seconds <= (MAX_WAYPOINTS - 1) * (2**32 - 1) * 1e-9
    ):
        parser.error("minimum-jerk duration must be positive and fit one plan")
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
    state_targets = None
    try:
        if args.minimum_jerk_seconds is None:
            waypoints, dt_ns = ramped_waypoints(start, end, math.radians(speed), args.ramp_seconds or 0.5)
        else:
            waypoints, state_targets, dt_ns = minimum_jerk_waypoints(
                joints,
                start,
                end,
                args.minimum_jerk_seconds,
                math.radians(speed),
                rig["plan"],
                args.fit_duration,
            )
    except ValueError as error:
        parser.error(str(error))
    duration = (len(waypoints) - 1) * dt_ns * 1e-9
    peak_speed = np.max(np.abs(np.diff(waypoints, axis=0))) / (dt_ns * 1e-9)
    print(f"Move over {duration:.3f} s, peak command {math.degrees(peak_speed):.1f} deg/s:")
    report_indices = range(len(joints)) if args.teach else [joints.index(args.joint)]
    for i in report_indices:
        print(f"  {joints[i]}: {math.degrees(start[i]):.1f} to {math.degrees(end[i]):.1f} deg")
    if args.sim:
        simulate(joints, waypoints, dt_ns, rig["safety"], args.video, state_targets)
    if publisher is None:
        return

    with record_move(args.setup) as recorder:
        latest = fresh_state(states, len(joints))
        if latest.mode != "hold" or latest.plan_seq != state.plan_seq or not np.array_equal(latest.q_cmd, start):
            raise SystemExit("Starting hold changed during preparation. Capture the move again.")
        state = latest
        seq = state.plan_seq + 1
        plan = Plan(seq, state.stamp_ns, state.stamp_ns, dt_ns, waypoints, state_targets=state_targets)
        peak = np.zeros(len(joints))
        seen = False
        finish_ns = state.stamp_ns + (len(waypoints) - 1) * dt_ns + 500_000_000
        rejected = state.plans_rejected
        deadline = time.monotonic() + duration + 2
        try:
            publisher.publish(plan)
            while True:
                if recorder.poll() is not None:
                    raise SystemExit("robotlog stopped during the move.")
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
            if state is None or state.mode in ("running", "hold"):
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
