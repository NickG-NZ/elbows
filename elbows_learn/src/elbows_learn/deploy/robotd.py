"""Run a trained policy on a robot through robotd: robot state in, plans out. Needs the robotd bindings
(`uv sync --extra robot`) and robotd enabled (`robotctl --robot so101 enable`, or `--enable`).

    uv sync --extra robot                                              # build first, then run without syncing
    uv run --no-sync elbows-deploy runs/so101_pose_ppo-mujoco-s0 --goal 0 -45 20 40 0 10 --dry-run
    uv run --no-sync elbows-deploy runs/so101_pose_ppo-mujoco-s0 --goal 0 -45 20 40 0 10 --duration 10
    uv run --no-sync elbows-deploy runs/so101_pose_ppo-mujoco-s0 --random --remote tcp/10.0.0.5:7447

Before it enables robotd or sends a plan, it shows robotd's mode, the robot's pose and the goal, and waits for
Enter (`--yes` skips this), so nothing moves unexpectedly, e.g. after a long build.

The goal is the task's (see its controller's `goal_help`); `--random` picks one as training did. Ctrl-C (or
`--duration`) puts robotd in Hold.

The runner waits on robotd's state topic and acts on the first new state at least one control period (the policy's
rate) after the last one it acted on, so the state it uses is always fresh. For each it gets joint targets from the
SO-101 pose adapter (positions and velocities from robotd's state estimator), keeps them within `--max-step` of robotd's commanded pose
(q_cmd) so robotd's jump check and speed limit stay satisfied, and publishes a plan. The plan starts at the
state's stamp from q_cmd (robotd's target then), reaches the targets one control step later and holds them for
`--hold-steps` more, so a late plan is still valid; a plan starting in the future would be replaced before
robotd got past its first waypoint. Past its end robotd holds, so a stalled policy leaves the robot still.

Joints are matched by name between the task and robotd (`describe`); robot joints the task doesn't drive are
held at their commanded position.

At the end it prints the latency from a measured state to the command it led to, split into the state's age when
read, the policy's compute time, and the wait until robotd applied the plan (the first state robotd published
following it). `--latency-log FILE` also writes them per plan (CSV, ns). robotd and this process stamp with the
same CLOCK_MONOTONIC, so this works on the robot's host, not from another machine.
"""

from __future__ import annotations

import argparse
import csv
import math
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from elbows_rt import JointState, Node, Plan, StateSubscriber

from .controller import JointObservation, limit_step
from .so101_pose import So101PoseController, load_so101_pose

# robotd's hold check after `enable` refuses plans for 0.4 s.
SETTLE_S = 0.5
# robotd publishes state every cycle; none this long means it isn't running.
STATE_TIMEOUT_S = 0.5


@dataclass
class RunOptions:
    robot: str = "so101"
    # A Zenoh endpoint to reach robotd from another machine; None: on the robot's host.
    remote: str | None = None
    # Seconds, then hold; None runs until Ctrl-C.
    duration: float | None = None
    # rad per control step beyond robotd's commanded pose.
    max_step: float = 0.02
    # Waypoints holding the targets after reaching them: slack for a late next plan.
    hold_steps: int = 5
    # Print the plans instead of publishing them.
    dry_run: bool = False
    # Enable robotd if it is disabled.
    enable: bool = False
    # Start without asking.
    yes: bool = False
    # Write per-plan latencies here (CSV).
    latency_log: Path | None = None


def monotonic_ns() -> int:
    """CLOCK_MONOTONIC, the clock robotd stamps its states with."""
    return time.clock_gettime_ns(time.CLOCK_MONOTONIC)


class StateReader:
    """robotd's state, waiting for each new one."""

    def __init__(self, subscriber: StateSubscriber):
        self.subscriber = subscriber
        self.last_stamp_ns = 0
        # CLOCK_MONOTONIC when the last returned state was read.
        self.read_ns = 0

    def next(self, timeout: float = STATE_TIMEOUT_S) -> JointState:
        """The first state newer than the last one returned."""
        deadline = time.monotonic() + timeout
        while (remaining := deadline - time.monotonic()) > 0:
            state = self.subscriber.wait(remaining)  # sleeps until robotd publishes one
            if state is not None and state.stamp_ns > self.last_stamp_ns:
                self.last_stamp_ns = state.stamp_ns
                self.read_ns = monotonic_ns()
                return state
        raise SystemExit(f"no state from robotd for {timeout} s; is it running?")


@dataclass
class PlanTiming:
    """One plan's way from robotd's measurement to robotd applying it (CLOCK_MONOTONIC ns)."""

    seq: int
    measured_ns: int
    read_ns: int
    published_ns: int
    applied_ns: int | None = None


@dataclass
class LatencyLog:
    """Each plan's timing; a plan counts as applied at the first state robotd published following it."""

    plans: dict[int, PlanTiming] = field(default_factory=dict)

    def published(self, plan: Plan, read_ns: int) -> None:
        self.plans[plan.seq] = PlanTiming(plan.seq, plan.obs_stamp_ns, read_ns, monotonic_ns())

    def observe(self, state: JointState) -> None:
        timing = self.plans.get(state.plan_seq)
        if timing is not None and timing.applied_ns is None:
            timing.applied_ns = state.stamp_ns

    def summary(self) -> str:
        applied = [(t, t.applied_ns) for t in self.plans.values() if t.applied_ns is not None]
        if not applied:
            return "latency: no plan was seen applied"

        def stats(label: str, values: list[int]) -> str:
            ms = np.array(values) / 1e6
            return f"{label} {np.median(ms):5.1f} / {np.percentile(ms, 95):5.1f} / {ms.max():5.1f}"

        parts = [
            stats("state age at read", [t.read_ns - t.measured_ns for t, _ in applied]),
            stats("compute", [t.published_ns - t.read_ns for t, _ in applied]),
            stats("until applied", [applied_ns - t.published_ns for t, applied_ns in applied]),
            stats("total", [applied_ns - t.measured_ns for t, applied_ns in applied]),
        ]
        skipped = len(self.plans) - len(applied)
        header = f"latency ms (median / 95th / max), {len(applied)} plans ({skipped} never applied):"
        return header + "\n  " + "\n  ".join(parts)

    def write(self, path: Path) -> None:
        with path.open("w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["seq", "measured_ns", "read_ns", "published_ns", "applied_ns"])
            for t in self.plans.values():
                writer.writerow([t.seq, t.measured_ns, t.read_ns, t.published_ns, t.applied_ns or ""])


class PlanMaker:
    """Turns each robot state into the next plan, in the robot's joint order."""

    def __init__(self, controller: So101PoseController, joint_index: np.ndarray, options: RunOptions):
        self.controller = controller
        self.joint_index = joint_index
        self.max_step = options.max_step
        self.hold_steps = options.hold_steps
        self.dt_ns = round(controller.control_dt * 1e9)
        # Sequence numbers only need to increase; starting from the time keeps them increasing across runs.
        self.seq = int(time.time() * 1000)

    def next_plan(self, state: JointState) -> Plan:
        commanded = state.q_cmd
        joints = JointObservation(state.q_meas[self.joint_index], state.qd_meas[self.joint_index])
        targets = commanded.copy()
        targets[self.joint_index] = limit_step(
            self.controller.compute_action(joints), commanded[self.joint_index], self.max_step
        )
        waypoints = np.stack([commanded] + [targets] * (1 + self.hold_steps))
        self.seq += 1
        return Plan(self.seq, t0_ns=state.stamp_ns, obs_stamp_ns=state.stamp_ns, dt_ns=self.dt_ns, waypoints=waypoints)


class Progress:
    """Prints robotd's mode, the distance to the goal and plans rejected since the start, once a second."""

    def __init__(self, controller: So101PoseController, joint_index: np.ndarray):
        self.controller = controller
        self.joint_index = joint_index
        self.first_rejected: int | None = None
        self.last_print = 0.0

    def update(self, state: JointState) -> None:
        if self.first_rejected is None:
            self.first_rejected = state.plans_rejected
        if time.monotonic() - self.last_print < 1.0:
            return
        self.last_print = time.monotonic()
        rejected = state.plans_rejected - self.first_rejected
        print(f"{state.mode:8} {self.describe_error(state)}following {state.plan_seq % 10000}  rejected {rejected}")

    def describe_error(self, state: JointState) -> str:
        error = self.controller.goal_error(state.q_meas[self.joint_index])
        if error is None:
            return ""
        return f"error {math.degrees(error):6.2f} deg  "


def task_joint_index(robot_joints: list[str], task_joints: list[str]) -> np.ndarray:
    """Where each task joint is among the robot's joints."""
    missing = [joint for joint in task_joints if joint not in robot_joints]
    if missing:
        raise SystemExit(f"the robot has no joints {missing} (it has {robot_joints})")
    return np.array([robot_joints.index(joint) for joint in task_joints])


def confirm_start(controller: So101PoseController, state: JointState, joint_index: np.ndarray, robot: str) -> None:
    """Show what is about to happen and wait for Enter; Ctrl-C (or end of input) cancels."""
    pose = np.degrees(state.q_meas[joint_index]).round(1)
    print(f"robotd ({robot}) is {state.mode}; joints {controller.joints}")
    print(f"  pose {pose} deg")
    goal = controller.goal_pose()
    if goal is not None:
        print(f"  goal {np.degrees(goal).round(1)} deg")
    try:
        input("Press Enter to run the policy on the robot (Ctrl-C to cancel): ")
    except (KeyboardInterrupt, EOFError):
        raise SystemExit("\ncancelled; nothing sent") from None


def ensure_enabled(node: Node, states: StateReader, enable: bool) -> None:
    """Return once robotd accepts plans: already holding or running, or (with `enable`) enabled now."""
    mode = states.next().mode
    if mode in ("hold", "running"):
        return
    if not enable or mode != "disabled":
        raise SystemExit(f"robotd is {mode}; enable it first (robotctl enable, or --enable)")
    reply = node.call("enable")
    if not reply["ok"]:
        raise SystemExit(f"enable refused: {reply['message']}")
    print(f"enabled; waiting {SETTLE_S} s for robotd's hold check")
    time.sleep(SETTLE_S)


def follow(
    node: Node, states: StateReader, plans: PlanMaker, progress: Progress, latency: LatencyLog, options: RunOptions
) -> None:
    """Send a plan for each control period, on the first new state of it, until `options.duration` passes (or
    Ctrl-C)."""
    publisher = None if options.dry_run else node.publisher("plan")
    period_ns = round(plans.controller.control_dt * 1e9)
    start = time.monotonic()
    last_acted_ns: int | None = None
    previous_stamp_ns: int | None = None
    while options.duration is None or time.monotonic() - start < options.duration:
        state = states.next()
        latency.observe(state)
        if not options.dry_run and state.mode in ("disabled", "fault"):
            raise SystemExit(f"robotd went {state.mode}; stopping")
        # robotd's cycle, from consecutive states: act within half a cycle of each period's start.
        cycle_ns = 0 if previous_stamp_ns is None else state.stamp_ns - previous_stamp_ns
        previous_stamp_ns = state.stamp_ns
        if last_acted_ns is not None and state.stamp_ns - last_acted_ns < period_ns - cycle_ns // 2:
            continue
        last_acted_ns = state.stamp_ns
        plan = plans.next_plan(state)
        if publisher is None:
            print(f"plan {plan.seq}: targets {np.degrees(plan.waypoints[1]).round(1)} deg")
        else:
            publisher.publish(plan)
            latency.published(plan, states.read_ns)
        progress.update(state)


def hold(node: Node) -> None:
    reply = node.call("hold")
    print("robotd holding" if reply["ok"] else reply["message"])


def run(controller: So101PoseController, options: RunOptions) -> None:
    node = Node(options.robot, "policy", remote=options.remote)
    states = StateReader(node.subscriber("state"))
    joint_index = task_joint_index(node.call("describe")["joints"], controller.joints)
    if not options.dry_run:
        if not options.yes:
            confirm_start(controller, states.next(), joint_index, options.robot)
        ensure_enabled(node, states, options.enable)
    plans = PlanMaker(controller, joint_index, options)
    progress = Progress(controller, joint_index)
    latency = LatencyLog()
    controller.begin(states.next().q_meas[joint_index])
    try:
        follow(node, states, plans, progress, latency, options)
    except KeyboardInterrupt:
        pass
    finally:
        if not options.dry_run:
            hold(node)
    print(f"final {progress.describe_error(states.next())}".rstrip())
    if not options.dry_run:
        for _ in range(3):  # the last plans' application
            latency.observe(states.next())
        print(latency.summary())
        if options.latency_log is not None:
            latency.write(options.latency_log)
            print(f"wrote {options.latency_log}")


def main() -> None:
    parser = argparse.ArgumentParser(prog="elbows-deploy", description="run an SO-101 pose MLP through robotd")
    parser.add_argument("run", help="a training run directory (or its policy.pt)")
    parser.add_argument("--robot", default="so101")
    parser.add_argument("--remote", default=None, help="robotd's Zenoh endpoint, from another machine")
    goal = parser.add_mutually_exclusive_group(required=True)
    goal.add_argument("--goal", type=float, nargs="+", help="target joint angles in degrees, in SO-101 joint order")
    goal.add_argument("--random", action="store_true", help="a goal picked as in training")
    parser.add_argument("--seed", type=int, default=0, help="for --random")
    parser.add_argument("--max-step", type=float, default=0.02, help="rad per step (0.02 at 50 Hz = 1 rad/s)")
    parser.add_argument("--hold-steps", type=int, default=5, help="waypoints holding the targets (latency slack)")
    parser.add_argument("--duration", type=float, default=None, help="seconds, then hold (default: until Ctrl-C)")
    parser.add_argument("--dry-run", action="store_true", help="print plans, publish nothing")
    parser.add_argument("--enable", action="store_true", help="enable robotd if it is disabled")
    parser.add_argument("--deadband", type=float, default=2.0, help="deg: hold the goal pose once this close")
    parser.add_argument("--yes", action="store_true", help="start without asking for Enter")
    parser.add_argument("--latency-log", type=Path, default=None, help="write per-plan latencies (CSV)")
    args = parser.parse_args()

    controller = load_so101_pose(args.run, deadband=math.radians(args.deadband))
    controller.set_goal(args.goal, args.seed)
    print(f"{type(controller).__name__}: joints {controller.joints}, {1 / controller.control_dt:.0f} Hz")
    options = RunOptions(
        robot=args.robot,
        remote=args.remote,
        duration=args.duration,
        max_step=args.max_step,
        hold_steps=args.hold_steps,
        dry_run=args.dry_run,
        enable=args.enable,
        yes=args.yes,
        latency_log=args.latency_log,
    )
    run(controller, options)


if __name__ == "__main__":
    main()
