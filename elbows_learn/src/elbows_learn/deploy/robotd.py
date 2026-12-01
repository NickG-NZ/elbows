"""Run a trained policy on a robot through robotd: robot state in, plans out. Needs the robotd bindings
(`uv sync --extra robot`) and robotd enabled (`robotctl --robot so101 enable`, or `--enable`).

    uv run elbows-deploy runs/so101_pose_ppo-mujoco-s0 --goal 0 -45 20 40 0 10 --dry-run
    uv run elbows-deploy runs/so101_pose_ppo-mujoco-s0 --goal 0 -45 20 40 0 10 --duration 10
    uv run elbows-deploy runs/so101_pose_ppo-mujoco-s0 --random --remote tcp/10.0.0.5:7447

The goal is the task's (see its controller's `goal_help`); `--random` picks one as training did. Ctrl-C (or
`--duration`) puts robotd in Hold.

Each control step (the task's rate) the runner reads robotd's latest state, gets joint targets from the task's
controller (velocities estimated from positions), keeps them within `--max-step` of robotd's commanded pose
(q_cmd) so robotd's jump check and speed limit stay satisfied, and publishes a plan. The plan starts at the
state's stamp from q_cmd (robotd's target then), reaches the targets one control step later and holds them for
`--hold-steps` more, so a late plan is still valid; a plan starting in the future would be replaced before
robotd got past its first waypoint. Past its end robotd holds, so a stalled policy leaves the robot still.

Joints are matched by name between the task and robotd (`describe`); robot joints the task doesn't drive are
held at their commanded position.
"""

from __future__ import annotations

import argparse
import math
import time
from dataclasses import dataclass

import numpy as np

from elbows_rt import JointState, Node, Plan, StateSubscriber

from .controller import JointObservation, TaskController, VelocityEstimator, limit_step
from .registry import load_controller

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


class StateReader:
    """robotd's state, waiting for each new one."""

    def __init__(self, subscriber: StateSubscriber):
        self.subscriber = subscriber
        self.last_stamp_ns = 0

    def next(self, timeout: float = STATE_TIMEOUT_S) -> JointState:
        """The first state newer than the last one returned."""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            state = self.subscriber.latest()
            if state is not None and state.stamp_ns > self.last_stamp_ns:
                self.last_stamp_ns = state.stamp_ns
                return state
            time.sleep(0.001)
        raise SystemExit(f"no state from robotd for {timeout} s; is it running?")


class PlanMaker:
    """Turns each robot state into the next plan, in the robot's joint order."""

    def __init__(self, controller: TaskController, joint_index: np.ndarray, options: RunOptions):
        self.controller = controller
        self.joint_index = joint_index
        self.max_step = options.max_step
        self.hold_steps = options.hold_steps
        self.dt_ns = round(controller.control_dt * 1e9)
        self.velocity = VelocityEstimator(len(controller.joints))
        # Sequence numbers only need to increase; starting from the time keeps them increasing across runs.
        self.seq = int(time.time() * 1000)
        self.last_stamp_ns: int | None = None

    def next_plan(self, state: JointState) -> Plan:
        positions = state.q_meas[self.joint_index]
        commanded = state.q_cmd
        joints = JointObservation(positions, self.velocity.update(positions, self.seconds_since_last(state)))
        targets = commanded.copy()
        targets[self.joint_index] = limit_step(
            self.controller.compute_action(joints), commanded[self.joint_index], self.max_step
        )
        waypoints = np.stack([commanded] + [targets] * (1 + self.hold_steps))
        self.seq += 1
        return Plan(self.seq, t0_ns=state.stamp_ns, obs_stamp_ns=state.stamp_ns, dt_ns=self.dt_ns, waypoints=waypoints)

    def seconds_since_last(self, state: JointState) -> float:
        previous = self.last_stamp_ns
        self.last_stamp_ns = state.stamp_ns
        if previous is None:
            return self.controller.control_dt
        return (state.stamp_ns - previous) / 1e9


class Progress:
    """Prints robotd's mode, the distance to the goal and plans rejected since the start, once a second."""

    def __init__(self, controller: TaskController, joint_index: np.ndarray):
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


def follow(node: Node, states: StateReader, plans: PlanMaker, progress: Progress, options: RunOptions) -> None:
    """Send a plan for each control step until `options.duration` passes (or Ctrl-C)."""
    publisher = None if options.dry_run else node.publisher("plan")
    period = plans.controller.control_dt
    start = time.monotonic()
    next_tick = start
    while options.duration is None or time.monotonic() - start < options.duration:
        next_tick += period
        time.sleep(max(0.0, next_tick - time.monotonic()))
        state = states.next()
        if not options.dry_run and state.mode in ("disabled", "fault"):
            raise SystemExit(f"robotd went {state.mode}; stopping")
        plan = plans.next_plan(state)
        if publisher is None:
            print(f"plan {plan.seq}: targets {np.degrees(plan.waypoints[1]).round(1)} deg")
        else:
            publisher.publish(plan)
        progress.update(state)


def hold(node: Node) -> None:
    reply = node.call("hold")
    print("robotd holding" if reply["ok"] else f"hold refused: {reply['message']}")


def run(controller: TaskController, options: RunOptions) -> None:
    node = Node(options.robot, "policy", remote=options.remote)
    states = StateReader(node.subscriber("state"))
    joint_index = task_joint_index(node.call("describe")["joints"], controller.joints)
    if not options.dry_run:
        ensure_enabled(node, states, options.enable)
    plans = PlanMaker(controller, joint_index, options)
    progress = Progress(controller, joint_index)
    try:
        follow(node, states, plans, progress, options)
    except KeyboardInterrupt:
        pass
    finally:
        if not options.dry_run:
            hold(node)
    print(f"final {progress.describe_error(states.next())}".rstrip())


def main() -> None:
    parser = argparse.ArgumentParser(prog="elbows-deploy", description="run a trained policy on a robot via robotd")
    parser.add_argument("run", help="a training run directory (or its policy.pt)")
    parser.add_argument("--robot", default="so101")
    parser.add_argument("--remote", default=None, help="robotd's Zenoh endpoint, from another machine")
    goal = parser.add_mutually_exclusive_group(required=True)
    goal.add_argument("--goal", type=float, nargs="+", help="the task's goal (see its controller)")
    goal.add_argument("--random", action="store_true", help="a goal picked as in training")
    parser.add_argument("--seed", type=int, default=0, help="for --random")
    parser.add_argument("--max-step", type=float, default=0.02, help="rad per step (0.02 at 50 Hz = 1 rad/s)")
    parser.add_argument("--hold-steps", type=int, default=5, help="waypoints holding the targets (latency slack)")
    parser.add_argument("--duration", type=float, default=None, help="seconds, then hold (default: until Ctrl-C)")
    parser.add_argument("--dry-run", action="store_true", help="print plans, publish nothing")
    parser.add_argument("--enable", action="store_true", help="enable robotd if it is disabled")
    args = parser.parse_args()

    controller = load_controller(args.run)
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
    )
    run(controller, options)


if __name__ == "__main__":
    main()
