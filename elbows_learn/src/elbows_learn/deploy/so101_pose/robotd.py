"""Run a trained policy on a robot through robotd: robot state in, plans out. Needs the robotd bindings
(`uv sync --extra robot`) and robotd enabled (`robotctl --robot so101 enable`, or `--enable`).

    uv sync --extra robot                                              # build first, then run without syncing
    uv run --no-sync elbows-so101-pose runs/so101_pose_ppo-mujoco-s0 --goal 0 -45 20 40 0 10 --dry-run
    uv run --no-sync elbows-so101-pose runs/so101_pose_ppo-mujoco-s0 --goal 0 -45 20 40 0 10 --duration 10
    uv run --no-sync elbows-so101-pose runs/so101_pose_ppo-mujoco-s0 --random --remote tcp/10.0.0.5:7447

Before it enables robotd or sends a plan, it shows robotd's mode, the robot's pose and the goal, and waits for
Enter (`--yes` skips this), so nothing moves unexpectedly, e.g. after a long build.

The goal is the task's (see its controller's `goal_help`); `--random` picks one as training did. Ctrl-C (or
`--duration`) puts robotd in Hold.

The runner waits on robotd's state topic and acts on the first new state at least one control period (the policy's
rate) after the last one it acted on, so the state it uses is always fresh. For each it gets joint targets from the
SO-101 pose adapter (positions and velocities from robotd's state estimator), keeps them within `--max-step` of
robotd's commanded pose (q_cmd) so robotd's jump check and speed limit stay satisfied, and publishes a plan. The plan
starts at the state's stamp from q_cmd (robotd's target then), reaches the targets one control step later and holds
them for `--hold-steps` more, so a late plan is still valid; a plan starting in the future would be replaced before
robotd got past its first waypoint. Past its end robotd holds, so a stalled policy leaves the robot still.

Joints are matched by name between the task and robotd (`describe`); robot joints the task doesn't drive are
held at their commanded position.

Like every policy node it logs to the terminal and the node's diagnostics, and publishes each step's input, output
and plan on `policy_prediction` (dry runs included). Record a run with robotlog (docs/logging.md) and read its
latencies with `elbows-learn latency RECORDING.mcap`.
"""

from __future__ import annotations

import argparse
import logging
import math
import time
from dataclasses import dataclass

import numpy as np

from elbows_rt import JointState, Node, Plan, StateSubscriber

from ..diagnostics import policy_diagnostics
from ..joints import JointObservation, JointOrder, limit_step
from .policy import So101PoseController, load_so101_pose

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


def monotonic_ns() -> int:
    """CLOCK_MONOTONIC, the clock robotd stamps its states with."""
    return time.clock_gettime_ns(time.CLOCK_MONOTONIC)


class StateReader:
    """robotd's state, waiting for each new one."""

    def __init__(self, subscriber: StateSubscriber):
        self.subscriber = subscriber
        self.last_stamp_ns = 0

    def next(self, timeout: float = STATE_TIMEOUT_S) -> JointState:
        """The first state newer than the last one returned."""
        deadline = time.monotonic() + timeout
        while (remaining := deadline - time.monotonic()) > 0:
            state = self.subscriber.wait(remaining)  # sleeps until robotd publishes one
            if state is not None and state.stamp_ns > self.last_stamp_ns:
                self.last_stamp_ns = state.stamp_ns
                return state
        raise SystemExit(f"no state from robotd for {timeout} s; is it running?")


class PlanMaker:
    """Turns each robot state into the next plan, in the robot's joint order, and its `policy_prediction` record."""

    def __init__(self, controller: So101PoseController, joint_order: JointOrder, options: RunOptions):
        self.controller = controller
        self.joint_order = joint_order
        self.max_step = options.max_step
        self.hold_steps = options.hold_steps
        self.dt_ns = round(controller.control_dt * 1e9)
        # Sequence numbers only need to increase; starting from the time keeps them increasing across runs.
        self.seq = int(time.time() * 1000)
        # Links this run's predictions to its `policy_configured` diagnostic.
        self.run_id = time.time_ns()
        self.prediction_seq = 0

    def next_plan(self, state: JointState) -> tuple[Plan, dict]:
        """The plan for `state`, and its prediction record (outcome still to be set by the caller)."""
        order = self.joint_order
        commanded = state.q_cmd
        joints = JointObservation(order.to_policy(state.q_meas), order.to_policy(state.qd_meas))
        policy_targets = self.controller.compute_action(joints)
        received_ns = monotonic_ns()
        limited = limit_step(policy_targets, order.to_policy(commanded), self.max_step)
        targets = order.to_robot(limited, commanded)
        waypoints = np.stack([commanded] + [targets] * (1 + self.hold_steps))
        self.seq += 1
        self.prediction_seq += 1
        plan = Plan(self.seq, t0_ns=state.stamp_ns, obs_stamp_ns=state.stamp_ns, dt_ns=self.dt_ns, waypoints=waypoints)
        prediction = {
            "run_id": self.run_id,
            "prediction_seq": self.prediction_seq,
            "obs_stamp_ns": state.stamp_ns,
            "received_ns": received_ns,
            "dt_ns": self.dt_ns,
            "actions": [policy_targets.tolist()],
            "context": {
                "state_stamp_ns": state.stamp_ns,
                "q_meas": state.q_meas.tolist(),
                "q_cmd": commanded.tolist(),
                "camera_stamps": {},
                "outcome": "invalid",
                "robot_targets": [order.to_robot(policy_targets, commanded).tolist()],
                "plan": {
                    "seq": plan.seq,
                    "t0_ns": plan.t0_ns,
                    "obs_stamp_ns": plan.obs_stamp_ns,
                    "dt_ns": self.dt_ns,
                    "waypoints": waypoints.tolist(),
                },
            },
        }
        return plan, prediction


class Progress:
    """Logs robotd's mode, the distance to the goal and plans rejected since the start, once a second."""

    def __init__(self, controller: So101PoseController, joint_order: JointOrder, logger: logging.Logger):
        self.controller = controller
        self.joint_order = joint_order
        self.logger = logger
        self.first_rejected: int | None = None
        self.last_log = 0.0

    def update(self, state: JointState) -> None:
        if self.first_rejected is None:
            self.first_rejected = state.plans_rejected
        if time.monotonic() - self.last_log < 1.0:
            return
        self.last_log = time.monotonic()
        rejected = state.plans_rejected - self.first_rejected
        error = self.goal_error_deg(state)
        self.logger.info(
            "%-8s %sfollowing %d  rejected %d",
            state.mode,
            "" if error is None else f"error {error:6.2f} deg  ",
            state.plan_seq % 10000,
            rejected,
            extra={
                "fields": {
                    "event": "progress",
                    "mode": state.mode,
                    "goal_error_deg": error,
                    "plan_seq": state.plan_seq,
                    "plans_rejected": rejected,
                }
            },
        )

    def goal_error_deg(self, state: JointState) -> float | None:
        error = self.controller.goal_error(self.joint_order.to_policy(state.q_meas))
        return None if error is None else math.degrees(error)


def confirm_start(
    controller: So101PoseController, state: JointState, joint_order: JointOrder, robot: str, logger: logging.Logger
) -> None:
    """Show what is about to happen and wait for Enter; Ctrl-C (or end of input) cancels."""
    pose = np.degrees(joint_order.to_policy(state.q_meas)).round(1)
    goal = controller.goal_pose()
    logger.info(
        "robotd (%s) is %s; joints %s\n  pose %s deg%s",
        robot,
        state.mode,
        controller.joints,
        pose,
        "" if goal is None else f"\n  goal {np.degrees(goal).round(1)} deg",
        extra={"fields": {"event": "start_confirmation", "mode": state.mode, "pose_deg": pose.tolist()}},
    )
    try:
        input("Press Enter to run the policy on the robot (Ctrl-C to cancel): ")
    except (KeyboardInterrupt, EOFError):
        raise SystemExit("\ncancelled; nothing sent") from None


def ensure_enabled(node: Node, states: StateReader, enable: bool, logger: logging.Logger) -> None:
    """Return once robotd accepts plans: already holding or running, or (with `enable`) enabled now."""
    mode = states.next().mode
    if mode in ("hold", "running"):
        return
    if not enable or mode != "disabled":
        raise SystemExit(f"robotd is {mode}; enable it first (robotctl enable, or --enable)")
    reply = node.call("enable")
    if not reply["ok"]:
        raise SystemExit(f"enable refused: {reply['message']}")
    logger.info("Enabled; waiting %s s for robotd's hold check", SETTLE_S, extra={"fields": {"event": "enabled"}})
    time.sleep(SETTLE_S)


def follow(
    node: Node, states: StateReader, plans: PlanMaker, progress: Progress, options: RunOptions, logger: logging.Logger
) -> None:
    """Send a plan for each control period, on the first new state of it, until `options.duration` passes (or
    Ctrl-C). Every plan is also recorded on `policy_prediction`, dry runs included."""
    publisher = None if options.dry_run else node.publisher("plan")
    predictions = node.publisher("policy_prediction")
    period_ns = round(plans.controller.control_dt * 1e9)
    start = time.monotonic()
    last_acted_ns: int | None = None
    previous_stamp_ns: int | None = None
    while options.duration is None or time.monotonic() - start < options.duration:
        state = states.next()
        if not options.dry_run and state.mode in ("disabled", "fault"):
            raise SystemExit(f"robotd went {state.mode}; stopping")
        # robotd's cycle, from consecutive states: act within half a cycle of each period's start.
        cycle_ns = 0 if previous_stamp_ns is None else state.stamp_ns - previous_stamp_ns
        previous_stamp_ns = state.stamp_ns
        if last_acted_ns is not None and state.stamp_ns - last_acted_ns < period_ns - cycle_ns // 2:
            continue
        last_acted_ns = state.stamp_ns
        plan, prediction = plans.next_plan(state)
        if publisher is None:
            prediction["context"]["outcome"] = "dry_run"
            targets = np.degrees(plan.waypoints[1]).round(1)
            logger.info(
                "Dry-run plan %d: targets %s deg", plan.seq, targets, extra={"fields": {"event": "plan_dry_run"}}
            )
        else:
            publisher.publish(plan)
            prediction["context"]["outcome"] = "published"
        predictions.publish(prediction)
        progress.update(state)


def hold(node: Node, logger: logging.Logger) -> None:
    reply = node.call("hold")
    if reply["ok"]:
        logger.info("robotd holding", extra={"fields": {"event": "hold"}})
    else:
        logger.error("Hold refused: %s", reply["message"], extra={"fields": {"event": "hold_refused"}})


def run(controller: So101PoseController, options: RunOptions) -> None:
    node = Node(options.robot, "so101-pose-policy", remote=options.remote)
    with policy_diagnostics(node, __name__, "SO-101 pose") as logger:
        logger.info(
            "Policy starting in %s mode",
            "dry-run" if options.dry_run else "execute",
            extra={"fields": {"event": "policy_starting", "execute": not options.dry_run}},
        )
        reason = "completed"
        try:
            _run(controller, options, node, logger)
        except KeyboardInterrupt:
            reason = "interrupted"
        except BaseException as error:
            reason = "error"
            logger.error(
                "Policy failed (%s)",
                type(error).__name__,
                extra={"fields": {"event": "policy_failed", "error_type": type(error).__name__}},
            )
            raise
        finally:
            logger.info("Policy stopped (%s)", reason, extra={"fields": {"event": "policy_stopped", "reason": reason}})


def _run(controller: So101PoseController, options: RunOptions, node: Node, logger: logging.Logger) -> None:
    states = StateReader(node.subscriber("state"))
    joint_order = JointOrder(controller.joints, node.call("describe")["joints"])
    plans = PlanMaker(controller, joint_order, options)
    logger.info(
        "Configured %s: joints %s, %.0f Hz",
        type(controller).__name__,
        controller.joints,
        1 / controller.control_dt,
        extra={
            "fields": {
                "event": "policy_configured",
                "prediction_run_id": plans.run_id,
                "model_joints": controller.joints,
                "robot_joints": joint_order.robot_joints,
                "control_hz": 1 / controller.control_dt,
                "max_step_rad": options.max_step,
                "hold_steps": options.hold_steps,
            }
        },
    )
    if not options.dry_run:
        if not options.yes:
            confirm_start(controller, states.next(), joint_order, options.robot, logger)
        ensure_enabled(node, states, options.enable, logger)
    progress = Progress(controller, joint_order, logger)
    controller.begin(joint_order.to_policy(states.next().q_meas))
    try:
        follow(node, states, plans, progress, options, logger)
    except KeyboardInterrupt:
        logger.info("Policy interrupted", extra={"fields": {"event": "policy_interrupted"}})
    finally:
        if not options.dry_run:
            hold(node, logger)
    error = progress.goal_error_deg(states.next())
    if error is not None:
        logger.info("Final error %.2f deg", error, extra={"fields": {"event": "final", "goal_error_deg": error}})


def main() -> None:
    parser = argparse.ArgumentParser(prog="elbows-so101-pose", description="run an SO-101 pose MLP through robotd")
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
    parser.add_argument("--dry-run", action="store_true", help="log plans, command nothing")
    parser.add_argument("--enable", action="store_true", help="enable robotd if it is disabled")
    parser.add_argument("--deadband", type=float, default=2.0, help="deg: hold the goal pose once this close")
    parser.add_argument("--yes", action="store_true", help="start without asking for Enter")
    args = parser.parse_args()

    controller = load_so101_pose(args.run, deadband=math.radians(args.deadband))
    controller.set_goal(args.goal, args.seed)
    options = RunOptions(
        robot=args.robot,
        remote=args.remote,
        duration=args.duration,
        max_step=args.max_step,
        hold_steps=args.hold_steps,
        dry_run=args.dry_run,
        enable=args.enable,
        yes=args.yes,
    )
    run(controller, options)


if __name__ == "__main__":
    main()
