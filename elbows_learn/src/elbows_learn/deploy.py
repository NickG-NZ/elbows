"""Run a trained policy on a real robot through robotd: robot state in, plans out.

    uv run elbows-learn deploy runs/so101_pose_ppo-mujoco-s0 --sim                  # check in sim first
    uv run elbows-learn deploy runs/so101_pose_ppo-mujoco-s0 --target 0 -30 30 60 0 10 --dry-run
    robotctl --robot so101 enable                                                      # or pass --enable
    uv run elbows-learn deploy runs/so101_pose_ppo-mujoco-s0 --target 0 -30 30 60 0 10 --duration 10

`--target` is one value per task joint, in degrees (`--radians` for rad), in the task's joint order. `--random`
draws one as training did. Ctrl-C (or `--duration`) puts robotd in Hold.

Each control step (the task's rate, 50 Hz for so101_pose) the runner:
1. reads robotd's latest state and builds the task's observation from it, through the task's own `observe`
   (positions from q_meas, velocities by smoothed finite differences);
2. runs the deterministic policy and maps its action to joint targets as the sim does (`Sim.target_of`);
3. keeps each target within `--max-step` rad of robotd's commanded pose (q_cmd), so the arm never moves
   faster than max_step / control_dt and robotd's jump check and speed limit stay satisfied;
4. publishes a plan that starts at the state's stamp, from q_cmd (robotd's target then), reaches the target one
   control step later and holds it for `--hold-steps` more, so a late plan is still valid. A plan starting in
   the future would be replaced before robotd got past its first waypoint, and the arm would barely move.
   Past its end robotd holds the target, so a stalled policy leaves the arm still.

Joints are matched by name between the task and robotd (`describe`); robot joints the task doesn't drive are
held at their commanded position. Only tasks observed from joint state alone can run this way (so101_pose).
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from elbows_sim.core.env import TaskEnv
from elbows_sim.tasks import So101Pose

from elbows_sim import make

from .rl import MLPPolicy

# robotd's hold check after `enable` refuses plans for 0.4 s.
SETTLE_S = 0.5
DEFAULT_ENDPOINT = "tcp/127.0.0.1:7447"


class JointStateView:
    """Stands in for the Sim in `task.observe`: joint positions and velocities from the robot, [1, joints]."""

    def __init__(self, num_joints: int):
        self.positions = torch.zeros(1, num_joints)
        self.velocities = torch.zeros(1, num_joints)

    def joint_pos(self) -> torch.Tensor:
        return self.positions

    def joint_vel(self) -> torch.Tensor:
        return self.velocities


class PolicyController:
    """The policy as a function of measured joint positions: positions (task order, rad) -> joint targets (rad).
    No I/O, so the same code runs against the sim (`validate_in_sim`) and the robot (`run_on_robot`)."""

    def __init__(self, run: str | Path, max_step: float = 0.02, velocity_smoothing: float = 0.5):
        run = Path(run)
        checkpoint = run / "policy.pt" if run.is_dir() else run
        self.policy, saved = MLPPolicy.load(checkpoint)
        self.recipe = saved["recipe"]
        # The task (with a one-env sim) gives the observation, joint names and action mapping; it is never stepped.
        self.env: TaskEnv = make(self.recipe["task"], backend="mujoco", num_envs=1, **self.recipe["task_kwargs"])
        if not isinstance(self.env.task, So101Pose):
            task_name = self.recipe["task"]
            raise TypeError(f"task {task_name!r} can't run from joint state alone (only so101_pose can)")
        self.task: So101Pose = self.env.task
        self.sim = self.env.sim
        self.joints: list[str] = list(self.task.scene.actuated_joints)
        self.control_dt = self.env.spec.control_dt
        extremes = self.sim.target_of(torch.stack([-torch.ones(len(self.joints)), torch.ones(len(self.joints))]))
        self.lower = extremes.min(0).values.numpy()
        self.upper = extremes.max(0).values.numpy()
        self.max_step = max_step
        self.velocity_smoothing = velocity_smoothing
        self.view = JointStateView(len(self.joints))
        self.previous_positions: np.ndarray | None = None

    def set_target(self, target: np.ndarray) -> None:
        target = np.asarray(target, dtype=np.float32)
        if target.shape != (len(self.joints),):
            raise ValueError(f"target needs {len(self.joints)} values ({self.joints}), got {target.shape}")
        if np.any(target < self.lower) or np.any(target > self.upper):
            raise ValueError(
                f"target outside the joints' ranges: lower {self.lower.round(3)}, upper {self.upper.round(3)}"
            )
        self.task.target[:] = torch.as_tensor(target)

    def target(self) -> np.ndarray:
        return self.task.target[0].numpy()

    def random_target(self, seed: int) -> np.ndarray:
        """A target drawn as in training (within the task's range_fraction)."""
        return self.task.sample_pose(1, torch.Generator().manual_seed(seed))[0].numpy()

    def reset(self) -> None:
        self.previous_positions = None
        self.view.velocities.zero_()

    def targets(self, positions: np.ndarray, commanded: np.ndarray, dt: float) -> np.ndarray:
        """Joint targets for measured `positions`, kept within max_step of the `commanded` pose. `dt` is the time
        since the previous call, for the velocity estimate."""
        positions = np.asarray(positions, dtype=np.float32)
        self.update_velocity(positions, dt)
        self.view.positions[0] = torch.as_tensor(positions)
        action = self.policy.act(self.task.observe(self.view))
        target = self.sim.target_of(action)[0].numpy()
        target = np.clip(target, self.lower, self.upper)
        return np.clip(target, commanded - self.max_step, commanded + self.max_step)

    def update_velocity(self, positions: np.ndarray, dt: float) -> None:
        if self.previous_positions is not None and dt > 0:
            measured = torch.as_tensor((positions - self.previous_positions) / dt)
            smoothed = self.velocity_smoothing * self.view.velocities[0]
            self.view.velocities[0] = smoothed + (1 - self.velocity_smoothing) * measured
        self.previous_positions = positions

    def error(self, positions: np.ndarray) -> float:
        """The largest joint distance (rad) from the target."""
        return float(np.abs(np.asarray(positions) - self.target()).max())


def validate_in_sim(controller: PolicyController, episodes: int = 16, seed: int = 0) -> dict[str, float]:
    """Run the controller in the sim exactly as on the robot (finite-difference velocities, step clamp, targets
    turned back into actions), on the task's own random starts and targets. Success as the task measures it."""
    recipe = controller.recipe
    env = make(recipe["task"], backend="mujoco", num_envs=1, seed=seed, **recipe["task_kwargs"])
    successes = []
    errors = []
    for episode in range(episodes):
        env.reset(seed=seed + episode)
        controller.set_target(env.task.target[0].numpy())
        controller.reset()
        commanded = env.sim.joint_pos()[0].numpy()
        for _ in range(env.task.max_episode_steps - 1):
            positions = env.sim.joint_pos()[0].numpy()
            commanded = controller.targets(positions, commanded, controller.control_dt)
            env.step(env.sim.action_of(torch.as_tensor(commanded)[None]))
        error = controller.error(env.sim.joint_pos()[0].numpy())
        errors.append(error)
        successes.append(error < env.task.success_threshold)
    env.close()
    return {"success": float(np.mean(successes)), "max_joint_error": float(np.mean(errors))}


# --- on the robot --------------------------------------------------------------------------------------------


@dataclass
class RobotOptions:
    robot: str = "so101"
    endpoint: str = DEFAULT_ENDPOINT
    # Seconds, then hold; None runs until Ctrl-C.
    duration: float | None = None
    # Waypoints holding the target after it reaches it: slack for a late next plan.
    hold_steps: int = 5
    # Print the plans instead of publishing them.
    dry_run: bool = False
    # Enable robotd if it is disabled.
    enable: bool = False


class PlanMaker:
    """Turns each robot state into the next plan, in the robot's joint order."""

    def __init__(self, controller: PolicyController, joint_index: np.ndarray, hold_steps: int):
        self.controller = controller
        self.joint_index = joint_index
        self.hold_steps = hold_steps
        self.dt_ns = round(controller.control_dt * 1e9)
        # Plan sequence numbers only need to increase; starting from the time keeps them increasing across runs.
        self.seq = int(time.time() * 1000)
        self.last_stamp_ns: int | None = None

    def next_plan(self, state: np.void) -> tuple[np.void, np.ndarray]:
        """The plan for `state`, and the task joints' targets in it."""
        from elbows_rt import make_plan

        stamp_ns = int(state["stamp_ns"])
        num_joints = int(state["n_joints"])
        commanded = state["q_cmd"][:num_joints]
        measured = state["q_meas"][:num_joints]
        task_targets = self.controller.targets(
            measured[self.joint_index], commanded[self.joint_index], self.seconds_since_last(stamp_ns)
        )
        target = commanded.copy()
        target[self.joint_index] = task_targets
        waypoints = np.stack([commanded] + [target] * (1 + self.hold_steps))
        self.seq += 1
        plan = make_plan(self.seq, t0_ns=stamp_ns, obs_stamp_ns=stamp_ns, dt_ns=self.dt_ns, waypoints=waypoints)
        return plan, task_targets

    def seconds_since_last(self, stamp_ns: int) -> float:
        previous = self.last_stamp_ns
        self.last_stamp_ns = stamp_ns
        if previous is None:
            return self.controller.control_dt
        return (stamp_ns - previous) / 1e9


class Progress:
    """Prints the robot's mode, the error to the target and plans rejected since the start, once a second."""

    def __init__(self, controller: PolicyController, joint_index: np.ndarray):
        self.controller = controller
        self.joint_index = joint_index
        self.first_rejected: int | None = None
        self.last_print = 0.0

    def update(self, state: np.void) -> None:
        from elbows_rt import Mode

        rejected = int(state["plans_rejected"])
        if self.first_rejected is None:
            self.first_rejected = rejected
        if time.monotonic() - self.last_print < 1.0:
            return
        self.last_print = time.monotonic()
        mode = Mode(int(state["mode"])).name.lower()
        error_deg = math.degrees(self.controller.error(measured_task_joints(state, self.joint_index)))
        following = int(state["plan_seq"]) % 10000
        print(f"{mode:8} error {error_deg:6.2f} deg  following {following}  rejected {rejected - self.first_rejected}")


def measured_task_joints(state: np.void, joint_index: np.ndarray) -> np.ndarray:
    return state["q_meas"][: int(state["n_joints"])][joint_index]


def task_joint_index(robot_joints: list[str], task_joints: list[str]) -> np.ndarray:
    """Where each task joint is among the robot's joints."""
    missing = [joint for joint in task_joints if joint not in robot_joints]
    if missing:
        raise SystemExit(f"the robot has no joints {missing} (it has {robot_joints})")
    return np.array([robot_joints.index(joint) for joint in task_joints])


def ensure_enabled(robot, enable: bool) -> None:
    """Return once robotd accepts plans: already holding or running, or (with `enable`) enabled now."""
    from elbows_rt import Mode

    mode = Mode(int(robot.wait_state()["mode"]))
    if mode in (Mode.HOLD, Mode.RUNNING):
        return
    if not enable or mode != Mode.DISABLED:
        raise SystemExit(f"robotd is {mode.name.lower()}; enable it first (robotctl enable, or --enable)")
    robot.enable()
    print(f"enabled; waiting {SETTLE_S} s for robotd's hold check")
    time.sleep(SETTLE_S)


def follow(robot, plans: PlanMaker, progress: Progress, options: RobotOptions) -> None:
    """Send a plan every control step until `options.duration` passes (or Ctrl-C)."""
    from elbows_rt import Mode

    period = plans.controller.control_dt
    start = time.monotonic()
    next_tick = start
    while options.duration is None or time.monotonic() - start < options.duration:
        next_tick += period
        time.sleep(max(0.0, next_tick - time.monotonic()))
        state = robot.wait_state(timeout=0.5)
        mode = Mode(int(state["mode"]))
        if not options.dry_run and mode in (Mode.DISABLED, Mode.FAULT):
            raise SystemExit(f"robotd went {mode.name.lower()}; stopping")
        plan, targets = plans.next_plan(state)
        if options.dry_run:
            print(f"plan {plans.seq}: target {np.degrees(targets).round(1)} deg")
        else:
            robot.publish_plan(plan)
        progress.update(state)


def run_on_robot(controller: PolicyController, options: RobotOptions) -> None:
    from elbows_rt import Robot, RobotError

    with Robot(options.robot, options.endpoint, node="policy") as robot:
        joint_index = task_joint_index(robot.describe()["joints"], controller.joints)
        if not options.dry_run:
            ensure_enabled(robot, options.enable)
        plans = PlanMaker(controller, joint_index, options.hold_steps)
        progress = Progress(controller, joint_index)
        try:
            follow(robot, plans, progress, options)
        except KeyboardInterrupt:
            pass
        finally:
            if not options.dry_run:
                try:
                    robot.hold()
                    print("robotd holding")
                except RobotError as error:
                    print(f"hold failed: {error}")
        final_error = controller.error(measured_task_joints(robot.wait_state(), joint_index))
        print(f"final error {math.degrees(final_error):.2f} deg")


# --- command line --------------------------------------------------------------------------------------------


def add_parser(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser("deploy", help="run a trained policy on a robot through robotd (see deploy.py)")
    parser.add_argument("run", help="a training run directory (or its policy.pt)")
    parser.add_argument("--sim", action="store_true", help="validate the deploy loop in the sim instead")
    parser.add_argument("--episodes", type=int, default=16, help="--sim episodes")
    parser.add_argument("--robot", default="so101")
    parser.add_argument("--endpoint", default=DEFAULT_ENDPOINT)
    target = parser.add_mutually_exclusive_group()
    target.add_argument("--target", type=float, nargs="+", help="target pose, one per task joint (deg)")
    target.add_argument("--random", action="store_true", help="a random target, drawn as in training")
    parser.add_argument("--radians", action="store_true", help="--target is in radians")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-step", type=float, default=0.02, help="rad per step beyond q_cmd (0.02 = 1 rad/s)")
    parser.add_argument("--hold-steps", type=int, default=5, help="waypoints holding the target (latency slack)")
    parser.add_argument("--duration", type=float, default=None, help="seconds, then hold (default: until Ctrl-C)")
    parser.add_argument("--dry-run", action="store_true", help="print plans, publish nothing")
    parser.add_argument("--enable", action="store_true", help="enable robotd if it is disabled")
    parser.set_defaults(fn=cmd_deploy)


def cmd_deploy(args: argparse.Namespace) -> None:
    controller = PolicyController(args.run, max_step=args.max_step)
    print(f"{controller.recipe['name']}: joints {controller.joints}, {1 / controller.control_dt:.0f} Hz")
    if args.sim:
        results = validate_in_sim(controller, args.episodes, args.seed)
        print("sim", json.dumps({key: round(value, 4) for key, value in results.items()}))
        return
    if args.target:
        target = np.array(args.target, dtype=np.float32)
        controller.set_target(target if args.radians else np.radians(target))
    elif args.random:
        controller.set_target(controller.random_target(args.seed))
    else:
        raise SystemExit("give --target (or --random)")
    print(f"target {np.degrees(controller.target()).round(1)} deg")
    options = RobotOptions(
        robot=args.robot,
        endpoint=args.endpoint,
        duration=args.duration,
        hold_steps=args.hold_steps,
        dry_run=args.dry_run,
        enable=args.enable,
    )
    run_on_robot(controller, options)
