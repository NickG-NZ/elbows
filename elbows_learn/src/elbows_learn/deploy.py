"""Run a trained policy on a real robot through robotd: robot state in, plans out.

    uv run elbows-learn deploy runs/so101_pose_ppo-mujoco-s0 --sim                  # check in sim first
    uv run elbows-learn deploy runs/so101_pose_ppo-mujoco-s0 --target 0 -30 30 60 0 10 --dry-run
    robotctl --robot so101 enable                                                      # or pass --enable
    uv run elbows-learn deploy runs/so101_pose_ppo-mujoco-s0 --target 0 -30 30 60 0 10 --duration 10

`--target` is one value per task joint, in degrees (`--radians` for rad), in the task's joint order. `--random`
draws one as training did. Ctrl-C (or `--duration`) puts robotd in Hold.

Each control step (the task's rate, 50 Hz for so101_pose) the runner:
1. reads robotd's latest state and builds the task's observation from it, through the task's own `observe`
   (positions from q_meas, velocities by filtered finite differences);
2. runs the deterministic policy and maps its action to joint targets as the sim does (`Sim.target_of`);
3. clamps each target to within `--max-step` rad of robotd's commanded pose (q_cmd), so the arm never moves
   faster than max_step / control_dt, and robotd's jump check and speed limit stay satisfied;
4. publishes a Plan on the robot's clock that starts at the state's stamp, from q_cmd (where robotd's target
   was then), reaches the target one control step later and holds it for `--hold-steps` more, so a plan that
   arrives late is still valid. A plan that started in the future instead would be replaced before robotd
   got past its first waypoint, and the arm would barely move. Past its end robotd holds the target, so a
   stalled policy leaves the arm still.

Joints are matched by name between the task and robotd (`describe`); every robot joint the task doesn't
drive is held at its commanded position.

Only tasks whose observation comes from joint state alone can run this way (so101_pose); others raise.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from elbows_sim.core.env import TaskEnv

from elbows_sim import make

from .rl import MLPPolicy

DEPLOYABLE = ("so101_pose",)
SETTLE_S = 0.5  # robotd's hold check after enable rejects plans for ~0.4 s


class JointStateView:
    """Stands in for the Sim in `task.observe`: joint positions and velocities from the robot, [1, joints]."""

    def __init__(self, n: int):
        self.q = torch.zeros(1, n)
        self.qd = torch.zeros(1, n)

    def joint_pos(self) -> torch.Tensor:
        return self.q

    def joint_vel(self) -> torch.Tensor:
        return self.qd


class PolicyController:
    """The policy as a function of measured joint positions: q (task order, rad) -> joint targets (rad).
    No I/O, so the same code runs against the sim (`validate_in_sim`) and the robot (`run_on_robot`)."""

    def __init__(self, run: str | Path, max_step: float = 0.02, vel_filter: float = 0.5):
        run = Path(run)
        self.policy, ckpt = MLPPolicy.load(run / "policy.pt" if run.is_dir() else run)
        self.recipe = ckpt["recipe"]
        if self.recipe["task"] not in DEPLOYABLE:
            raise ValueError(f"task {self.recipe['task']!r} can't run from joint state alone (only {DEPLOYABLE})")
        # The task (and a one-env sim) only for its observation, joint names and action mapping; never stepped.
        self.env: TaskEnv = make(self.recipe["task"], backend="mujoco", num_envs=1, **self.recipe["task_kwargs"])
        self.task, self.sim = self.env.task, self.env.sim
        self.joints: list[str] = list(self.task.scene.actuated_joints)
        self.control_dt = self.env.spec.control_dt
        lo_hi = self.sim.target_of(torch.tensor([[-1.0] * len(self.joints), [1.0] * len(self.joints)]))
        self.lo, self.hi = lo_hi.min(0).values.numpy(), lo_hi.max(0).values.numpy()
        self.max_step, self.vel_filter = max_step, vel_filter
        self.view = JointStateView(len(self.joints))
        self._q_prev: np.ndarray | None = None

    def set_target(self, target: np.ndarray) -> None:
        target = np.asarray(target, dtype=np.float32)
        if target.shape != (len(self.joints),):
            raise ValueError(f"target needs {len(self.joints)} values ({self.joints}), got {target.shape}")
        if np.any(target < self.lo) or np.any(target > self.hi):
            raise ValueError(f"target outside the joints' ranges: lo {self.lo.round(3)}, hi {self.hi.round(3)}")
        self.task.target[:] = torch.as_tensor(target)

    def random_target(self, seed: int) -> np.ndarray:
        """A target drawn as in training (within the task's range_fraction)."""
        return self.task._sample_pose(1, torch.Generator().manual_seed(seed))[0].numpy()

    def reset(self) -> None:
        self._q_prev = None
        self.view.qd.zero_()

    def __call__(self, q: np.ndarray, q_cmd: np.ndarray, dt: float) -> np.ndarray:
        """Targets for measured `q`, clamped to within max_step of the commanded `q_cmd`. `dt`: time since the
        previous call (for the velocity estimate)."""
        q = np.asarray(q, dtype=np.float32)
        if self._q_prev is not None and dt > 0:
            v = torch.as_tensor((q - self._q_prev) / dt)
            self.view.qd[0] = self.vel_filter * self.view.qd[0] + (1 - self.vel_filter) * v
        self._q_prev = q
        self.view.q[0] = torch.as_tensor(q)
        action = self.policy.act(self.task.observe(self.view))
        target = self.sim.target_of(action)[0].numpy()
        target = np.clip(target, self.lo, self.hi)
        return np.clip(target, q_cmd - self.max_step, q_cmd + self.max_step)

    def error(self, q: np.ndarray) -> float:
        return float(np.abs(np.asarray(q) - self.task.target[0].numpy()).max())


def validate_in_sim(ctl: PolicyController, episodes: int = 16, seed: int = 0) -> dict[str, float]:
    """Run the controller in the sim exactly as on the robot (finite-difference velocities, step clamp, targets
    turned back into actions), on the task's own random starts and targets. Success as the task measures it."""
    r = ctl.recipe
    env = make(r["task"], backend="mujoco", num_envs=1, seed=seed, **r["task_kwargs"])
    task, sim = env.task, env.sim
    successes, errors = [], []
    for ep in range(episodes):
        env.reset(seed=seed + ep)
        ctl.set_target(task.target[0].numpy())
        ctl.reset()
        q_cmd = sim.joint_pos()[0].numpy()
        for _ in range(task.max_episode_steps - 1):
            q = sim.joint_pos()[0].numpy()
            q_cmd = ctl(q, q_cmd, ctl.control_dt)
            env.step(sim.action_of(torch.as_tensor(q_cmd)[None]))
        err = ctl.error(sim.joint_pos()[0].numpy())
        errors.append(err)
        successes.append(err < task.success_threshold)
    env.close()
    return {"success": float(np.mean(successes)), "max_joint_error": float(np.mean(errors))}


def run_on_robot(ctl: PolicyController, a: argparse.Namespace) -> None:
    from elbows_rt import Mode, Robot, RobotError, make_plan

    with Robot(a.robot, a.endpoint, node="policy") as robot:
        robot_joints: list[str] = robot.describe()["joints"]
        missing = [j for j in ctl.joints if j not in robot_joints]
        if missing:
            raise SystemExit(f"robot {a.robot} has no joints {missing} (it has {robot_joints})")
        idx = np.array([robot_joints.index(j) for j in ctl.joints])
        nj = len(robot_joints)
        s = robot.wait_state()
        if int(s["n_joints"]) != nj:
            raise SystemExit(f"state has {int(s['n_joints'])} joints, describe says {nj}")
        mode = Mode(int(s["mode"]))
        if not a.dry_run and mode not in (Mode.HOLD, Mode.RUNNING):
            if not a.enable or mode != Mode.DISABLED:
                raise SystemExit(f"robotd is {mode.name.lower()}; enable it first (robotctl enable, or --enable)")
            robot.enable()
            print(f"enabled; waiting {SETTLE_S} s for robotd's hold check")
            time.sleep(SETTLE_S)

        dt_ns = round(ctl.control_dt * 1e9)
        seq, last_stamp, last_print = int(time.time() * 1000), None, 0.0
        start = time.monotonic()
        next_tick = start
        rejected0 = None
        try:
            while a.duration is None or time.monotonic() - start < a.duration:
                next_tick += ctl.control_dt
                time.sleep(max(0.0, next_tick - time.monotonic()))
                s = robot.wait_state(timeout=0.5)
                mode = Mode(int(s["mode"]))
                if not a.dry_run and mode in (Mode.DISABLED, Mode.FAULT):
                    raise SystemExit(f"robotd went {mode.name.lower()}; stopping")
                stamp = int(s["stamp_ns"])
                dt = ctl.control_dt if last_stamp is None else (stamp - last_stamp) / 1e9
                last_stamp = stamp
                q_meas, q_cmd = s["q_meas"][:nj], s["q_cmd"][:nj]
                target = ctl(q_meas[idx], q_cmd[idx], dt)
                full = q_cmd.copy()
                full[idx] = target
                seq += 1
                plan = make_plan(seq, stamp, stamp, dt_ns, np.stack([q_cmd] + [full] * (1 + a.hold_steps)))
                if a.dry_run:
                    print(f"plan {seq}: target {np.degrees(target).round(1)} deg")
                else:
                    robot.publish_plan(plan)
                rejected0 = int(s["plans_rejected"]) if rejected0 is None else rejected0
                if time.monotonic() - last_print > 1.0:
                    last_print = time.monotonic()
                    print(
                        f"{mode.name.lower():8} err {math.degrees(ctl.error(q_meas[idx])):6.2f} deg  "
                        f"following {int(s['plan_seq']) % 10000}  rejected {int(s['plans_rejected']) - rejected0}"
                    )
        except KeyboardInterrupt:
            pass
        finally:
            if not a.dry_run:
                try:
                    robot.hold()
                    print("robotd holding")
                except RobotError as e:
                    print(f"hold failed: {e}")
        print(f"final error {math.degrees(ctl.error(robot.wait_state()['q_meas'][:nj][idx])):.2f} deg")


def add_parser(sub: argparse._SubParsersAction) -> None:
    d = sub.add_parser("deploy", help="run a trained policy on a robot through robotd (see elbows_learn.deploy)")
    d.add_argument("run", help="a training run directory (or its policy.pt)")
    d.add_argument("--sim", action="store_true", help="validate the deploy loop in the sim instead")
    d.add_argument("--episodes", type=int, default=16, help="--sim episodes")
    d.add_argument("--robot", default="so101")
    d.add_argument("--endpoint", default="tcp/127.0.0.1:7447")
    g = d.add_mutually_exclusive_group()
    g.add_argument("--target", type=float, nargs="+", help="target pose, one per task joint (deg)")
    g.add_argument("--random", action="store_true", help="a random target, drawn as in training")
    d.add_argument("--radians", action="store_true", help="--target is in radians")
    d.add_argument("--seed", type=int, default=0)
    d.add_argument("--max-step", type=float, default=0.02, help="rad per control step beyond q_cmd (0.02 = 1 rad/s)")
    d.add_argument("--hold-steps", type=int, default=5, help="waypoints holding the target after it (latency slack)")
    d.add_argument("--duration", type=float, default=None, help="seconds, then hold (default: until Ctrl-C)")
    d.add_argument("--dry-run", action="store_true", help="print plans, publish nothing")
    d.add_argument("--enable", action="store_true", help="enable robotd if it is disabled")
    d.set_defaults(fn=cmd_deploy)


def cmd_deploy(a: argparse.Namespace) -> None:
    ctl = PolicyController(a.run, max_step=a.max_step)
    print(f"{ctl.recipe['name']}: joints {ctl.joints}, {1 / ctl.control_dt:.0f} Hz")
    if a.sim:
        print("sim", json.dumps({k: round(v, 4) for k, v in validate_in_sim(ctl, a.episodes, a.seed).items()}))
        return
    if a.target:
        target = np.array(a.target, dtype=np.float32)
        ctl.set_target(target if a.radians else np.radians(target))
    elif a.random:
        ctl.set_target(ctl.random_target(a.seed))
    else:
        raise SystemExit("give --target (or --random)")
    print(f"target {np.degrees(ctl.task.target[0].numpy()).round(1)} deg")
    run_on_robot(ctl, a)
