"""Check the tip-ceiling actuator levels in `so101_reactive`'s scene (CPU MuJoCo): step response per joint from the
ready pose (time to 90%, peak speed, overshoot, final error) and a stress run of random targets (finite state, peak
speeds), so that a fast level is known to track and not blow up at the 5 ms timestep.

usage: uv run python elbows_learn/scripts/so101_reactive/ceiling/check_actuators.py [--levels stock fast3 ideal]
"""

from __future__ import annotations

import argparse

import numpy as np
import torch
from elbows_sim.tasks.so101_catch_roll import READY_POSE
from elbows_sim.tasks.so101_reactive import So101Reactive
from levels import LEVELS, task_kwargs_for

from elbows_sim import make_sim

STEPS_RAD = (0.3, 1.0)
DURATION_S = 1.0


def ready_pose(num_envs: int) -> torch.Tensor:
    return torch.tensor(READY_POSE, dtype=torch.float32).expand(num_envs, -1).clone()


def make(level: str, num_envs: int):
    """The level's arm in `so101_reactive`'s scene, at rest in the ready pose (the setpoints too)."""
    task = So101Reactive(**task_kwargs_for(level, {}))
    sim = make_sim("mujoco", task.scene, num_envs, "cpu")
    ids = torch.arange(num_envs)
    sim.reset(ids)
    ready = ready_pose(num_envs)
    sim.set_joint_state(ids, ready, torch.zeros_like(ready))
    sim._profile.reset(ids.tolist(), ready.numpy())
    return sim


def step_response(level: str) -> None:
    joints = len(READY_POSE)
    # One env per (joint, step size, sign): the other joints hold the ready pose.
    cases = [(j, s, sign) for j in range(joints) for s in STEPS_RAD for sign in (1.0, -1.0)]
    sim = make(level, len(cases))
    ready = ready_pose(len(cases))
    limits = sim.joint_limits().numpy()
    goal = ready.clone()
    for k, (j, size, sign) in enumerate(cases):
        target = float(ready[k, j]) + sign * size
        if not limits[j, 0] + 0.05 < target < limits[j, 1] - 0.05:
            target = float(ready[k, j]) - sign * size
        goal[k, j] = target
    action = sim.action_of(goal)
    steps = round(DURATION_S / sim.control_dt)
    trace = np.zeros((steps, len(cases), joints))
    velocity = np.zeros((steps, len(cases), joints))
    for t in range(steps):
        sim.set_action(action)
        sim.step()
        trace[t] = sim.joint_pos().numpy()
        velocity[t] = sim.joint_vel().numpy()
    print(f"\n{level}: step response from the ready pose ({sim.control_dt * 1000:.0f} ms control steps)")
    print(f"  {'joint':>5s} {'step':>6s} {'t90 (s)':>8s} {'peak speed':>10s} {'overshoot':>9s} {'final err':>9s}")
    for k, (j, size, sign) in enumerate(cases):
        if sign < 0:
            continue
        start, target = float(ready[k, j]), float(goal[k, j])
        progress = (trace[:, k, j] - start) / (target - start)
        reached = np.flatnonzero(progress >= 0.9)
        t90 = (reached[0] + 1) * sim.control_dt if len(reached) else float("nan")
        print(
            f"  {j:5d} {target - start:+6.2f} {t90:8.2f} {np.abs(velocity[:, k, j]).max():10.1f}"
            f" {max(progress.max() - 1, 0):9.0%} {abs(trace[-1, k, j] - target):9.3f}"
        )
    sim.close()


def stress(level: str, num_envs: int = 64, seconds: float = 10.0) -> None:
    sim = make(level, num_envs)
    limits = sim.joint_limits().numpy()
    rng = np.random.default_rng(0)
    steps = round(seconds / sim.control_dt)
    peak = np.zeros(len(READY_POSE))
    for t in range(steps):
        if t % 10 == 0:
            goal = rng.uniform(limits[:, 0], limits[:, 1], size=(num_envs, len(READY_POSE)))
            action = sim.action_of(torch.tensor(goal, dtype=torch.float32))
        sim.set_action(action)
        sim.step()
        q = sim.joint_pos().numpy()
        qd = sim.joint_vel().numpy()
        if not (np.isfinite(q).all() and np.isfinite(qd).all()):
            raise FloatingPointError(f"{level}: non-finite joint state at step {t}")
        peak = np.maximum(peak, np.abs(qd).max(0))
    print(
        f"  stress: {num_envs} envs x {seconds:.0f} s of random targets every 0.2 s: finite; peak joint speed (rad/s)"
    )
    print("   ", " ".join(f"{v:5.1f}" for v in peak))
    sim.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--levels", nargs="+", default=list(LEVELS))
    args = parser.parse_args()
    for level in args.levels:
        step_response(level)
        stress(level)


if __name__ == "__main__":
    main()
