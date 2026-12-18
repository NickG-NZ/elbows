"""Compare so101_catch_roll checkpoints on the same starting conditions, in 3 s and 4 s episodes.

For each policy, and a hold-still baseline:
- outcomes: at rest, still moving, fell; falls where the arm never touched the object (its path matches the
  hold-still run's to within 2 mm); falls by roll direction and side;
- contact: the share of steps the robot touches anything but the object, and how hard;
- settling (4 s only): arm joint speed once the object is at rest, and how often a resting object is set moving again.

With --rig, episodes are drawn under the SO-101 rig's domain randomisation (`SO101_RIG_RANDOMISATION`), the same
draws for every policy. Notes: .notes/research/rl-policies.md.

usage: uv run python elbows_learn/scripts/so101_catch_roll/evaluate.py [--rig] NAME=CHECKPOINT ...
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass

import torch
from elbows_learn.rl import MLPPolicy
from elbows_learn.rl.recipes.so101_catch_roll_ppo import SO101_RIG_RANDOMISATION
from elbows_sim.tasks.so101_catch_roll import OBJECT, So101CatchRoll
from torch import Tensor

from elbows_sim import TaskEnv, make_sim

REST_SPEED = 0.03  # m/s, as the task's
REKICK_SPEED = 0.05  # m/s: a rested object faster than this again was set moving


@dataclass
class Rollout:
    start: Tensor  # [envs, 13] the object's state at the start
    path: Tensor  # [steps, envs, 3] its position, NaN once the episode ended
    success: Tensor
    fell: Tensor
    contact_force: Tensor  # [steps, envs] robot force on anything but the object, NaN once ended
    settled_arm_speed: Tensor  # joint speed norms on steps with the object at rest
    rekicked: Tensor  # [envs]


def run(
    policy: MLPPolicy | None, steps: int, episodes: int, seed: int, task_kwargs: dict, backend: str = "mujoco"
) -> Rollout:
    task = So101CatchRoll(max_episode_steps=steps, **task_kwargs)
    env = TaskEnv(task, make_sim(backend, task.scene, episodes, "cpu"), seed=seed)
    obs = env.reset(seed=seed)
    start = env.sim.body_state(OBJECT).clone()
    hold = env.sim.action_of(env.sim.joint_pos())
    done = torch.zeros(episodes, dtype=torch.bool)
    success, fell = torch.zeros_like(done), torch.zeros_like(done)
    rested, rekicked = torch.zeros_like(done), torch.zeros_like(done)
    path, forces, settled = [], [], []
    for _ in range(steps):
        path.append(torch.where(done[:, None], torch.nan, env.sim.body_state(OBJECT)[:, :3]))
        result = env.step(hold if policy is None else policy.act(obs))
        obs = result.obs
        ended = result.terminated | result.truncated
        # Measured before any reset this step could affect: envs that just ended were reset inside `step`, so skip.
        live = ~done & ~ended
        force = env.sim.robot_contact_force(allowed_bodies=(OBJECT,))
        forces.append(torch.where(live, force, torch.nan))
        speed = env.sim.body_state(OBJECT)[:, 7:10].norm(dim=-1)
        at_rest = live & (speed < REST_SPEED)
        rekicked |= rested & live & (speed > REKICK_SPEED)
        rested |= at_rest
        settled.append(env.sim.joint_vel().norm(dim=-1)[at_rest])
        episode = result.info.get("episode")
        for k, i in enumerate(ended.nonzero().squeeze(-1).tolist()):
            if not done[i]:
                success[i], fell[i], done[i] = bool(episode["success"][k]), bool(episode["fell"][k]), True
    env.close()
    return Rollout(start, torch.stack(path), success, fell, torch.stack(forces), torch.cat(settled), rekicked)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoints", nargs="+", metavar="NAME=CHECKPOINT")
    parser.add_argument("--rig", action="store_true", help="under the SO-101 rig's domain randomisation")
    parser.add_argument("--episodes", type=int, default=256)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--backend", default="mujoco", help="simulator backend (on the CPU), e.g. mjwarp")
    args = parser.parse_args()
    task_kwargs = {"randomisation": SO101_RIG_RANDOMISATION} if args.rig else {}
    policies: dict[str, MLPPolicy | None] = {"hold still": None}
    for spec in args.checkpoints:
        name, path = spec.split("=", 1)
        policies[name] = MLPPolicy.load(path)[0]

    conditions = "rig randomisation" if args.rig else "nominal sim"
    for steps in (150, 200):
        print(f"\n=== {steps / 50:.0f} s episodes, {args.episodes} starts (seed {args.seed}), {conditions} ===")
        held = run(None, steps, args.episodes, args.seed, task_kwargs, args.backend)
        position, velocity = held.start[:, :2], held.start[:, 7:9]
        toward = (position * velocity).sum(-1) < 0
        bearing = torch.atan2(position[:, 1], position[:, 0]) * 180 / math.pi
        groups = {"toward base": toward, "away": ~toward, "left >30deg": bearing > 30, "right <-30deg": bearing < -30}
        print(
            f"{'policy':12s} {'rest':>5s} {'moving':>6s} {'fell':>5s} {'untouched':>9s} | "
            + " ".join(f"{g:>13s}" for g in groups)
            + "   (groups: fell / fell untouched)"
        )
        for name, policy in policies.items():
            rollout = (
                held if policy is None else run(policy, steps, args.episodes, args.seed, task_kwargs, args.backend)
            )
            deviation = (rollout.path - held.path).norm(dim=-1).nan_to_num(0).amax(0)
            untouched = rollout.fell & (deviation < 0.002)
            moving = ~rollout.success & ~rollout.fell
            cells = " ".join(
                f"{rollout.fell[m].float().mean():5.0%} / {untouched[m].float().mean():4.0%}" for m in groups.values()
            )
            print(
                f"{name:12s} {rollout.success.float().mean():5.0%} {moving.float().mean():6.0%} "
                f"{rollout.fell.float().mean():5.0%} {untouched.float().mean():9.0%} | {cells}"
            )
            if policy is None:
                continue
            force = rollout.contact_force[~rollout.contact_force.isnan()]
            touching = force[force > 0]
            line = f"{'':12s} non-object contact in {(force > 0).float().mean():.0%} of steps"
            if len(touching):
                line += (
                    f"; force when touching: median {touching.median():.1f} N, p90 {touching.quantile(0.9):.1f} N, "
                    f"max {touching.max():.0f} N"
                )
            print(line)
            settled = rollout.settled_arm_speed
            if steps == 200 and len(settled):
                print(
                    f"{'':12s} arm with the object at rest: mean {settled.mean():.2f} rad/s, p90 "
                    f"{settled.quantile(0.9):.2f}, over 1 rad/s {(settled > 1).float().mean():.0%}; resting object set "
                    f"moving again in {rollout.rekicked.float().mean():.0%} of episodes"
                )


if __name__ == "__main__":
    main()
