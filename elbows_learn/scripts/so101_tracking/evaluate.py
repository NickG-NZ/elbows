"""Score distinct, full held-out motions and transfer to the original undisturbed reach.

    uv run python elbows_learn/scripts/so101_tracking/evaluate.py --seed 31 --episodes 64 \
        imitation=RUN/policy_imitation.pt ppo=RUN/policy.pt

The defaults generate a fresh motion bank and replay the same clips for every controller.
The reach uses the original cubic reference, deadlines, cylinder and success test.
"""

from __future__ import annotations

import argparse

import torch
from elbows_learn.rl import MLPPolicy
from elbows_sim.evaluate import evaluate
from elbows_sim.tasks.so101_motions import FAMILIES
from elbows_sim.tasks.so101_reactive_execution import So101ReactiveExecution
from elbows_sim.tasks.so101_tracking import HISTORY, PREVIEW, So101Tracking
from torch import Tensor

from elbows_sim import TaskEnv, make_sim


class Playback:
    def __init__(self, env: TaskEnv, feedforward: bool):
        self.env = env
        self.feedforward = feedforward

    def reset(self, env_ids: Tensor | None = None) -> None:
        pass

    def act(self, obs: dict[str, Tensor]) -> Tensor:
        if self.feedforward:
            return obs["expert"]
        task = self.env.task
        return self.env.sim.action_of(task.bank.reference[task.clip, task.tick + 1, :6])


@torch.no_grad()
def clean_reach(env: TaskEnv, seed: int, name: str, policy: MLPPolicy | None) -> dict[str, float]:
    """Translate a cubic plan to the tracking observation without giving the actor cylinder state."""
    task, sim = env.task, env.sim
    env.reset(seed=seed)
    dt = sim.control_dt
    # Sample once at reset. Centred differences provide qdot for the actor and qddot for feedforward.
    path = torch.stack([task.reference(i) for i in range(-1, task.max_episode_steps + max(PREVIEW) + 2)])
    velocity = (path[2:] - path[:-2]) / (2 * dt)
    motion = torch.cat([path[1:-1], velocity], -1)
    servos = [task.scene.robot.actuators[joint] for joint in task.scene.actuated_joints]
    omega = torch.tensor([s.response_frequency for s in servos])
    damping = torch.tensor([s.response_damping for s in servos])
    command = path[1:-1] + 2 * damping * velocity / omega + path.diff(n=2, dim=0) / (dt * omega).square()
    history = None
    offsets = torch.tensor(PREVIEW)
    for tick in range(task.max_episode_steps):
        if policy is None:
            action = sim.action_of(command[tick] if name == "feedforward" else path[tick + 2])
        else:
            state = torch.cat([sim.joint_pos(), sim.joint_vel(), task.previous_action], -1)[:, None]
            history = state.expand(-1, HISTORY, -1) if history is None else torch.cat([state, history[:, :-1]], 1)
            preview = motion[tick + offsets].transpose(0, 1)
            action = policy.act({"policy": torch.cat([preview.flatten(1), history.flatten(1)], 1)})
        result = env.step(action)
        if result.truncated.any():
            raise RuntimeError("Simulator failure invalidated the paired evaluation")
    return {k: v.float().mean().item() for k, v in result.info["episode"].items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--episodes", type=int, default=64)
    parser.add_argument("--seed", type=int, default=31)
    parser.add_argument("policies", nargs="*", help="NAME=CHECKPOINT")
    args = parser.parse_args()
    if not 1 <= args.episodes <= 128:
        parser.error("choose 1 to 128 distinct motions per family")
    torch.set_num_threads(1)
    policies: dict[str, MLPPolicy | None] = {"playback": None, "feedforward": None}
    for entry in args.policies:
        name, sep, path = entry.partition("=")
        if not sep or not name or name in policies:
            parser.error("expected unique NAME=CHECKPOINT entries")
        policies[name] = MLPPolicy.load(path)[0]

    print(f"{args.episodes} full motions per family, seed {args.seed}")
    print("controller       family         success  finished  contact   rad RMS    mm RMS   deg RMS")
    for family in FAMILIES:
        task = So101Tracking(family=family, motion_seed=args.seed, random_start=False)
        env = TaskEnv(task, make_sim("mujoco", task.scene, args.episodes, "cpu"))
        try:
            for name, policy in policies.items():
                controller = policy or Playback(env, name == "feedforward")
                stats, _ = evaluate(env, controller, args.episodes, seed=args.seed)
                if stats["sim_failed"]:
                    raise RuntimeError("Simulator failure invalidated the paired evaluation")
                print(
                    f"{name:17s}{family:12s} {stats['success']:8.1%} {stats['finished']:9.1%}"
                    f" {stats['contact']:8.1%} {stats['joint_rmse']:9.4f} {stats['hand_mm']:9.2f}"
                    f" {stats['rotation_deg']:9.2f}",
                    flush=True,
                )
        finally:
            env.close()

    reach = So101ReactiveExecution(scenario="still")
    env = TaskEnv(reach, make_sim("mujoco", reach.scene, args.episodes, "cpu"))
    try:
        print("controller       original reach   success   touched   rad RMS")
        for name, policy in policies.items():
            stats = clean_reach(env, args.seed, name, policy)
            print(
                f"{name:17s}                {stats['success']:8.1%} {stats['touched']:9.1%}"
                f" {stats['tracking_rmse']:9.4f}",
                flush=True,
            )
    finally:
        env.close()


if __name__ == "__main__":
    main()
