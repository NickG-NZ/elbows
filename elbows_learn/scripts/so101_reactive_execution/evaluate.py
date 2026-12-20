"""Replay identical reaches and rolls for nominal playback, a switched catch-roll baseline and learned executors.

    uv run python elbows_learn/scripts/so101_reactive_execution/evaluate.py --episodes 64 \
        --catch runs/catch_roll/warp_v9/v9-16k-s0/policy.pt [NAME=CHECKPOINT ...]

The hand-coded switch uses observed speed and the goal, never the scenario or launch tick.
The bounded variant clips its corrections to 0.1 action units per joint. The goal-blind
variant applies the same switch to every fast roll, even intended tray deliveries.
Response is the first measured joint difference > 0.02 rad versus the same policy on the matched
undisturbed reach. Only report this on saves (same goal as still). Nonresponses have no latency.
"""

from __future__ import annotations

import argparse

import torch
from elbows_learn.rl import MLPPolicy
from elbows_sim.tasks.so101_catch_roll import RandomisationConfig
from elbows_sim.tasks.so101_reactive_execution import SCENARIOS, So101ReactiveExecution
from torch import Tensor

from elbows_sim import TaskEnv, make_sim

BASELINES = ("nominal", "switch", "bounded", "goal-blind")


@torch.no_grad()
def run(
    task: So101ReactiveExecution,
    env: TaskEnv,
    seed: int,
    policy: MLPPolicy | None,
    mode: str,
) -> tuple[dict[str, Tensor], Tensor, Tensor]:
    obs = env.reset(seed=seed)
    launch = task.launch.clone()
    response_start = torch.full_like(launch, -1)
    base_dim = task.catch_roll_dim
    trajectory = []
    for step in range(task.max_episode_steps):
        trajectory.append(env.sim.joint_pos().clone())
        x = obs["policy"]
        action = x[:, base_dim : base_dim + task.num_joints]
        if mode in BASELINES and policy is not None:
            base = x[:, :base_dim].clone()
            base[:, -4] = 0  # v9 was trained with hidden mass
            speed = base[:, 3 * task.num_joints + 6 : 3 * task.num_joints + 9].norm(dim=-1)
            trigger = ((x[:, -1] == 0) | (mode == "goal-blind")) & (speed > 0.2) & (response_start < 0)
            response_start[trigger] = step
            active = (response_start >= 0) & (step - response_start < 100)
            intercept = policy.act({"policy": base})
            if mode == "bounded":
                intercept = action + (intercept - action).clamp(-0.1, 0.1)
            action = torch.where(active[:, None], intercept, action)
        elif policy is not None:
            action = policy.act(obs)
        result = env.step(action)
        if result.truncated.any():
            raise RuntimeError("Simulator failure invalidated the paired evaluation")
        obs = result.obs
    return result.info["episode"], torch.stack(trajectory), launch


def evaluate(episodes: int, seed: int, delayed: bool, policies: dict[str, MLPPolicy | None]) -> None:
    config = RandomisationConfig(action_delay=(0.005, 0.03), object_delay=(0.02, 0.08)) if delayed else None
    task = So101ReactiveExecution(randomisation=config)
    env = TaskEnv(task, make_sim("mujoco", task.scene, episodes, "cpu"))
    print(f"{episodes} matched starts per scenario, seed {seed}, delayed={delayed}")
    print("policy            case     success   object    reach    touch  invalid  RMSE(rad)   responses  median(ms)")
    try:
        for name, policy in policies.items():
            success = {}
            for case in SCENARIOS:
                task.scenario = case
                metrics, measured, launch = run(task, env, seed, policy, name)
                success[case] = metrics["success"].bool()
                response = ""
                if case == "still":
                    clean = measured
                if case == "save":
                    ticks = torch.arange(len(measured))[:, None] - launch
                    changed = (measured - clean).abs().amax(-1) > 0.02
                    first = ticks.masked_fill(~changed | (ticks < 0), len(measured)).amin(0)
                    latency = first[first < len(measured)] * env.spec.control_dt * 1000
                    response = f"{len(latency):8d}/{episodes}"
                    if len(latency):
                        response += f"{latency.median():12.0f}"
                rates = [metrics[k].mean() for k in ("success", "object_goal", "reach", "touched", "invalid_contact")]
                print(
                    f"{name:17s} {case:7s}"
                    + "".join(f"{v:9.1%}" for v in rates)
                    + f"{metrics['tracking_rmse'].mean():11.4f} {response}",
                    flush=True,
                )
            print(f"  Both goals on the same roll: {(success['save'] & success['pass']).float().mean():.1%}")
    finally:
        env.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--episodes", type=int, default=64)
    parser.add_argument("--seed", type=int, default=31)
    parser.add_argument("--delayed", action="store_true")
    parser.add_argument("--catch", help="catch-roll v9 checkpoint for the switched baseline")
    parser.add_argument("policies", nargs="*", help="NAME=CHECKPOINT")
    args = parser.parse_args()
    if args.episodes <= 0:
        parser.error("--episodes must be positive")
    torch.set_num_threads(1)
    policies: dict[str, MLPPolicy | None] = {"nominal": None}
    if args.catch:
        catch = MLPPolicy.load(args.catch)[0]
        policies.update(dict.fromkeys(BASELINES[1:], catch))
    for entry in args.policies:
        name, sep, path = entry.partition("=")
        if not sep or not name or name in BASELINES or name in policies:
            parser.error(f"expected unique NAME=CHECKPOINT entries, reserved names are {BASELINES}")
        policies[name] = MLPPolicy.load(path)[0]
    evaluate(args.episodes, args.seed, args.delayed, policies)


if __name__ == "__main__":
    main()
