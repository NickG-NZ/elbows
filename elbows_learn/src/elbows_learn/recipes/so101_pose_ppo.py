"""PPO on elbows_sim's `so101_pose`: drive every joint of the SO-101 to a random target pose, from state.

The first policy meant for the real arm: its observation (joint positions, velocities and the target)
is all robotd reports, so `elbows-learn deploy` can run it on the robot (see `elbows_learn.deploy`).

    uv run elbows-learn train so101_pose_ppo
"""

from ..rl import PPOConfig
from .base import Recipe

SO101_POSE_PPO = Recipe(
    name="so101_pose_ppo",
    task="so101_pose",
    description="SO-101 to a random joint pose, from state. Deployable with `elbows-learn deploy`.",
    num_envs=64,
    ppo=PPOConfig(
        total_steps=5_000_000,
        rollout_steps=32,
        epochs=5,
        minibatches=4,
        lr=3e-4,
        gamma=0.99,
        hidden=(128, 128),
        init_log_std=-1.0,  # actions are target positions; start with modest exploration
    ),
)

SO101_POSE_PPO_SMOKE = Recipe(
    name="so101_pose_ppo_smoke",
    task="so101_pose",
    description="Pipeline smoke test: 50k steps, short episodes. Does not solve the task.",
    num_envs=16,
    task_kwargs={"max_episode_steps": 50},
    eval_episodes=4,
    ppo=PPOConfig(total_steps=50_000, hidden=(64, 64), init_log_std=-1.0),
)
