"""Early PPO experiment for checking basic joint control on the SO-101.

The deployment adapter remains available for existing checkpoints. The task scores joint
tracking only. A successful episode says nothing about collision avoidance.
"""

from ..ppo import PPOConfig
from .base import Recipe

SO101_POSE_PPO = Recipe(
    name="so101_pose_ppo",
    deployment_adapter="so101_pose",
    task="so101_pose",
    description="Basic joint-control learning test from a fixed start with simulated servo lag.",
    num_envs=64,
    # Give the fitted servos four seconds to approach each target.
    task_kwargs={"actuators": "actuators_robotd.toml", "max_episode_steps": 200, "observe_previous_action": True},
    ppo=PPOConfig(
        total_steps=5_000_000,
        rollout_steps=32,
        epochs=5,
        minibatches=4,
        lr=3e-4,
        gamma=0.99,
        hidden=(128, 128),
        init_log_std=-1.0,  # actions are target positions; start with modest exploration
        eval_every=120,  # ~20 evaluations over the run
        patience=8,  # stop after ~1M steps without a better evaluation
    ),
)

SO101_POSE_PPO_SMOKE = Recipe(
    name="so101_pose_ppo_smoke",
    deployment_adapter="so101_pose",
    task="so101_pose",
    description="Short pipeline check for the joint-control experiment (50k steps).",
    num_envs=16,
    task_kwargs={"max_episode_steps": 50},
    eval_episodes=4,
    ppo=PPOConfig(total_steps=50_000, hidden=(64, 64), init_log_std=-1.0),
)
