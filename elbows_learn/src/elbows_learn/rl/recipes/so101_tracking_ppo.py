"""SO-101 nominal motion following, initialised from servo feedforward before PPO."""

from elbows_sim.tasks.so101_tracking import MOTION_DIM

from ..ppo import PPOConfig
from .base import Recipe

SO101_TRACKING_PPO = Recipe(
    name="so101_tracking_ppo",
    task="so101_tracking",
    description="Follow free-space arm and gripper motions at 50 Hz.",
    backend="mjwarp",
    num_envs=4096,
    eval_episodes=128,
    ppo=PPOConfig(
        total_steps=200_000_000,
        max_minutes=3,
        rollout_steps=24,
        epochs=2,
        minibatches=8,
        init_log_std=-3.0,
        lr=2e-5,
        target_kl=0.01,
        max_grad_norm=0.1,
        hidden=(256, 128),
        motion_dim=MOTION_DIM,
        imitation_updates=2000,
        freeze_imitation_norm=True,
        imitation_coef=10.0,
    ),
)
