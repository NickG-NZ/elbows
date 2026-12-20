"""SO-101 nominal motion following, initialised from servo feedforward before PPO."""

from dataclasses import replace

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

# Keep the constant-supervision baseline reproducible. With 4,096 worlds this gives
# 120 iterations of fading guidance followed by 240 iterations of pure tool-pose PPO.
SO101_TRACKING_TOKEN_PPO = replace(
    SO101_TRACKING_PPO,
    name="so101_tracking_token_ppo",
    description="Decode a plan token at 50 Hz and fine-tune on measured gripper outcomes after fading imitation.",
    task_kwargs={"outcome_only": True},
    ppo=replace(
        SO101_TRACKING_PPO.ppo,
        total_steps=360 * 4096 * 24,
        max_minutes=None,
        imitation_fade_iterations=120,
        lr=1e-7,
        critic_lr=2e-5,
    ),
)
