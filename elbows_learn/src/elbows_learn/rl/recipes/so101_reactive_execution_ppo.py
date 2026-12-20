"""State-based PPO for a reach with optional mid-motion interception, on MuJoCo Warp."""

from dataclasses import replace

from .base import Recipe
from .so101_catch_roll_ppo import SO101_CATCH_ROLL_PPO_V9

SO101_REACTIVE_EXECUTION_PPO = Recipe(
    name="so101_reactive_execution_ppo",
    task="so101_reactive_execution",
    description="Execute a reach and either stop a rolling cylinder or let it reach the tray.",
    backend="mjwarp",
    num_envs=4096,
    eval_episodes=128,
    ppo=replace(SO101_CATCH_ROLL_PPO_V9.ppo, max_minutes=10),
)
