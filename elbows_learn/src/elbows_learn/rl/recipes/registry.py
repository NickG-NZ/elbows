"""All recipes, by name. Add a module per task (or family of tasks) and register its recipes here."""

from .base import Recipe
from .reach_ppo import REACH_PPO, REACH_PPO_SMOKE
from .so101_catch_roll_ppo import (
    SO101_CATCH_ROLL_PPO,
    SO101_CATCH_ROLL_PPO_SMOKE,
    SO101_CATCH_ROLL_PPO_V2,
    SO101_CATCH_ROLL_PPO_V3,
    SO101_CATCH_ROLL_PPO_V4,
    SO101_CATCH_ROLL_PPO_V5,
    SO101_CATCH_ROLL_PPO_V6,
    SO101_CATCH_ROLL_PPO_V7,
    SO101_CATCH_ROLL_PPO_V8,
    SO101_CATCH_ROLL_PPO_V9,
    SO101_CATCH_ROLL_PPO_V10,
    SO101_CATCH_ROLL_PPO_V11,
)
from .so101_dance_ppo import SO101_DANCE_PPO, SO101_DANCE_PPO_SMOKE
from .so101_pose_ppo import SO101_POSE_PPO, SO101_POSE_PPO_SMOKE
from .so101_reactive_execution_ppo import SO101_REACTIVE_EXECUTION_PPO
from .so101_reactive_ppo import SO101_REACTIVE_PPO_V3, SO101_REACTIVE_ROLL_PPO_V3, SO101_REACTIVE_TIP_PPO_V3
from .so101_tracking_ppo import SO101_TRACKING_PPO

RECIPES: dict[str, Recipe] = {
    r.name: r
    for r in (
        REACH_PPO,
        REACH_PPO_SMOKE,
        SO101_CATCH_ROLL_PPO,
        SO101_CATCH_ROLL_PPO_SMOKE,
        SO101_CATCH_ROLL_PPO_V2,
        SO101_CATCH_ROLL_PPO_V3,
        SO101_CATCH_ROLL_PPO_V4,
        SO101_CATCH_ROLL_PPO_V5,
        SO101_CATCH_ROLL_PPO_V6,
        SO101_CATCH_ROLL_PPO_V7,
        SO101_CATCH_ROLL_PPO_V8,
        SO101_CATCH_ROLL_PPO_V9,
        SO101_CATCH_ROLL_PPO_V10,
        SO101_CATCH_ROLL_PPO_V11,
        SO101_DANCE_PPO,
        SO101_DANCE_PPO_SMOKE,
        SO101_POSE_PPO,
        SO101_POSE_PPO_SMOKE,
        SO101_REACTIVE_PPO_V3,
        SO101_REACTIVE_EXECUTION_PPO,
        SO101_REACTIVE_ROLL_PPO_V3,
        SO101_REACTIVE_TIP_PPO_V3,
        SO101_TRACKING_PPO,
    )
}
