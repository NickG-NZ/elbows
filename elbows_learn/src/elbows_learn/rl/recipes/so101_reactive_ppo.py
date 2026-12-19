"""PPO on elbows_sim's `so101_reactive`: one privileged-state teacher across reactive scenarios (rolling cylinders and
spheres, tipping poles, bottles and blocks) and contrast cases that need no response (wobbles that settle, objects at
rest), with no task label or goal in the observation. Plan: the reactive policy plan in .notes/research/overview.md;
results: .notes/research/rl-policies.md.

    uv run elbows-learn train so101_reactive_ppo_v3

v1 and v2 (cylinders only, falling poles far from or near the gripper) are reproducible at commit 856cb17.
"""

import dataclasses

from elbows_sim.tasks.so101_reactive import ScenarioConfig

from .base import Recipe
from .so101_catch_roll_ppo import SO101_CATCH_ROLL_PPO_V9

_V9_TASK = SO101_CATCH_ROLL_PPO_V9.task_kwargs
# catch-roll v9's settings with proximity_reward off: it paid for the gripper being near any object, a reason to reach
# for objects that need nothing.
_REWARD = dataclasses.replace(_V9_TASK["reward"], proximity_reward=0.0)


def _recipe(name: str, description: str, weights: dict[str, float]) -> Recipe:
    return dataclasses.replace(
        SO101_CATCH_ROLL_PPO_V9,
        name=name,
        task="so101_reactive",
        description=description,
        task_kwargs={**_V9_TASK, "reward": _REWARD, "scenarios": ScenarioConfig(weights=weights)},
    )


# v3: every scenario over three shapes. Rolls are catch-roll v9's cylinders or spheres; standing objects (tipping,
# wobbling or at rest) are cylinders or boxes 12-60 cm tall and 2-8 cm wide, starting 8-14 cm from the gripper; objects
# at rest also lie as cylinders, flat blocks or spheres.
SO101_REACTIVE_PPO_V3 = _recipe(
    "so101_reactive_ppo_v3",
    "SO-101 stops rolling cylinders and spheres and catches tipping poles, bottles and blocks, leaving wobbles and "
    "objects at rest alone; one policy, on Warp.",
    {"roll": 0.4, "tip": 0.4, "wobble": 0.1, "still": 0.1},
)
SO101_REACTIVE_TIP_PPO_V3 = _recipe(
    "so101_reactive_tip_ppo_v3",
    "so101_reactive_ppo_v3's tipping objects and wobbles only.",
    {"tip": 0.8, "wobble": 0.2},
)
SO101_REACTIVE_ROLL_PPO_V3 = _recipe(
    "so101_reactive_roll_ppo_v3",
    "so101_reactive_ppo_v3's rolls and objects at rest only.",
    {"roll": 0.8, "still": 0.2},
)
