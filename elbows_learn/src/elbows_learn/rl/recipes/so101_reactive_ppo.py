"""PPO on elbows_sim's `so101_reactive`: one privileged-state teacher across reactive scenarios (rolling cylinders,
falling poles) and contrast cases that need no response (wobbles that settle, objects at rest), with no task label or
goal in the observation. Plan: the reactive policy plan in .notes/research/overview.md; results:
.notes/research/rl-policies.md.

    uv run elbows-learn train so101_reactive_ppo_v1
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


# Falling poles alone: the single-task teacher to compare the multi-task one against.
SO101_REACTIVE_POLE_PPO_V1 = _recipe(
    "so101_reactive_pole_ppo_v1",
    "SO-101 catches falling poles (25-60 cm) from privileged state, with wobbling poles that need nothing; on Warp.",
    {"pole": 0.8, "wobble": 0.2},
)

# Rolls alone, under the reactive task's reward: the roll teacher to compare against.
SO101_REACTIVE_ROLL_PPO_V1 = _recipe(
    "so101_reactive_roll_ppo_v1",
    "catch-roll v9 under the reactive task's reward, with objects at rest that need nothing; on Warp.",
    {"roll": 0.8, "still": 0.2},
)

# One policy for rolls and falling poles, with both kinds of contrast case.
SO101_REACTIVE_PPO_V1 = _recipe(
    "so101_reactive_ppo_v1",
    "SO-101 stops rolls and catches falling poles, leaving wobbles and objects at rest alone; one policy, on Warp.",
    {"roll": 0.4, "pole": 0.4, "wobble": 0.1, "still": 0.1},
)

# v1: no policy caught a falling pole (all at the held arm's ~5%). Poles 15-28 cm from the base, off to the side, pass
# 30 deg in ~0.5 s, and the gripper got within 4 cm of the pole before it passed 60 deg in only 12% of episodes, at
# the joints' 4 rad/s limit: out of reach in time. v2 starts poles (falling and wobbling) 7-12 cm from where the
# gripper hangs in the ready pose, as if the arm were working near a pole that starts to tip.
_NEAR_POLES = {"pole_near_gripper": (0.07, 0.12)}


def _recipe_v2(base: Recipe, name: str, description: str, ppo_changes: dict | None = None) -> Recipe:
    scenarios = dataclasses.replace(base.task_kwargs["scenarios"], **_NEAR_POLES)
    return dataclasses.replace(
        base,
        name=name,
        description=description,
        task_kwargs={**base.task_kwargs, "scenarios": scenarios},
        ppo=dataclasses.replace(base.ppo, **(ppo_changes or {})),
    )


SO101_REACTIVE_POLE_PPO_V2 = _recipe_v2(
    SO101_REACTIVE_POLE_PPO_V1,
    "so101_reactive_pole_ppo_v2",
    "so101_reactive_pole_ppo_v1 with poles starting 7-12 cm from the gripper.",
)
# v1's action noise collapsed to ~0.01 within 20 minutes; this variant keeps a larger entropy bonus.
SO101_REACTIVE_POLE_PPO_V2_ENTROPY = _recipe_v2(
    SO101_REACTIVE_POLE_PPO_V1,
    "so101_reactive_pole_ppo_v2_entropy",
    "so101_reactive_pole_ppo_v2 with an entropy bonus of 0.005 (v1: 0.001).",
    {"ent_coef": 0.005},
)
SO101_REACTIVE_PPO_V2 = _recipe_v2(
    SO101_REACTIVE_PPO_V1,
    "so101_reactive_ppo_v2",
    "so101_reactive_ppo_v1 with poles starting 7-12 cm from the gripper.",
)
