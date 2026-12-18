import dataclasses

import torch
from elbows_learn.rl import train_ppo
from elbows_learn.rl.recipes import RECIPES

from elbows_sim import TASKS, TaskEnv, available_backends, make_sim


def test_recipes_point_at_real_tasks_and_names_match():
    for name, r in RECIPES.items():
        assert r.name == name
        assert r.task in TASKS, f"{name}: unknown task {r.task!r}"


def test_every_recipe_runs_one_iteration():
    """Each recipe builds its env and completes one PPO iteration (budget shrunk to keep this fast)."""
    for r in RECIPES.values():
        if r.backend not in available_backends():
            continue
        num_envs = 4
        ppo = dataclasses.replace(r.ppo, total_steps=num_envs * r.ppo.rollout_steps)
        torch.manual_seed(0)
        task = TASKS[r.task](**r.task_kwargs)
        env = TaskEnv(task, make_sim(r.backend, task.scene, num_envs=num_envs))
        rows = []
        policy = train_ppo(env, ppo, rows.append).policy
        assert len(rows) == 1
        assert policy.act(env.reset(seed=0)).shape == (num_envs, env.spec.action_dim)
        env.close()


def test_catch_roll_checkpoint_and_flat_overrides():
    recipe = RECIPES["so101_catch_roll_ppo_v8"]
    saved = recipe.checkpoint_metadata()["recipe"]["task_kwargs"]
    task = TASKS[recipe.task](**saved, contact_penalty=0.4)
    assert task.reward_config.contact_penalty == 0.4
    assert task.reward_config.still_arm_speed == 0.2
    assert task.reward_config.approach_reward == 10.0
    assert task.randomisation.object_friction == (0.2, 1.0)
    assert task.object_delay_steps == (1, 4)
    assert recipe.task_kwargs["reward"].contact_penalty == 0.2
