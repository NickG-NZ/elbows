"""The deploy controller: same observation as the sim, targets kept within reach of robotd's command."""

import numpy as np
import pytest
import torch
from elbows_learn.deploy import PolicyController
from elbows_learn.recipes import RECIPES
from elbows_learn.rl import MLPPolicy
from elbows_learn.rl.ppo import ActorCritic

from elbows_sim import make


def _checkpoint(tmp_path, recipe_name="so101_pose_ppo_smoke"):
    recipe = RECIPES[recipe_name]
    env = make(recipe.task, num_envs=1, **recipe.task_kwargs)
    obs_dim = env.spec.observations["policy"].shape[0]
    action_dim = env.spec.action_dim
    env.close()
    torch.manual_seed(0)
    path = tmp_path / "policy.pt"
    MLPPolicy(ActorCritic(obs_dim, action_dim, (16,))).save(path, recipe=recipe.to_dict())
    return path


def test_observation_matches_the_sims(tmp_path):
    controller = PolicyController(_checkpoint(tmp_path))
    env = make("so101_pose", num_envs=1, seed=3)
    env.reset()
    positions = env.sim.joint_pos()
    env.sim.set_joint_state(torch.tensor([0]), positions, torch.zeros_like(positions))
    controller.set_target(env.task.target[0].numpy())
    controller.view.positions[:] = positions
    controller.view.velocities.zero_()
    from_robot = controller.task.observe(controller.view)["policy"]
    torch.testing.assert_close(from_robot, env.task.observe(env.sim)["policy"])
    env.close()


def test_targets_stay_within_max_step_of_the_command(tmp_path):
    controller = PolicyController(_checkpoint(tmp_path), max_step=0.02)
    controller.set_target(controller.random_target(0))
    commanded = np.zeros(len(controller.joints), dtype=np.float32)
    for _ in range(5):
        targets = controller.targets(commanded, commanded, controller.control_dt)
        assert np.all(np.abs(targets - commanded) <= 0.02 + 1e-6)
        assert np.all(targets >= controller.lower)
        assert np.all(targets <= controller.upper)
        commanded = targets


def test_refuses_bad_targets_and_tasks(tmp_path):
    controller = PolicyController(_checkpoint(tmp_path))
    with pytest.raises(ValueError):
        controller.set_target(np.zeros(3))
    with pytest.raises(ValueError):
        controller.set_target(controller.upper + 0.5)
    with pytest.raises(ValueError, match="joint state alone"):
        PolicyController(_checkpoint(tmp_path, "so101_dance_ppo_smoke"))
