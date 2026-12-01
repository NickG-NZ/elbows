"""The deploy controller: same observation as the sim, targets kept within reach of robotd's command."""

import numpy as np
import pytest
import torch
from elbows_learn.deploy import PolicyController
from elbows_learn.recipes import RECIPES
from elbows_learn.rl import MLPPolicy
from elbows_learn.rl.ppo import ActorCritic

from elbows_sim import make


def _checkpoint(tmp_path, recipe="so101_pose_ppo_smoke"):
    r = RECIPES[recipe]
    env = make(r.task, num_envs=1, **r.task_kwargs)
    obs_dim, act_dim = env.spec.observations["policy"].shape[0], env.spec.action_dim
    env.close()
    torch.manual_seed(0)
    path = tmp_path / "policy.pt"
    MLPPolicy(ActorCritic(obs_dim, act_dim, (16,))).save(path, recipe=r.to_dict())
    return path


def test_observation_matches_the_sims(tmp_path):
    ctl = PolicyController(_checkpoint(tmp_path))
    env = make("so101_pose", num_envs=1, seed=3)
    env.reset()
    q = env.sim.joint_pos()
    env.sim.set_joint_state(torch.tensor([0]), q, torch.zeros_like(q))
    ctl.set_target(env.task.target[0].numpy())
    ctl.view.q[:] = q
    ctl.view.qd.zero_()
    torch.testing.assert_close(ctl.task.observe(ctl.view)["policy"], env.task.observe(env.sim)["policy"])
    env.close()


def test_targets_stay_within_max_step_of_the_command(tmp_path):
    ctl = PolicyController(_checkpoint(tmp_path), max_step=0.02)
    ctl.set_target(ctl.random_target(0))
    q = np.zeros(len(ctl.joints), dtype=np.float32)
    for _ in range(5):
        t = ctl(q, q, ctl.control_dt)
        assert np.all(np.abs(t - q) <= 0.02 + 1e-6)
        assert np.all(t >= ctl.lo) and np.all(t <= ctl.hi)
        q = t


def test_refuses_bad_targets_and_tasks(tmp_path):
    ctl = PolicyController(_checkpoint(tmp_path))
    with pytest.raises(ValueError):
        ctl.set_target(np.zeros(3))
    with pytest.raises(ValueError):
        ctl.set_target(ctl.hi + 0.5)
    with pytest.raises(ValueError, match="joint state alone"):
        PolicyController(_checkpoint(tmp_path, "so101_dance_ppo_smoke"))
