"""so101_reactive: scenario mixing, pole starts, the empty goal slot and outcomes with the arm held still."""

import math

import pytest
import torch
from elbows_sim.tasks.so101_catch_roll import OBJECT, body_z_axis
from elbows_sim.tasks.so101_reactive import POLE, SCENARIOS, So101Reactive, standing_pole_state

from elbows_sim import TaskEnv, make_sim

N = 16


def make_env(weights: dict[str, float], seed: int = 0) -> TaskEnv:
    task = So101Reactive(max_episode_steps=150, scenarios={"weights": weights}, still_arm_speed=0.2)
    return TaskEnv(task, make_sim("mujoco", task.scene, num_envs=N, device="cpu"), seed=seed)


def hold(env: TaskEnv) -> dict[str, torch.Tensor]:
    """Hold the start pose until every env's first episode ends; first episodes' metrics."""
    action = env.sim.action_of(env.sim.joint_pos())
    done = torch.zeros(N, dtype=torch.bool)
    outcome: dict[str, torch.Tensor] = {}
    while not done.all():
        result = env.step(action)
        episode = result.info.get("episode")
        for k, i in enumerate((result.terminated | result.truncated).nonzero().squeeze(-1).tolist()):
            if not done[i]:
                for key, values in episode.items():
                    outcome.setdefault(key, torch.zeros(N))[i] = values[k]
                done[i] = True
    return outcome


def test_standing_pole_state_rests_on_its_rim_with_the_given_tilt():
    n = 5
    radius, half_length = torch.full((n,), 0.015), torch.full((n,), 0.2)
    tilt = torch.linspace(0.0, 0.3, n)
    heading = torch.linspace(-math.pi, math.pi, n)
    state = standing_pole_state(torch.zeros(n, 2), heading, tilt, torch.zeros(n), radius, half_length)
    axis = body_z_axis(state[:, 3:7])
    torch.testing.assert_close(axis[:, 2], tilt.cos(), atol=1e-6, rtol=0)
    # The foot's lowest rim point touches the table at the pivot.
    lowest = state[:, 2] - half_length * tilt.cos() - radius * tilt.sin()
    torch.testing.assert_close(lowest, torch.zeros(n), atol=1e-6, rtol=0)


def test_observation_appends_an_empty_goal_slot():
    env = make_env({name: 1.0 for name in SCENARIOS})
    obs = env.reset(seed=0)["policy"]
    assert obs.shape == (N, env.spec.observations["policy"].shape[0])
    assert torch.all(obs[:, -env.task.scenarios.goal_size :] == 0)
    assert len(env.task.scenario.unique()) > 1
    env.close()


@pytest.mark.parametrize(("scenario", "fell"), [("still", False), ("wobble", False), ("pole", True)])
def test_held_arm_outcomes(scenario: str, fell: bool):
    """Untouched, objects at rest stay put, wobbles (nearly always) settle upright, and most falling poles fall."""
    env = make_env({scenario: 1.0})
    env.reset(seed=0)
    outcome = hold(env)
    if fell:
        assert outcome["fell"].mean() > 0.8
        assert (env.task.scenario == POLE).all()
    else:
        # A wobble rarely falls after rocking back onto its other side.
        assert outcome["fell"].mean() <= 0.1
        assert outcome["object_rest"].mean() >= 0.9
        assert outcome["false_intervention"].mean() <= 0.1
    env.close()


def test_pole_falls_toward_its_tilt():
    env = make_env({"pole": 1.0})
    env.reset(seed=1)
    start = body_z_axis(env.sim.body_state(OBJECT)[:, 3:7])[:, :2]
    action = env.sim.action_of(env.sim.joint_pos())
    for _ in range(10):
        env.step(action)
    later = body_z_axis(env.sim.body_state(OBJECT)[:, 3:7])[:, :2]
    # The axis leans further the way it started leaning.
    assert ((later * start).sum(-1) > (start * start).sum(-1)).float().mean() > 0.9
    env.close()
