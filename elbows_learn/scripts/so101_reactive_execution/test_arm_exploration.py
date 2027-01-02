"""Check the action process and the likelihood used after shuffling, clipping and policy updates."""

from dataclasses import replace

import pytest
import torch
from arm_exploration import ArmNoise, ArmRollout
from capacity_policy import INPUT, TRACK_DIM, SharedActor
from carry_ppo import configuration, targets, update
from composition import Pair, matrix
from composition_ppo import collect, learner
from elbows_learn.rl.ppo import ActorCritic
from elbows_learn.rl.ppo_training import Rollout
from exploration_train import CELLS, COUNT, SWEEP, TEST, TRAIN, outcomes
from torch import nn
from torch.distributions import MultivariateNormal, Normal


@pytest.fixture(autouse=True)
def isolate_torch():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    with torch.random.fork_rng(devices=[]):
        try:
            yield
        finally:
            torch.set_num_threads(previous)


def rollout(ticks, worlds, noise):
    data = Rollout.allocate(ticks, worlds, INPUT, 6, torch.device("cpu"))
    return ArmRollout.from_reset(data, noise)


def test_onset_is_per_world_and_burst_cannot_retrigger():
    noise = ArmNoise(0.08, 80, ticks=3)
    data = rollout(6, 3, noise)
    base = Normal(torch.zeros(3, 6), torch.full((3, 6), 0.003))
    for t in range(6):
        obs = torch.zeros(3, INPUT)
        obs[0, TRACK_DIM + 6] = 0.04
        obs[1, TRACK_DIM + 7] = -0.10 if t == 2 else 0
        obs[2, TRACK_DIM + 8] = 1.0  # only vertical motion
        prev = data.residual.clone()
        _, dist = data.sample(t, obs, base)
        for env, start in enumerate([0, 2, 6]):
            if start <= t < start + 3:
                rho = noise.rho if t > start else 0.0
                torch.testing.assert_close(dist.loc[env, :3], rho * prev[env])
                torch.testing.assert_close(dist.scale[env, :3], torch.full((3,), noise.std * (1 - rho**2) ** 0.5))
            else:
                assert torch.equal(dist.loc[env], base.loc[env])
                assert torch.equal(dist.scale[env], base.scale[env])
        assert torch.equal(dist.loc[:, 3:], base.loc[:, 3:])
        assert torch.equal(dist.scale[:, 3:], base.scale[:, 3:])
    assert data.onset.tolist() == [0, 2, 6]


@pytest.mark.parametrize("tau_ms", [0, 80, 240])
def test_joint_density_and_gradient_match_exact_gaussian_after_weight_change(tau_ms):
    torch.manual_seed(558)
    n = 5
    noise = ArmNoise(0.08, tau_ms, ticks=n)
    data = rollout(n, 1, noise)
    model = ActorCritic(INPUT, 6)
    model.actor = nn.Linear(INPUT, 6)
    # Isolate the probability identity from single precision matmul and Cholesky rounding.
    model.double()
    data.observations = data.observations.double()
    data.actions = data.actions.double()
    data.residual = data.residual.double()
    model.log_std.requires_grad_(False)
    with torch.no_grad():
        model.actor.bias.fill_(2.0)
        data.observations.normal_()
        data.observations[:, :, TRACK_DIM + 6] = 0.4
        for t, obs in enumerate(data.observations):
            action, dist = data.sample(t, obs, model.dist(obs))
            data.actions[t] = action
            data.log_probs[t] = dist.log_prob(action).sum(-1)
        assert (data.actions > 1).any()
        model.actor.weight[:, 0] += 0.02
    order = torch.tensor([4, 0, 2, 1, 3])
    log_prob = data.likelihood(model, torch.ones_like(data.dones, dtype=torch.bool))
    actual = log_prob(order).sum()
    # Independent reference: one n-dimensional Gaussian over time per proximal joint.
    means = model.actor(data.observations[:, 0])
    x = data.actions[:, 0]
    times = torch.arange(n, dtype=torch.float64)
    cov = noise.std**2 * noise.rho ** (times[:, None] - times).abs()
    reference = MultivariateNormal(means[:, :3].T, covariance_matrix=cov).log_prob(x[:, :3].T).sum()
    reference += Normal(means[:, 3:], model.log_std[3:].exp()).log_prob(x[:, 3:]).sum()
    torch.testing.assert_close(actual, reference, atol=1e-10, rtol=1e-10)
    gradient = torch.autograd.grad(actual, model.actor.weight)[0]
    expected = torch.autograd.grad(reference, model.actor.weight)[0]
    torch.testing.assert_close(gradient, expected, atol=1e-9, rtol=1e-9)


def test_exploration_ppo_from_reset_masks_post_release_samples():
    torch.manual_seed(789)
    actor = SharedActor("small")
    cfg = replace(configuration(1e-6, 0.003, 0), epochs=1, minibatches=2)
    model, opt = learner(actor, cfg, obs_dim=INPUT)
    cell = Pair("pick_place", "roll", "box")
    with pytest.raises(ValueError, match="from reset"):
        collect(model, cell, 172000, 1, fold=0, handoff=0, reference=actor, exploration=ArmNoise(0.03, 80))
    data, _ = collect(
        model, cell, 172000, 1, fold=0, overhead="low", gate_nominal=True, obs_dim=INPUT, exploration=ArmNoise(0.03, 80)
    )
    assert isinstance(data, ArmRollout)
    assert data.onset[0] == data.onset[1] == data.onset[2] < data.onset[3] == len(data.dones)
    cfg = replace(cfg, rollout_steps=len(data.dones))
    data.dones[200:, 0] = 1
    keep, _, _ = targets(model, data, cfg)
    assert not keep[201:, 0].any()
    idx = torch.randperm(int(keep.sum()))
    log_prob = data.likelihood(model, keep)
    torch.testing.assert_close(log_prob(idx), data.log_probs[keep][idx], rtol=0, atol=0.001)
    data.log_probs[~keep] = float("nan")
    before = actor.feedback.motor[-1].weight.detach().clone()
    stats = update(model, opt, data, cfg, 0, [], torch.Generator())
    assert stats["samples"] == int(keep.sum())
    assert not torch.equal(before, actor.feedback.motor[-1].weight)


def test_experiment_split_and_count_safe_stops():
    assert set(CELLS) == {p for p in matrix(0, "train") if p.payload and p.event != "tip"}
    assert len(CELLS) == len(set(CELLS))
    assert TRAIN + len(CELLS) <= TEST
    assert len(SWEEP) == 7
    flags = torch.ones(4 * COUNT, dtype=torch.bool)
    missing = ~flags
    metrics = {
        "goal": flags,
        "in_progress": flags.clone(),
        "unsafe_release": missing.clone(),
        "sim_failed": missing.clone(),
    }
    metrics["in_progress"][1] = False
    metrics["unsafe_release"][2] = True
    metrics["sim_failed"][3] = True
    assert outcomes(CELLS[0], metrics)["safe_stops"] == COUNT - 3
