"""On-policy masks, shared reward accounting, guidance endpoints and non-shutter invariance."""

from dataclasses import replace

import pytest
import torch
from capacity_policy import INPUT, RAIL, STATE_DIM, SharedActor, without_rail
from capacity_train import collect_shutter
from carry_ppo import configuration, update
from composition_ppo import learner
from cord_train import STEPS
from guidance_evaluate import DEV, GUIDANCE, TEST, GuidedShutter
from guidance_train import PAIRS, SEEDS, UPDATES, paired_bonus, rail_only
from torch import nn


def test_drop_entire_stream_without_mutating_the_observation():
    obs = torch.randn(4, INPUT)
    orig = obs.clone()
    masked = without_rail(obs)
    assert torch.equal(orig, obs)
    assert torch.equal(obs[:, :STATE_DIM], masked[:, :STATE_DIM])
    assert (masked[:, STATE_DIM + 2] == -1).all()
    assert masked[:, STATE_DIM:].count_nonzero() == len(obs)
    assert torch.equal(masked, without_rail(masked))
    with pytest.raises(ValueError):
        without_rail(obs[:, :STATE_DIM])


def test_guidance_uses_same_robot_state_and_extrapolates_unclipped_means():
    class Actor(nn.Module):
        def forward(self, x):
            return x[:, :6] + x[:, STATE_DIM : STATE_DIM + 1]

    actor = Actor()
    x = torch.randn(2, INPUT)
    x[:, 0] = 0.5
    x[:, STATE_DIM] = 0.5
    masked = actor(without_rail(x))
    live = actor(x)
    assert torch.equal(GuidedShutter(actor, 0)(x), masked)
    assert torch.equal(GuidedShutter(actor, 1)(x), live)
    guided = GuidedShutter(actor, GUIDANCE)(x)
    torch.testing.assert_close(guided, masked + GUIDANCE * (live - masked))
    assert (guided[:, 0] > 1).all()


def test_bonus_counts_both_passes_only_and_preserves_physical_returns():
    success = [True, True, False, True, True, False, False, False]
    outcomes = [{"success": s} for s in success]
    rewards = torch.zeros(5, len(success))
    rewards[-1] = torch.arange(8) - 4
    orig = rewards.clone()
    assert paired_bonus(rewards, outcomes, 0) == 1
    assert torch.equal(orig, rewards)
    assert paired_bonus(rewards, outcomes, 1) == 1
    orig[-1, :2] += 1
    assert torch.equal(orig, rewards)
    with pytest.raises(ValueError):
        paired_bonus(rewards, outcomes[:-1], 1)


def test_masked_pair_keeps_rollout_probs_and_ppo_updates_only_rail_columns():
    torch.manual_seed(450)
    actor = SharedActor("small")
    # A new controller's output layer is initialized to zero. Let gradients flow to the encoder.
    nn.init.normal_(actor.feedback.motor[-1].weight, std=0.01)
    weight = rail_only(actor)
    cfg = replace(configuration(1e-5, 0.003, 0), rollout_steps=STEPS, minibatches=2, epochs=1)
    model, optimizer = learner(actor, cfg, obs_dim=INPUT)
    saved = {name: x.clone() for name, x in actor.state_dict().items()}
    other = torch.randn(5, STATE_DIM)
    old = actor(other).detach()
    data, results, starts = collect_shutter(model, 177000, 2, masked_pair=0)
    assert not starts.any()
    assert torch.equal(data.observations[:, :2], without_rail(data.observations[:, :2]))
    assert (data.observations[:, 2:, STATE_DIM + 2] >= 0).all()
    assert data.observations[:, 2:, STATE_DIM:].abs().sum() > 0
    dist = model.dist(data.observations.flatten(0, 1))
    log_probs = dist.log_prob(data.actions.flatten(0, 1)).sum(-1)
    torch.testing.assert_close(log_probs, data.log_probs.flatten(), atol=0.001, rtol=0)
    paired_bonus(data.rewards, results, 1)
    stats = update(model, optimizer, data, cfg, 0.0, [], torch.Generator(), starts=starts)
    assert stats["samples"] == 4 * STEPS and stats["demo_loss"] == 0
    assert torch.equal(old, actor(other))
    for name, v in actor.state_dict().items():
        if name == "feedback.scene.0.weight":
            assert torch.equal(saved[name][:, :-RAIL], weight[:, :-RAIL])
            assert not torch.equal(saved[name][:, -RAIL:], weight[:, -RAIL:])
        else:
            assert torch.equal(saved[name], v)
    with pytest.raises(ValueError):
        collect_shutter(model, 177000, 2, masked_pair=2)


def test_guidance_splits_are_disjoint():
    seeds = [set(range(start, start + UPDATES * PAIRS)) for start in SEEDS]
    groups = [*seeds, set(DEV), set(TEST)]
    assert len(set().union(*groups)) == sum(map(len, groups))
