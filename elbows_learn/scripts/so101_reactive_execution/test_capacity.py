"""One shared actor across the composition and cord tasks, including crossover and sampling checks."""

from dataclasses import replace

import pytest
import torch
from capacity_fit import training_rows
from capacity_handoff import Handoff
from capacity_policy import ENVIRONMENT, INPUT, RAIL, RAIL_SCALE, ROBOT, WIDTHS, SharedActor, preview, shutter
from capacity_train import collect_shutter
from carry_ppo import configuration, update
from composition import Pair
from composition_policy import STATE_DIM, TRACK_DIM
from composition_ppo import collect, learner
from cord_shutter import nominal
from cord_trials import pair
from elbows_sim.tasks.so101_tracking import MOTION_DIM, PREVIEW


@pytest.mark.parametrize("size", WIDTHS)
def test_widths_share_encoders_and_use_one_motor(size):
    torch.manual_seed(44)
    actor = SharedActor(size)
    assert not any(p.requires_grad for p in actor.track.parameters())
    assert all(p.requires_grad for p in actor.feedback.parameters())
    widths = tuple(layer.out_features for layer in actor.feedback.motor if isinstance(layer, torch.nn.Linear))
    assert widths == (*WIDTHS[size], 6)
    x = torch.randn(4, STATE_DIM)
    full = torch.nn.functional.pad(x, (0, RAIL))
    torch.nn.init.normal_(actor.feedback.motor[-1].weight, std=0.01)
    torch.testing.assert_close(actor(x), actor(full))
    full.requires_grad_()
    actor(full).sum().backward()
    for part in (full.grad[:, :MOTION_DIM], full.grad[:, MOTION_DIM:STATE_DIM], full.grad[:, STATE_DIM:]):
        assert part.abs().sum() > 0


def test_cache_pads_only_missing_scene_fields():
    inputs = ROBOT + ENVIRONMENT
    a = torch.randn(12, inputs - RAIL + 6)
    b = torch.randn(15, inputs + 6)
    rows, starts, lengths = training_rows({"box/save": a, "shutter/save": b}, "cpu")
    torch.testing.assert_close(rows[:12, : -RAIL - 6], a[:, :-6])
    assert not rows[:12, -RAIL - 6 : -6].any()
    torch.testing.assert_close(rows[:12, -6:], a[:, -6:])
    torch.testing.assert_close(rows[12:], b)
    assert lengths.unique().tolist() == [12, 15]
    assert starts.unique().tolist() == [0, 12]
    with pytest.raises(ValueError, match="shutter/save"):
        training_rows({"shutter/save": a}, "cpu")
    with pytest.raises(ValueError, match="box/save"):
        training_rows({"box/save": b}, "cpu")


def test_shutter_observation_shares_preview_and_has_no_advance_brake_signal():
    ordinary, soft = pair(31003)
    ref = nominal(ordinary)
    x, actions, _, _ = shutter(ordinary, teacher=ref)
    y, *_ = shutter(soft, teacher=ref)
    assert x.shape == (len(ref), INPUT)
    torch.testing.assert_close(x[:, :MOTION_DIM], preview(ref))
    torch.testing.assert_close(x[0, :MOTION_DIM].view(-1, 12)[:, :6], ref[list(PREVIEW)])
    torch.testing.assert_close(x[1:, MOTION_DIM + 12 : MOTION_DIM + 18], actions[:-1].clamp(-1, 1))
    assert not x[:, TRACK_DIM:STATE_DIM].any()
    torch.testing.assert_close(x[:150], y[:150], rtol=0, atol=0)
    assert not torch.equal(x[:, STATE_DIM:], y[:, STATE_DIM:])
    assert (x[:, -1].diff() >= 0).all()
    torch.testing.assert_close(x[:, -1], x[:, STATE_DIM + 1].cummax(0).values)


def test_diagnostic_switches_once_per_trial_on_displacement_even_if_rail_rebounds():
    first, second = torch.nn.Identity(), torch.nn.ReLU()
    actor = Handoff(first, second)
    quiet = Handoff(first, second)
    obs = -torch.ones(1, INPUT)
    for distance, expected in ((0.111, -1), (0.112, 0), (0.109, 0)):
        obs[0, STATE_DIM] = RAIL_SCALE * distance
        assert actor(obs)[0, 0] == expected
    assert quiet(obs)[0, 0] == -1


def test_ppo_on_both_scenes_keeps_raw_actions_and_updates_shared_motor():
    torch.manual_seed(44)
    cfg = replace(configuration(1e-6, 0.003, 0), epochs=1, minibatches=2)
    model, optimizer = learner(SharedActor("small"), cfg, obs_dim=INPUT)
    movement, _ = collect(model, Pair("general", "roll", None), 331, 1, fold=0, obs_dim=INPUT)
    assert not movement.observations[:, :, STATE_DIM:].any()
    torch.testing.assert_close(movement.observations[0, 0], movement.observations[0, 2])
    for kind in ("movement", "shutter"):
        data = movement if kind == "movement" else collect_shutter(model, 100000, 1)[0]
        obs = data.observations.flatten(0, 1)
        old = model.dist(obs).log_prob(data.actions.flatten(0, 1)).sum(-1)
        torch.testing.assert_close(old, data.log_probs.flatten(), atol=0.001, rtol=0.0001)
        assert data.expert_actions is None
        before = model.actor.feedback.motor[-1].weight.detach().clone()
        stats = update(model, optimizer, data, replace(cfg, rollout_steps=len(data.rewards)), 0, [], torch.Generator())
        assert stats["samples"] == len(obs)
        assert not torch.equal(before, model.actor.feedback.motor[-1].weight)
