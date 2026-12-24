"""Tests for one continuous motor output and paired, causal roll interruptions."""

import pytest
import torch
from carry import SUBSTEPS
from carry_actor import INPUT_DIM, OBS_DIM, TRACK_DIM
from carry_brake import brake_trials, response
from carry_choice import duplicate
from carry_mixed_data import demonstrations
from carry_policy_search import select
from carry_unified import UnifiedActor
from carry_unified_train import fit
from elbows_sim.tasks.so101_tracking import MOTION_DIM


def test_one_motor_can_react_to_velocity_and_goal_without_latching():
    actor = UnifiedActor()
    obs = torch.zeros(3, INPUT_DIM)
    obs[1, TRACK_DIM + 7] = -0.4  # cylinder y velocity
    obs[2, OBS_DIM - 1] = 1
    action = actor(obs)
    assert action.shape == (3, 6)
    assert (action[1:] != action[0]).any(1).all()
    actor(torch.randn_like(obs))
    torch.testing.assert_close(actor(obs.flip(0)), action.flip(0))
    action.square().sum().backward()
    assert all(p.grad is not None for p in actor.parameters())
    with pytest.raises(ValueError):
        actor(obs[:, :OBS_DIM])


def test_second_impulse_changes_observation_only_when_it_happens():
    batch = brake_trials(52203, 1, demonstration=True)
    assert batch.brake_tick is not None
    assert torch.equal(duplicate(batch).brake_tick, batch.brake_tick.repeat_interleave(2))
    tick = int(batch.brake_tick[2])
    assert 23 <= tick - batch.trials.tick[2] <= 28
    assert batch.pass_goal.tolist() == [False, True, False, False]
    metrics, data = demonstrations(batch, interrupt=True)
    # Compare everything, including teacher actions, through the last tick before braking.
    torch.testing.assert_close(data[:tick, 0], data[:tick, 2])
    torch.testing.assert_close(data[:, 0, :MOTION_DIM], data[:, 2, :MOTION_DIM])
    torch.testing.assert_close(data[tick, 0, :TRACK_DIM], data[tick, 2, :TRACK_DIM])
    assert data[tick, 0, TRACK_DIM + 7] < -0.1 and data[tick, 2, TRACK_DIM + 7] == 0
    assert metrics["success"][2] and not metrics["set_down_and_regrasp"][2]


def test_response_requires_diversion_precontact_correction_and_delivery():
    batch = brake_trials(91, 1)
    tick = int(batch.brake_tick[2])
    action = torch.zeros(tick + 20, 4, 6)
    contact = torch.zeros((len(action) * SUBSTEPS, 4), dtype=torch.bool)
    trace = {
        "command": action,
        "jaw_contact": contact,
        "forearm_contact": contact.clone(),
        "other_contact": contact.clone(),
    }
    metrics = {"success": torch.ones(4, dtype=torch.bool), "set_down_and_regrasp": torch.zeros(4, dtype=torch.bool)}
    action[tick:, 2, 0] = 0.2
    assert not response(batch, trace, metrics)["cancelled"].item()
    action[tick - 1, 1, 0] = 0.1
    assert response(batch, trace, metrics)["stop_and_cancel"].item()
    metrics["success"][0] = False
    assert response(batch, trace, metrics)["cancelled"].item()
    assert not response(batch, trace, metrics)["stop_and_cancel"].item()
    metrics["success"][2] = False
    assert not response(batch, trace, metrics)["cancelled"].item()
    metrics["success"][2] = True
    contact[tick * SUBSTEPS - 1, 0] = True
    assert not response(batch, trace, metrics)["cancelled"].item()
    action[tick - 1, 2, 0] = 0.2
    with pytest.raises(ValueError, match="before the second impulse"):
        response(batch, trace, metrics)


def test_search_prioritizes_support_then_paired_success_then_small_changes():
    coords = torch.tensor([[0.0, 0.0], [0.5, 0.0], [1.0, 0.0], [2.0, 0.0]])
    scores = {
        "unsafe_release": torch.tensor([[0], [0], [0], [1]]),
        "success": torch.tensor([[15], [14], [14], [19]]),
        "both": torch.tensor([1, 2, 2, 4]),
    }
    assert select(coords, scores) == 1
    scores["both"].zero_()
    assert select(coords, scores) == 0


def test_fit_rejects_missing_response_groups(tmp_path):
    with pytest.raises(ValueError, match="finite"):
        fit([torch.empty(0, INPUT_DIM + 6)], tmp_path, 1, 42)
