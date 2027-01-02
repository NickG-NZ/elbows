"""Test the shared policy, task split, paired scoring and on-policy samples."""

from collections import Counter
from dataclasses import replace

import pytest
import torch
from carry import BINS, SUBSTEPS
from carry_actor import INPUT_DIM, OBS_DIM, TRACK_DIM
from carry_ppo import configuration, update
from composition import HOLDOUTS, Pair, matrix
from composition_evaluate import score
from composition_policy import CARRY_DIM, STATE_DIM, CompositionActor
from composition_ppo import collect, finish, learner, schedule
from elbows_learn.rl.ppo import ActorCritic, MLPPolicy
from elbows_learn.rl.ppo_training import Rollout
from elbows_sim.tasks.so101_tracking import MOTION_DIM


def test_balanced_batches_cover_training_variants_only():
    for fold in range(len(HOLDOUTS)):
        batches = schedule(fold, 6)
        assert set(batches) == set(matrix(fold, "train"))
        cells = Counter((pair.task, pair.objective) for pair in batches)
        assert len(cells) == 6 and set(cells.values()) == {6}
        with pytest.raises(ValueError, match="excluded"):
            collect(None, next(matrix(fold, "held_out")), 1, 1, fold=fold)


@pytest.mark.parametrize("gate_nominal", [False, True])
def test_terminal_credit_and_unsafe_release(gate_nominal):
    data = Rollout.allocate(5, 5, STATE_DIM, 6, torch.device("cpu"))
    nominal = torch.tensor([True, False, True, False, True])
    goal = torch.tensor([True, True, False, False, True])
    failure = torch.tensor([-1, -1, -1, -1, 2 * SUBSTEPS + 7])
    finish(
        data,
        {
            "nominal": nominal,
            "goal": goal,
            "joint": nominal & goal,
            "first_unsafe_step": failure,
            "unsafe_release": failure >= 0,
            "protected": torch.ones_like(goal),  # The object can survive while the requested goal fails.
        },
        gate_nominal=gate_nominal,
    )
    assert data.rewards.sum(0).tolist() == [2, 0.5, 0 if gate_nominal else 0.5, 0, -2]
    assert data.rewards[2, -1] == -2
    assert data.dones[:, -1].tolist() == [0, 0, 1, 1, 1]
    assert data.dones[:-1, :-1].sum() == 0 and data.dones[-1].all()


def test_subset_is_fixed_by_initial_policy_and_requires_clean_start():
    pair = Pair("general", "tip", None)
    perfect = torch.ones(3, dtype=torch.bool)
    case = {"protected": perfect, "joint": perfect, "goal": perfect, "nominal": perfect, "touched": ~perfect}
    before = {
        "push": {**case, "protected": torch.tensor([False, True, False])},
        "wobble": case,
        "still": {**case, "joint": torch.tensor([True, True, False])},
    }
    after = {"push": case, "wobble": case, "still": case}
    assert score(pair, before, after)["requires_change_joint"] == (1, 1)
    assert score(pair, before, after)["active_joint"] == (3, 3)


def test_live_ppo_preserves_tracker_and_uses_goal_only_at_reset(tmp_path):
    torch.manual_seed(33)
    tracker = MLPPolicy(ActorCritic(TRACK_DIM, 6, hidden=(256, 128), motion_dim=MOTION_DIM))
    tracker.save(tmp_path / "tracker.pt")
    actor = CompositionActor.from_tracker(tmp_path / "tracker.pt")
    cfg = configuration(1e-5, 0.012, 0)
    model, optimizer = learner(actor, cfg)
    data, _ = collect(model, Pair("general", "roll", None), 33, 1, fold=0)
    obs = data.observations[0]
    assert obs.shape == (4, STATE_DIM)
    torch.testing.assert_close(actor(obs).clamp(-1, 1), tracker.act({"policy": obs[:, :TRACK_DIM]}))
    torch.testing.assert_close(obs[0], obs[2])
    torch.testing.assert_close(obs[0], obs[3])
    assert (obs[0] != obs[1]).nonzero().flatten().tolist() == [OBS_DIM - 1]
    assert not obs[:, OBS_DIM : INPUT_DIM - BINS].any()
    assert not obs[:, INPUT_DIM:].any()
    with torch.no_grad():
        torch.testing.assert_close(model.dist(obs).log_prob(data.actions[0]).sum(-1), data.log_probs[0])
    stats = update(model, optimizer, data, replace(cfg, rollout_steps=len(data.rewards)), 0, [], torch.Generator())
    assert stats["samples"] == data.rewards.numel()
    assert actor.feedback[-1].weight.count_nonzero()
    for p, q in zip(actor.track.parameters(), tracker.model.actor.parameters(), strict=True):
        assert not p.requires_grad and torch.equal(p, q)


def test_fixture_state_and_upright_goal_reach_actor():
    model, _ = learner(CompositionActor(), configuration(1e-5, 0.012, 0))
    data, _ = collect(model, Pair("drawer", "tip", None), 2, 1, fold=0)
    obs = data.observations
    assert obs[:, :, CARRY_DIM].eq(1).all()
    assert not obs[:, :, CARRY_DIM + 1 : CARRY_DIM + 4].any()
    assert obs[0, :, -8:-5].abs().sum() > 0
    assert not obs[0, :, -5:-2].any()
    assert torch.isfinite(obs).all()


def test_warm_start_reproduces_reach_with_extra_inputs(tmp_path):
    from carry_actor import Actor

    source = Actor()
    torch.nn.init.normal_(source.scene[-1].weight, std=0.01)
    torch.save(source.state_dict(), tmp_path / "reach.pt")
    actor = CompositionActor.from_reach(tmp_path / "reach.pt")
    obs = 2 * torch.randn(16, STATE_DIM)
    torch.testing.assert_close(actor(obs), source(obs[:, :OBS_DIM]))
    actor(obs).sum().backward()
    assert actor.feedback[0].weight.grad[:, -(STATE_DIM - OBS_DIM) :].count_nonzero()
