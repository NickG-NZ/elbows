"""End-to-end carry PPO uses full transfers and raw learner samples only."""

from dataclasses import replace

import pytest
import torch
from carry import SUBSTEPS, support_outcomes
from carry_actor import INPUT_DIM
from carry_ppo import collect, configuration, finish, learner, targets, update
from carry_unified import UnifiedActor
from elbows_learn.rl.ppo_training import Rollout


def test_first_failure_detects_unsupported_substep_and_fast_touchdown():
    table = torch.zeros(20, 3, dtype=torch.bool)
    table[16:] = True
    jaws = torch.ones_like(table)
    jaws[11, 0] = False
    slow = torch.ones_like(table)
    slow[15, 1] = False
    log = {
        "gripped": jaws,
        "on_table": table,
        "slow": slow,
        "on_target": table,
        "table_only": torch.zeros_like(table),
        "jaw_contact": torch.zeros_like(table),
    }
    metrics = support_outcomes(log)
    assert metrics["first_unsafe_step"].tolist() == [11, 16, -1]
    assert metrics["unsafe_release"].tolist() == [True, True, False]


def test_terminal_credit_reaches_start_and_masks_actions_after_failure():
    cfg = configuration(1e-6, 0.0025, 0)
    model, _ = learner(UnifiedActor(), cfg)
    steps = cfg.rollout_steps
    data = Rollout.allocate(steps, 4, INPUT_DIM, 6, torch.device("cpu"))
    tick = 145
    metrics = {
        "first_unsafe_step": torch.tensor([tick * SUBSTEPS + 3, -1, -1, -1]),
        "unsafe_release": torch.tensor([True, False, False, False]),
        "delivery": torch.tensor([False, False, True, True]),
        "success": torch.tensor([False, False, False, True]),
    }
    finish(data, metrics)
    assert data.rewards.sum(0).tolist() == [-2, 0, 1, 2]
    assert data.rewards[tick, 0] == -2 and not data.dones[tick - 1, 0]
    data.values[tick + 1 :, 0] = 500
    mask, adv, ret = targets(model, data, replace(cfg, gae_lambda=1.0))
    assert mask.sum(0).tolist() == [tick + 1, steps, steps, steps]
    expected = torch.tensor([-2.0, 0.0, 1.0, 2.0]).expand(steps, -1)
    torch.testing.assert_close(ret, expected[mask])
    torch.testing.assert_close(adv, ret)
    with pytest.raises(ValueError, match="complete episode"):
        targets(model, data, replace(cfg, rollout_steps=32))


def test_raw_samples_and_on_policy_updates_after_fade(monkeypatch):
    torch.manual_seed(231)
    cfg = configuration(1e-6, 0.0025, 2)
    model, opt = learner(UnifiedActor(), cfg)
    assert [cfg.imitation_weight(i) for i in (1, 2, 3)] == [0.1, 0.05, 0.0]
    # Force some samples outside the command bounds. Replay their unmodified likelihoods.
    with torch.no_grad():
        model.actor.motor[-1].bias[0] = 2.0

    def rollout(batch, act, *, rotation):
        assert not rotation
        obs = torch.randn(4, INPUT_DIM)
        for _ in range(cfg.rollout_steps):
            act(obs)
        return {}

    metrics = {
        "first_unsafe_step": torch.tensor([-1] * 4),
        "unsafe_release": torch.zeros(4, dtype=torch.bool),
        "delivery": torch.tensor([False, True, True, True]),
        "success": torch.tensor([False, True, False, True]),
    }
    monkeypatch.setattr("carry_ppo.run", rollout)
    monkeypatch.setattr("carry_ppo.outcomes", lambda batch, log: metrics)
    data, _ = collect(model, "brake", 4, 1)
    assert data.actions[:, :, 0].max() > 1
    assert not data.actions.requires_grad
    with torch.no_grad():
        logp = model.dist(data.observations[0]).log_prob(data.actions[0]).sum(-1)
    torch.testing.assert_close(logp, data.log_probs[0])
    before = {k: p.detach().clone() for k, p in model.named_parameters()}
    rng = torch.Generator()
    state = rng.get_state()
    stats = update(model, opt, data, cfg, cfg.imitation_weight(3), [], rng)
    assert stats["samples"] == 4 * cfg.rollout_steps and stats["demo_loss"] == 0
    assert torch.equal(rng.get_state(), state)
    for part in ("actor.history", "actor.scene", "actor.motor", "critic"):
        assert any(not torch.equal(p, before[k]) for k, p in model.named_parameters() if k.startswith(part))
    assert torch.equal(model.log_std, before["log_std"])
