"""Upright placement and the PPO suffix after a live handoff."""

import math

import pytest
import torch
from carry import DESTINATION, HZ, SUBSTEPS, Trials, payload_outcomes
from carry_actor import INPUT_DIM, ROTATION_DIM, block_rotation
from carry_ppo import configuration, finish, learner
from carry_recovery import practice, suffix
from carry_unified import UnifiedActor
from elbows_learn.rl.ppo_training import Rollout


def test_block_features_are_continuous_across_quaternion_sign():
    block = torch.zeros(2, 13)
    block[0, 3:7] = torch.tensor([0.5**0.5, 0.0, 0.5**0.5, 0.0])
    block[1, 3:7] = -block[0, 3:7]
    block[:, 10:] = torch.tensor([1.0, 2.0, 3.0])
    rotation = block_rotation(block)
    torch.testing.assert_close(rotation[0], rotation[1])
    torch.testing.assert_close(rotation[0], torch.tensor([0.0, 0.0, -1.0, 1.0, 0.0, 0.0, 0.1, 0.2, 0.3]))


def test_new_policy_initializes_without_changing_the_old_commands():
    old = UnifiedActor()
    new = UnifiedActor(rotation=True)
    missing, unexpected = new.load_state_dict(old.state_dict(), strict=False)
    assert missing == ["rotation.weight"] and not unexpected
    obs = torch.randn(4, INPUT_DIM + ROTATION_DIM)
    torch.testing.assert_close(old(obs[:, :INPUT_DIM]), new(obs), atol=0, rtol=0)
    new(obs).sum().backward()
    assert (new.rotation.weight.grad.abs().sum(0) > 0).all()


def test_upright_score_requires_settling_throughout_the_window():
    block = torch.zeros(HZ, 4, 13)
    block[:, :, :2] = DESTINATION
    block[:5, :, 2] = 0.05
    block[:, :, 3] = 1
    block[-1, 1, 3:7] = torch.tensor([0.5**0.5, 0.5**0.5, 0.0, 0.0])
    block[-HZ // 2, 2, 10] = 0.3
    block[-HZ // 2, 3, 3:7] = torch.tensor([math.cos(0.15), 0.0, math.sin(0.15), 0.0])
    table = torch.ones(HZ * SUBSTEPS, 4, dtype=torch.bool)
    table[: 5 * SUBSTEPS] = False
    jaws = ~table
    jaws[5 * SUBSTEPS] = True
    log = {
        "block": block,
        "gripped": jaws,
        "on_table": table,
        "table_only": table & ~jaws,
        "on_target": table,
        "slow": torch.ones_like(table),
        "jaw_contact": torch.zeros_like(table),
    }
    metrics = payload_outcomes(Trials(torch.full((4,), 3), torch.zeros(4)), log)
    assert metrics["delivery"].all()
    assert metrics["upright_delivery"].tolist() == [True, False, False, False]


def test_unsafe_is_worst_and_only_upright_earns_full_credit():
    data = Rollout.allocate(3, 5, 1, 1, torch.device("cpu"))
    metrics = {
        "unsafe_release": torch.tensor([True, False, False, False, False]),
        "first_unsafe_step": torch.tensor([2, -1, -1, -1, -1]),
        "delivery": torch.tensor([False, False, True, True, True]),
        "success": torch.tensor([False, False, True, False, True]),
        "upright_delivery": torch.tensor([False, False, False, True, True]),
        "upright_success": torch.tensor([False, False, False, False, True]),
    }
    finish(data, metrics, upright=True)
    assert data.rewards.sum(0).tolist() == [-2, 0, 0.25, 1, 2]
    with pytest.raises(RuntimeError, match="No supported"):
        suffix(data, 1, torch.zeros(5, dtype=torch.bool))
    sampled = suffix(data, 1, ~data.dones[0].bool())
    assert sampled.rewards.shape == (2, 4)
    assert sampled.rewards[-1].tolist() == [0, 0.25, 1, 2]


def test_handoff_keeps_only_learner_actions_and_valid_prefixes(monkeypatch):
    import carry_recovery

    model, _ = learner(UnifiedActor(rotation=True), configuration(1e-7, 0.0025, 0))
    teacher = UnifiedActor()
    start = 510
    length = len(carry_recovery.transfer())

    def run(batch, act, *, rotation):
        assert rotation
        obs = torch.randn(4, INPUT_DIM + ROTATION_DIM)
        for tick in range(length):
            obs[:, 0] = tick / 100
            a = act(obs)
            if tick in (0, start - 1):
                torch.testing.assert_close(a, teacher(obs[:, :INPUT_DIM]))
        grip = torch.ones(length * SUBSTEPS, 4, dtype=torch.bool)
        table = torch.zeros_like(grip)
        table[1000:1500, :3] = True
        grip[1100:1400, :3] = False
        return {"gripped": grip, "on_table": table, "table_only": table & ~grip}

    # First world failed before the handoff, second fails on the first learner tick,
    # third succeeds, fourth never set the block down.
    def outcomes(*args, **kwargs):
        return {
            "first_unsafe_step": torch.tensor([40, start * SUBSTEPS, -1, -1]),
            "unsafe_release": torch.tensor([True, True, False, False]),
            **{
                k: torch.tensor([False, False, True, True])
                for k in ("delivery", "success", "upright_delivery", "upright_success")
            },
        }

    monkeypatch.setattr(carry_recovery, "run", run)
    monkeypatch.setattr(carry_recovery, "outcomes", outcomes)
    data, _ = practice(model, teacher, start, 443, 4)
    assert data.observations.shape == (length - start, 2, INPUT_DIM + ROTATION_DIM)
    assert data.observations[0, 0, 0].item() == pytest.approx(start / 100)
    assert data.rewards.sum(0).tolist() == [-2.0, 2.0]
    assert data.dones[0].tolist() == [1, 0]
    with torch.no_grad():
        dist = model.dist(data.observations[0])
        torch.testing.assert_close(dist.log_prob(data.actions[0]).sum(-1), data.log_probs[0], atol=1e-3, rtol=0)
