"""Causality, physical outcomes and the on-policy update for the shutter pilot."""

import math
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
import torch
from cord_evaluate import comparison
from cord_policy import CURRENT, ShutterActor, episode, windows
from cord_shutter import RATE, SUBSTEPS, Trial, nominal, run
from cord_train import DEMO_SEEDS, STEPS, TRAIN_START, collect, learner
from cord_trials import demonstration, measure, pair, peak_history
from elbows_learn.rl.ppo import PPOConfig
from elbows_learn.rl.ppo_training import advantages_and_returns, update


@pytest.fixture(scope="module")
def worlds():
    ordinary, soft = pair(31003)
    return run(ordinary)[0], run(soft)[0]


def test_no_advance_warning_of_soft_close(worlds):
    ordinary, soft = pair(31003)
    torch.testing.assert_close(nominal(ordinary), nominal(soft), rtol=0, atol=0)
    assert ordinary != pair(31004)[0]
    assert len(nominal(ordinary)) == len(nominal(pair(31004)[0])) == STEPS
    fast, slow = worlds
    start = np.flatnonzero(fast["speed"] != slow["speed"])[0]
    assert start > 3 * RATE
    for key in fast:
        np.testing.assert_array_equal(fast[key][:start], slow[key][:start])
    assert measure(slow)["success"] and not measure(slow)["touched"]
    assert not measure(fast)["gentle"]


def test_score_rejects_overload_and_late_contact():
    fast, _ = run(Trial(), delay=0)
    assert measure(fast)["success"]
    stress = fast["load"].copy()
    stress[np.argmax(stress)] = 20
    assert not measure({**fast, "load": stress})["success"]
    after = fast["rail_contact"].copy()
    after[-1] = True
    assert not measure({**fast, "rail_contact": after})["success"]


@pytest.fixture(scope="module")
def demos():
    return {31003: demonstration(31003)}


def test_history_is_causal_and_actor_does_not_call_teacher(worlds, demos, monkeypatch):
    actor = ShutterActor()
    actor.fit(demos)
    monkeypatch.setattr("cord_shutter.catch", lambda *_: pytest.fail("teacher called during inference"))
    trial = pair(31003)[1]
    history = windows(peak_history(worlds[1]))
    actions = iter(nominal(trial))
    trace, _ = run(trial, control=lambda *_: next(actions))
    np.testing.assert_array_equal(trace["speed"], worlds[1]["speed"])
    torch.testing.assert_close(history[0], torch.zeros_like(history[0]))
    # Track the policy's own history after it starts deviating.
    speeds = []

    def record(i, sim):
        if i % SUBSTEPS == 0:
            dof = sim.model.joint("down").dofadr[0]
            speeds.append(sim.datas[0].qvel[dof])

    obs, u, result = episode(trial, actor, capture=record)
    peaks = torch.tensor([0.0, *speeds[:-1]], dtype=torch.float32).cummax(0).values
    torch.testing.assert_close(obs[:, CURRENT:], windows(peaks), atol=0, rtol=0)
    assert result["success"] and not result["touched"]
    assert torch.allclose(actor(obs), u, atol=2e-6)
    assert episode(pair(31003)[0], actor)[2]["caught"]


def test_outcome_only_cpu_update(demos):
    assert set(demos).issubset(DEMO_SEEDS)
    torch.manual_seed(3)
    cfg = PPOConfig(
        rollout_steps=STEPS,
        epochs=1,
        minibatches=2,
        lr=5e-5,
        critic_lr=5e-4,
        init_log_std=math.log(0.003),
        critic_max_grad_norm=1.0,
    )
    model, optim = learner(cfg)
    model.actor.fit(demos)
    before = model.actor.kernel.detach().clone()
    with ThreadPoolExecutor(1) as pool:
        data, outcomes = collect(model, pool, TRAIN_START, 1)
    assert data.expert_actions is None
    assert not data.dones[:-1].any() and data.dones[-1].all()
    assert not data.rewards[:-1].any()
    torch.testing.assert_close(data.rewards[-1], torch.tensor([o["reward"] for o in outcomes]))
    adv, returns = advantages_and_returns(model, data, data.observations[-1], cfg)
    stats = update(model, optim, data, adv, returns, cfg, imitation_weight=0.0)
    assert stats is not None and math.isfinite(stats["approx_kl"])
    assert not torch.equal(before, model.actor.kernel)


def test_verification_requires_hard_impact_under_quiet_commands():
    caught = {"caught": True, "success": True}
    quiet = {"success": True, "touched": False, "deviation": 0.002}
    slam = {"impact": 0.22}
    assert comparison(caught, quiet, slam)["verified"]
    for impact in (None, 0.045):
        assert not comparison(caught, quiet, {"impact": impact})["verified"]
    for change in ({"success": False}, {"deviation": 0.15}, {"touched": True}):
        assert not comparison(caught, quiet | change, slam)["verified"]
    assert not comparison(caught | {"success": False}, quiet, slam)["verified"]
