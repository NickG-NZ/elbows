"""One shared actor across the composition and cord tasks, including crossover and sampling checks."""

import json
from dataclasses import replace

import capacity_credit
import capacity_evaluate
import capacity_pairs
import pytest
import torch
from capacity_drift import prefix as pull_prefix
from capacity_fit import training_rows
from capacity_handoff import Handoff
from capacity_policy import ENVIRONMENT, INPUT, RAIL, RAIL_SCALE, ROBOT, WIDTHS, SharedActor, preview, shutter
from capacity_train import HANDOFFS, collect_shutter, shutter_reward
from carry_ppo import configuration, targets, update
from composition import Pair, matrix
from composition_policy import STATE_DIM, TRACK_DIM
from composition_ppo import cases, collect, learner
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


@pytest.mark.parametrize(
    "closed, success, original, gated",
    [(True, True, 1.4, 1.4), (True, False, 0.5, -0.5), (True, False, -1.0, -2.0), (False, False, -1.5, -1.5)],
)
def test_shutter_gate_only_removes_failed_closure_credit(closed, success, original, gated):
    result = {"closed": closed, "success": success, "reward": original}
    assert shutter_reward(result, gate_nominal=True) == gated
    assert shutter_reward(result, gate_nominal=False) == original
    assert result["reward"] == original


@pytest.mark.parametrize("distance", [HANDOFFS[0][1], 1.0])
def test_shutter_masks_frozen_actions_and_missed_handoffs(distance):
    trial = pair(31003)[0]
    states, prefix, _, _ = shutter(trial, teacher=nominal(trial))
    cfg = replace(configuration(1e-6, 0.003, 0), rollout_steps=len(prefix), epochs=1, minibatches=2)
    model, opt = learner(SharedActor("small"), cfg, obs_dim=INPUT)
    # Both pulls have the same reference. The second trial starts a new command sequence.
    cursor = 0

    def replay(obs):
        nonlocal cursor
        if torch.equal(obs[0], states[0]):
            cursor = 0
        cursor += 1
        return prefix[cursor - 1][None]

    torch.manual_seed(158)
    data, results, starts = collect_shutter(model, 31003, 1, reference=replay, handoff_m=distance)
    keep, _, _ = targets(model, data, cfg, starts=starts)
    assert torch.equal(keep, (data.observations[:, :, STATE_DIM] >= RAIL_SCALE * distance).cummax(0).values)
    assert starts.tolist() == [r["policy_start"] for r in results]
    assert not data.log_probs[~keep].any()
    torch.testing.assert_close(data.actions[~keep], prefix[:, None].expand(-1, 2, -1)[~keep])
    if distance < 1:
        assert 0 < starts[0] == starts[1] < len(prefix)
        i = int(starts[0])
        torch.testing.assert_close(
            data.observations[i, 0, MOTION_DIM + 12 : MOTION_DIM + 18], prefix[i - 1].clamp(-1, 1)
        )
        dist = model.dist(data.observations[keep])
        torch.testing.assert_close(data.log_probs[keep], dist.log_prob(data.actions[keep]).sum(-1), atol=0.001, rtol=0)
    else:
        assert not keep.any()
    data.log_probs[~keep] = float("nan")
    stats = update(model, opt, data, cfg, 0, [], torch.Generator(), starts=starts)
    assert stats["samples"] == int(keep.sum())


def test_development_and_fresh_splits_keep_fixed_counts(monkeypatch, tmp_path):
    (tmp_path / "small").mkdir()
    monkeypatch.setattr(capacity_evaluate, "load", lambda *_: None)
    monkeypatch.setattr(capacity_evaluate, "rail_comparison", lambda *_: {})
    monkeypatch.setattr(capacity_evaluate, "rail_scores", lambda rows: {"pairs": len(rows)})
    monkeypatch.setattr(capacity_evaluate, "evaluate_pair", lambda actor, cell, seed, count, **kw: count)
    monkeypatch.setattr(
        capacity_evaluate, "score", lambda cell, n, _: {"diversion_joint": (n, n), "controls": (0, 3 * n)}
    )
    assert set(capacity_evaluate.DEV_CELLS).issubset(matrix(0, "train"))
    for split, pairs, starts in (("dev", 6, 5), ("fresh", 48, 40), ("original", 48, 40), ("credit", 24, 80)):
        _, _, summary = capacity_evaluate.evaluate((tmp_path, "small", "warm", split))
        assert summary["shutter"]["pairs"] == pairs
        assert summary["composition"]["diversion_joint"] == [starts, starts]


def test_credit_comparison_tracks_the_same_start_and_preserves_release_priority(tmp_path):
    _, _, seed, count = capacity_evaluate.SPLITS["credit"]
    path = tmp_path / "credit.jsonl"
    rows = []
    for cell in matrix(0, "diagnostic"):
        metrics = {"goal": [False] * count, "nominal": [True] * count, "joint": [False] * count}
        results = {name: metrics.copy() for name in cases(cell)}
        rows.append({"seed": seed, "task": cell.task, "event": cell.event, "payload": cell.payload, "results": results})

    def read():
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        return capacity_credit.read(path)

    before = read()
    push = rows[0]["results"]["push"]
    push["joint"] = push["goal"] = [True] * count
    push["unsafe_release"] = [True] + [False] * (count - 1)
    after = read()
    scores = capacity_credit.transitions(before, after)
    assert scores["disturbance"]["nominal_only"]["both"] == count - 1
    assert scores["disturbance"]["nominal_only"]["unsafe_release"] == 1
    assert scores["control"]["nominal_only"]["nominal_only"] == 220
    rows[0]["seed"] += 1
    with pytest.raises(ValueError, match="seed"):
        read()


def test_paired_composition_noise_stays_aligned_across_handoff():
    cfg = configuration(1e-6, 0.003, 0)
    model, _ = learner(SharedActor("small"), cfg, obs_dim=INPUT)
    reference = SharedActor("small").requires_grad_(False)
    reference.feedback.motor[-1].bias.fill_(0.01)
    cell = Pair("general", "roll", None)
    residuals = []
    for handoff in (None, 12):
        torch.manual_seed(401)
        data, metrics = collect(
            model,
            cell,
            60001,
            1,
            fold=0,
            obs_dim=INPUT,
            handoff=handoff,
            reference=reference,
            match_draws=handoff is not None,
        )
        with torch.no_grad():
            means = model.actor(data.observations.flatten(0, 1)).view_as(data.actions)
        residuals.append(data.actions - means)
    tick = int(metrics["policy_start"][0])
    assert tick > 0
    torch.testing.assert_close(residuals[0][tick:], residuals[1][tick:], atol=1e-6, rtol=0)
    prev = reference(data.observations[tick - 1]).clamp(-1, 1)
    torch.testing.assert_close(data.observations[tick, :, MOTION_DIM + 12 : MOTION_DIM + 18], prev)


def test_pair_figure_requires_aligned_seeds_and_distinguishes_detours(tmp_path):
    (tmp_path / "large").mkdir()
    path = tmp_path / "large" / "final-fresh-shutter.jsonl"
    start, count, _, _ = capacity_evaluate.SPLITS["fresh"]
    fast = {"load": 4.0, "success": True, "caught": True, "reward": 1.0}
    soft = {"success": True, "touched": False, "deviation": 0.11, "reward": 1.5}
    rows = [
        {"seed": seed, "ordinary": fast, "soft": soft, "replay": {"impact": 0.12}, "diverted": True, "verified": False}
        for seed in range(start, start + count)
    ]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    series = capacity_pairs.read(tmp_path, "final")
    assert capacity_pairs.colors(series[0]) == (capacity_pairs.PASS, capacity_pairs.WARN, capacity_pairs.MISS)
    score = capacity_pairs.summarize(series)
    assert score["mean_reward"] == 1.25 and score["mean_lower_reward"] == 1
    assert score["verified"] == 0 and score["both_physical_passes"] == score["without_deviation_limit"] == count
    path.write_text("".join(json.dumps(r) + "\n" for r in reversed(rows)))
    with pytest.raises(ValueError, match="ordered"):
        capacity_pairs.read(tmp_path, "final")


def test_fixed_input_probe_stops_at_first_handoff():
    obs = torch.zeros(4, INPUT)
    obs[:, STATE_DIM] = RAIL_SCALE * torch.tensor([0, 0.009, 0.011, 0.008])
    torch.testing.assert_close(pull_prefix(obs, 0.01), obs[:2])
    with pytest.raises(ValueError, match="nonempty prefix"):
        pull_prefix(obs, 0.112)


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
