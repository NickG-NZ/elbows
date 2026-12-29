"""Reference changes and perturbations must preserve the matched intervention experiment."""

import pytest
import torch
from composition import Pair, scenarios
from composition_clone import cache, demonstrations, family_draws
from composition_demos import collect_teacher
from composition_policy import STATE_DIM, CompositionActor
from composition_ppo import carry_noise


def test_geometry_plan_depends_on_payload_only():
    pair = Pair("pick_place", "tip", "cylinder")
    original = scenarios(pair, 2, 131)[0]
    low = scenarios(pair, 2, 131, overhead="low")[0]
    high = scenarios(pair, 2, 131, overhead="high")[0]
    assert not torch.equal(original, low) and not torch.equal(low, high)
    for plan in (low, high):
        assert torch.equal(plan[0], original[0])
        assert torch.equal(plan[-25:], original[-25:])
    for event in ("roll", "diagonal", "slide"):
        p, trial, crossing = scenarios(Pair("pick_place", event, "cylinder"), 2, 11, overhead="high")
        assert torch.equal(high[:, :1].expand_as(p), p)
        _, old_trial, old_crossing = scenarios(Pair("pick_place", event, "cylinder"), 2, 11)
        assert torch.equal(trial.tick, old_trial.tick)
        assert torch.equal(crossing.delta, old_crossing.delta)
        assert torch.equal(scenarios(Pair("pick_place", event, "box"), 2, 11, overhead="high")[0][:, :6], original)


def test_matched_noise_is_reproducible_across_controls_and_replay():
    xy, commands = carry_noise(721, 5, 4, 921)
    assert xy.abs().amax() <= 0.001
    assert 0.00096 < commands.std() < 0.00104
    for batch in xy.chunk(4):
        assert torch.equal(batch, xy[:5])
    for batch in commands.chunk(4, 1):
        assert torch.equal(batch, commands[:, :5])
    assert not torch.equal(xy[0], xy[1])
    assert torch.equal(commands, carry_noise(721, 5, 4, 921)[1])
    assert not torch.equal(commands, carry_noise(721, 5, 4, 922)[1])


def test_new_plan_records_only_complete_controls_and_rejects_mixed_references(tmp_path):
    pair = Pair("pick_place", "tip", "cylinder")
    data, report = collect_teacher(pair, 29005, 2, None, overhead="low")
    assert data["overhead"] == "low" and report["kept"][0] == 0
    assert data["indices"].ge(2).all()
    assert data["indices"].numel() > 0
    plan = scenarios(pair, 2, 29005, overhead="low")[0]
    assert torch.equal(data["samples"][:, :, :6], plan[:, data["indices"]])
    torch.save(data, tmp_path / "low.pt")
    torch.save({**data, "overhead": "high"}, tmp_path / "high.pt")
    with pytest.raises(ValueError, match="Mixed cylinder"):
        demonstrations(tmp_path, 0)


@pytest.mark.parametrize("wide", [False, True])
def test_rehearsal_freezes_previous_feedback_targets(wide):
    actor = CompositionActor(wide=wide)
    obs = torch.randn(4, STATE_DIM)
    labels = torch.randn(4, 6)
    group = torch.cat([obs, labels], dim=1)
    with torch.no_grad():
        actor.feedback[-1].bias.fill_(0.125)
        base, features = actor.encode(obs)
        expected = actor.feedback(features)
        old = cache(actor, group, retain=True)
        new = cache(actor, group)
        actor.feedback[-1].bias.zero_()
    assert torch.equal(old[:, :-6], new[:, :-6])
    torch.testing.assert_close(old[:, -6:], expected)
    torch.testing.assert_close(new[:, -6:], labels - base)
    assert not old.requires_grad
    assert not torch.equal(old[:, -6:], actor.feedback(features))


def test_balanced_sampling_divides_a_family_budget_among_its_groups():
    names = [
        f"{family}/{group}"
        for family in ("general", "box", "door", "drawer")
        for group in ("save", "reaction", "control")
    ]
    assert family_draws(names + ["cylinder/control"]) == [34] * 12 + [102]
