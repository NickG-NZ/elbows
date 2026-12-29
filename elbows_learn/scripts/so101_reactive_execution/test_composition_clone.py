"""Regression checks for offline supervision, goal pairing and its separation from PPO."""

from dataclasses import asdict

import pytest
import torch
from carry_ppo import configuration, imitation
from composition import Pair, nominal_plan
from composition_clone import demonstrations, fit
from composition_cylinder import overhead_transfer
from composition_demos import accepted, collect_teacher
from composition_fixture_demos import brace_drawer, door_actions
from composition_policy import STATE_DIM, CompositionActor
from composition_ppo import learner


def test_teacher_filters_incidental_unsafe_and_unpaired_saves():
    pair = Pair("pick_place", "roll", "box")
    joint = torch.ones(4, 5, dtype=torch.bool)
    joint[1, 2] = False  # Fails the pass instruction.
    joint[3, 3] = False  # Fails without the disturbance.
    unsafe = torch.zeros_like(joint)
    unsafe[0, 4] = True
    replay = torch.tensor([False, True, False, False, False])
    kept = accepted(pair, {"joint": joint.flatten(), "unsafe_release": unsafe.flatten()}, replay).view_as(joint)
    assert kept[0].tolist() == [True, False, False, False, False]
    assert torch.equal(kept[1:], joint[1:])
    assert joint[0].all()


def test_fold_enforced_at_collection_and_loading(tmp_path):
    pair = Pair("drawer", "roll", None)
    with pytest.raises(ValueError, match="training pairs"):
        collect_teacher(pair, 123, 1, None)
    torch.save({"pair": asdict(pair)}, tmp_path / "holdout.pt")
    with pytest.raises(ValueError, match="training combinations"):
        demonstrations(tmp_path, 0)


def test_action_labels_and_reaction_sampling_are_separate_from_live_ppo(tmp_path):
    torch.manual_seed(142)
    actor = CompositionActor()
    samples = torch.zeros(117, 2, STATE_DIM + 6)
    samples[:, :, STATE_DIM:] = actor(samples[0, :, :STATE_DIM]).detach() + 0.025
    data = {
        "pair": asdict(Pair("drawer", "tip", None)),
        "seed": 19,
        "count": 1,
        "indices": torch.tensor([0, 2]),
        "launch": torch.tensor([10, 10]),
        "samples": samples,
    }
    torch.save(data, tmp_path / "teacher.pt")
    groups, info = demonstrations(tmp_path, 0)
    assert info["sampling_groups"] == {"drawer/control": 117, "drawer/save": 117, "drawer/reaction": 100}
    cfg = configuration(1e-7, 0.0025, 12)
    model, _ = learner(actor, cfg)
    assert cfg.imitation_weight(1) == 0.1 and cfg.imitation_weight(12) > 0 and cfg.imitation_weight(13) == 0
    old = imitation(model, groups, torch.Generator()).item()
    assert old == pytest.approx(300, rel=1e-5)
    tracker = [p.clone() for p in actor.track.parameters()]
    fit(actor, groups, 24, 14)
    assert imitation(model, groups, torch.Generator()).item() < old / 10
    for p, q in zip(tracker, actor.track.parameters(), strict=True):
        assert torch.equal(p, q) and not q.requires_grad


def test_fixture_scripts_wait_for_the_disturbance():
    ticks = torch.tensor([200, 221])
    plan = nominal_plan("door", 2, 1)
    _, reach, _, resume = door_actions(plan, ticks, torch.tensor([-1, 1]))
    early = torch.arange(len(plan))[:, None] < ticks
    assert not reach[early].any() and not resume[early].any()
    assert reach[~early].any() and resume[~early].any()
    action = torch.randn(2, 6)
    assert torch.equal(brace_drawer(action, 199 - ticks), action)
    assert not torch.equal(brace_drawer(action, 240 - ticks), action)


def test_cylinder_script_is_control_only_on_the_quiet_transfer():
    plan = nominal_plan("pick_place", 2, 1)
    reference = overhead_transfer(plan)
    assert torch.equal(reference[0], plan[0])
    assert torch.equal(reference[-30:], plan[-30:])
    with pytest.raises(ValueError, match="721"):
        overhead_transfer(plan[:-1])
    data, report = collect_teacher(Pair("pick_place", "tip", "cylinder"), 24005, 2, None)
    assert report["kept"][0] == 0
    assert report["outcomes"]["still"]["pickup"] == 2
    assert data["samples"].shape == (721, sum(report["kept"]), STATE_DIM + 6)


def test_replay_uses_still_commands_and_requires_nominal_completion(monkeypatch):
    import composition_evaluate

    pair = Pair("drawer", "tip", None)
    count = 3
    actions = torch.linspace(-2, 2, 9)[:, None].expand(-1, 6)

    def run(pair, batch, seed, act, *, perturb_carry):
        assert perturb_carry
        for tick in range(len(batch[0])):
            act(tick, actions)
        joint = torch.ones(9, dtype=torch.bool)
        joint[-1] = False
        return {"joint": joint}

    def replay(pair, seed, quiet, *, overhead, perturb_carry):
        assert overhead == "high" and perturb_carry
        assert torch.equal(quiet, actions[-count:].clamp(-1, 1).expand_as(quiet))
        return torch.tensor([True, False, False])

    monkeypatch.setattr(composition_evaluate, "run_policy", run)
    monkeypatch.setattr(composition_evaluate, "quiet_replay", replay)
    result = composition_evaluate.evaluate_pair(
        torch.nn.Identity(), pair, 117, count, overhead="high", perturb_carry=True
    )
    assert result["push"]["joint"].all()
    assert result["push"]["diversion_joint"].tolist() == [False, True, False]
