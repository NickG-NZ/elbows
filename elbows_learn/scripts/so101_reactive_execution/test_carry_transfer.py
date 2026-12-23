"""Exercise payload conditioning and closed-loop carry with no local checkpoints required."""

from pathlib import Path

import carry_transfer
import pytest
import torch
from carry import BINS, RELEASE, SUBSTEPS, transfer, world
from carry_actor import INPUT_DIM, OBS_DIM, TRACK_DIM, Actor, CarryInputs, PayloadActor
from carry_clone import fit_payload, perturb
from carry_transfer import CASES, demonstration_targets, run, scenarios
from elbows_sim.tasks.so101_tracking import HISTORY, MOTION_DIM, PREVIEW


@pytest.fixture(autouse=True)
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        try:
            yield
        finally:
            torch.set_num_threads(previous)


def test_reach_actor_unchanged_before_and_after_cloning(tmp_path: Path):
    original = Actor()
    path = tmp_path / "reach.pt"
    torch.save(original.state_dict(), path)
    actor = PayloadActor.from_reach(path)
    observations = torch.randn(32, INPUT_DIM)
    reach = observations[:, :OBS_DIM]
    expected = original(reach).detach()
    torch.testing.assert_close(actor(observations), expected, rtol=0, atol=0)
    demos = torch.cat((observations, expected + 0.1), -1)
    unchanged = demos.clone()
    fit_payload(actor, demos, steps=4, seed=1, jitter=True)
    torch.testing.assert_close(demos, unchanged)
    assert not torch.equal(actor(observations), expected)
    torch.testing.assert_close(actor(reach), expected, rtol=0, atol=0)
    for name, weights in original.state_dict().items():
        assert torch.equal(actor.state_dict()[name], weights)
    restored = PayloadActor()
    restored.load_state_dict(actor.state_dict())
    torch.testing.assert_close(restored(observations), actor(observations))


def test_noise_preserves_plan_goal_and_support():
    obs = torch.zeros(5, INPUT_DIM)
    perturb(obs)
    assert obs[:, MOTION_DIM:TRACK_DIM].abs().sum() > 0
    assert obs[:, :MOTION_DIM].count_nonzero() == 0
    assert obs[:, OBS_DIM - 1].count_nonzero() == 0
    # Destination, contact bits and rate history are untouched.
    assert obs[:, OBS_DIM + 9 :].count_nonzero() == 0


def test_motion_preview_previous_command_and_payload():
    plan = transfer()[:, None, :]
    inputs = CarryInputs(plan)
    sim = world(1)
    try:
        ids = torch.arange(1)
        sim.reset(ids)
        sim.set_joint_state(ids, plan[0], torch.zeros_like(plan[0]))
        first = inputs.observe(0, sim, torch.zeros(1, 2, dtype=torch.bool))
        assert first.shape == (1, INPUT_DIM)
        preview = first[0, :MOTION_DIM].view(len(PREVIEW), 12)
        torch.testing.assert_close(preview[:, :6], plan[list(PREVIEW), 0])
        initial = first[0, MOTION_DIM:TRACK_DIM].view(HISTORY, 18)
        torch.testing.assert_close(initial, initial[:1].expand_as(initial))
        torch.testing.assert_close(initial[0, 12:], sim.action_of(plan[0])[0])
        assert first[0, OBS_DIM - 1] == 0
        inputs.previous_action = torch.full((1, 6), 0.3)
        second = inputs.observe(1, sim, torch.tensor([[True, False]]))
        torch.testing.assert_close(second[:, MOTION_DIM + 12 : MOTION_DIM + 18], inputs.previous_action)
        assert second[0, -BINS - 2 : -BINS].tolist() == [1, 0]
        last = inputs.observe(len(plan) - 1, sim, torch.zeros(1, 2, dtype=torch.bool))
        torch.testing.assert_close(last[0, :MOTION_DIM].view(-1, 12)[:, :6], plan[-1].expand(len(PREVIEW), -1))
    finally:
        sim.close()


def test_matched_push_and_teacher_only_adjustment():
    n = 3
    trials, plan = scenarios(246, n)
    assert len(trials.speed) == len(CASES) * n
    for case in (1, 2):
        span = slice(case * n, (case + 1) * n)
        torch.testing.assert_close(trials.tick[span], trials.tick[:n])
        torch.testing.assert_close(trials.speed[span], trials.speed[:n])
        torch.testing.assert_close(plan[:, span, :5], plan[:, :n, :5])
        assert (plan[:, span, 5] != plan[:, :n, 5]).any(0).all()
    original = plan.clone()
    adjusted = demonstration_targets(plan)
    torch.testing.assert_close(original, plan)
    torch.testing.assert_close(adjusted[RELEASE, :, 3], plan[RELEASE, :, 3] + 0.05)
    torch.testing.assert_close(adjusted[:, :, 5], plan[:, :, 5])
    torch.testing.assert_close(adjusted[:500], plan[:500])


def test_student_has_no_teacher_and_receives_only_past_contacts(monkeypatch):
    trials, plan = scenarios(355, 1)
    trials.tick[:] = 3
    plan = plan[:26]
    seen = []

    def observe(obs):
        seen.append(obs)
        return obs[:, MOTION_DIM + 12 : MOTION_DIM + 18]

    def unexpected_teacher(*args):
        pytest.fail("Student must never query the carry teacher")

    monkeypatch.setattr(carry_transfer, "teacher", unexpected_teacher)
    original = carry_transfer.rollout

    def check(*args):
        log = original(*args)
        support = torch.stack([log["gripped"], log["on_table"]], dim=-1)[SUBSTEPS - 1 :: SUBSTEPS]
        torch.testing.assert_close(torch.stack(seen)[1:, :, -BINS - 2 : -BINS], support[:-1].float())
        return log

    monkeypatch.setattr(carry_transfer, "rollout", check)
    metrics, data = run(trials, plan, observe)
    assert data is None and not metrics["pickup"].any() and not metrics["delivery"].any()
    torch.testing.assert_close(seen[2][0], seen[2][-1])
    assert not torch.equal(seen[3][0], seen[3][-1])


def test_motion_probe_only_masks_post_observations(monkeypatch):
    trials, plan = scenarios(92, 1)
    trials.tick[:] = 5
    seen = []

    def observe(obs):
        seen.append(obs)
        return obs[:, MOTION_DIM + 12 : MOTION_DIM + 18]

    monkeypatch.setattr(
        carry_transfer, "launches", lambda seed, n: carry_transfer.Trials(trials.tick[:n], trials.speed[:n])
    )
    monkeypatch.setattr(carry_transfer, "request_plans", lambda pushes, seed: plan[:26, :1])
    result = carry_transfer.motion_probe(observe, 92, 1)
    assert result["pre_push_max_action_delta"] == 0
    assert result["neither"] == 1
    # At the push, both arms have the same state. Only the live view sees the velocity jump.
    torch.testing.assert_close(seen[5][0, :TRACK_DIM], seen[5][1, :TRACK_DIM])
    assert not torch.equal(seen[5][0], seen[5][1])
    torch.testing.assert_close(seen[5][1], seen[5][2])
