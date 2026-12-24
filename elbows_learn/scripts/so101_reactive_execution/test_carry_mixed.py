"""Checks for causal branch selection and return training, without local checkpoints."""

import torch
from carry import transfer
from carry_actor import INPUT_DIM, OBS_DIM
from carry_choice import alternatives, duplicate, expected_return, fading_weight, reward
from carry_crossing import CASES
from carry_mixed import MixedActor, context
from carry_mixed_data import demonstrations, early_crossings, lift_crossings
from carry_setdown import LAUNCH
from elbows_sim.tasks.so101_tracking import MOTION_DIM


def test_pairs_are_adjacent_within_cases():
    for batch in (early_crossings(110, 5), lift_crossings(111, 5)):
        repeated = duplicate(batch)
        for real, doubled in (
            (batch.initial, repeated.initial),
            (batch.delta, repeated.delta),
            (batch.trials.tick, repeated.trials.tick),
            (batch.trials.speed, repeated.trials.speed),
            (batch.pass_goal, repeated.pass_goal),
        ):
            torch.testing.assert_close(real, doubled[::2])
            torch.testing.assert_close(real, doubled[1::2])
        assert repeated.pass_goal.view(len(CASES), -1).all(1).tolist() == [False, True, False, False]
        torch.testing.assert_close(repeated.delta[:10], repeated.delta[10:20])
    demo = early_crossings(111, 5, demonstration=True)
    assert (demo.trials.tick == LAUNCH).all()


def test_fade_and_analytic_gradient_value_safe_delivery():
    weights = [fading_weight(step, 600) for step in range(600)]
    assert weights[0] == 1 and weights[399] > 0 and not any(weights[400:])
    assert weights == sorted(weights, reverse=True)
    value = reward(
        {
            "unsafe_release": torch.tensor([True, False, False, False]),
            "delivery": torch.tensor([False, False, True, True]),
            "success": torch.tensor([False, False, False, True]),
        }
    )
    assert value.tolist() == [-2.0, 0.0, 1.0, 2.0]
    logits = torch.zeros(2, requires_grad=True)
    alternatives = value[[2, 3, 2, 0]].reshape(2, 2)
    score = expected_return(logits, alternatives)
    score.backward()
    torch.testing.assert_close(logits.grad, torch.tensor([0.125, -0.375]))


@torch.no_grad()
def test_two_motor_outputs_and_causal_commitment_reset():
    actor = MixedActor()
    obs = torch.zeros(2, INPUT_DIM)
    obs[:, :6] = transfer()[LAUNCH]
    obs[1, OBS_DIM - 1] = 1
    copy = obs.clone()
    features = context(obs)
    assert features.shape == (2, 41)
    assert (features[0] != features[1]).sum() == 1
    torch.testing.assert_close(obs, copy)
    motor = actor.motor(obs)
    torch.testing.assert_close(motor[0], motor[1])
    actor.route.weight.zero_()
    actor.route.bias.fill_(-1)
    actor.decision[-1].weight.zero_()
    actor.decision[-1].bias.fill_(-1)
    torch.testing.assert_close(actor(obs), motor[:, 0])
    actor.decision[-1].bias.fill_(1)
    torch.testing.assert_close(actor(obs), motor[:, 1])
    actor.decision[-1].bias.fill_(-1)
    torch.testing.assert_close(actor(obs), motor[:, 1])
    actor.reset()
    torch.testing.assert_close(actor(obs), motor[:, 0])
    actor.reset()
    actor.route.bias.fill_(1)
    torch.testing.assert_close(actor(obs), actor.original(obs))
    assert not actor.committed.any()
    torch.testing.assert_close(actor(obs[:, :OBS_DIM]), actor.original(obs[:, :OBS_DIM]))


def test_motor_reads_live_grip_and_state_without_observing_launch():
    actor = MixedActor()
    obs = torch.zeros(2, INPUT_DIM, requires_grad=True)
    actor.motor(obs).sum().backward()
    assert obs.grad[:, MOTION_DIM : MOTION_DIM + 18].abs().sum() > 0
    assert obs.grad[:, OBS_DIM + 11 : OBS_DIM + 13].abs().sum() > 0


def test_teacher_plan_never_leaks_into_student_preview():
    batch = early_crossings(311, 1, demonstration=True)
    _, samples = demonstrations(batch, interrupt=True)
    plans = samples[:, :, :MOTION_DIM]
    torch.testing.assert_close(plans, plans[:, :1].expand_as(plans))
    torch.testing.assert_close(plans[:, 0, :6], transfer())
    # The sampled action can diverge only after the physical launch. Its observation
    # on that first step differs from the pass twin by exactly one intent bit.
    torch.testing.assert_close(samples[:LAUNCH, 0, INPUT_DIM:], samples[:LAUNCH, 1, INPUT_DIM:])
    assert (samples[LAUNCH, 0, :INPUT_DIM] != samples[LAUNCH, 1, :INPUT_DIM]).nonzero().flatten().tolist() == [
        OBS_DIM - 1
    ]
    assert not torch.equal(samples[LAUNCH:, 0, INPUT_DIM:], samples[LAUNCH:, 1, INPUT_DIM:])


def test_duplicate_run_scores_both_choices_at_the_same_observation():
    actor = MixedActor()
    batch = early_crossings(811, 1)
    before = batch.initial.clone()
    obs, scores = alternatives(actor, batch)
    assert scores.shape == (4, 2)
    assert obs.shape == (4, 41)
    torch.testing.assert_close(before, batch.initial)
    assert actor.committed is None
    assert torch.isfinite(scores).all()
