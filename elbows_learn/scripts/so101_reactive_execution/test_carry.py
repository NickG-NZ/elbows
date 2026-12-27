"""Regression checks for the contact-rich SO-101 carry pilot."""

import json
from pathlib import Path

import pytest
import torch
from carry import CARRY_START, HZ, RELEASE, SUBSTEPS, Trials, score, simulate, transfer
from carry_search import launches, rank_candidates
from grip_search import select_gain


@pytest.fixture(scope="module")
def policy():
    return json.loads(Path(__file__).with_name("carry_policy.json").read_text())


@pytest.fixture(scope="module")
def weights(policy):
    return torch.tensor(policy["weights"])


@pytest.fixture(scope="module")
def comparison(weights):
    # One successful reaction from the CPU pilot. Replay the exact push with the correction
    # disabled, then remove the push without changing the plan or the learned weights.
    case = launches(4099, 32)
    trials = Trials(case.tick[8].repeat(3), case.speed[8].repeat(3))
    trials.speed[-1] = 0
    batch = torch.stack([weights, torch.zeros_like(weights), weights])
    return trials, simulate(trials, batch, record=True)


def test_continuous_carry_and_resumption(comparison):
    trials, trace = comparison
    tick = int(trials.tick[0])
    for key in ["q", "block", "post", "command"]:
        initial = trace[key][:tick]
        torch.testing.assert_close(initial, initial[:, :1].expand_as(initial), atol=1e-5, rtol=0)
    result = score(trials, trace)
    assert result["delivery"].all()
    assert result["success"].tolist() == [True, False, True]
    assert result["forearm"].tolist() == [True, True, False]

    assert not result["unsafe_release"].any()
    assert not result["set_down_and_regrasp"].any()
    last_contact = int(torch.where(trace["forearm_contact"][:, 0])[0][-1]) // SUBSTEPS
    grip = trace["gripped"][:, 0]
    assert grip[CARRY_START * SUBSTEPS : RELEASE * SUBSTEPS].all()
    assert (grip & trace["on_table"][:, 0])[CARRY_START * SUBSTEPS :].any()
    assert RELEASE - last_contact > 6 * HZ
    assert trace["block"][RELEASE, 0, 1] - trace["block"][last_contact, 0, 1] > 0.28
    error = (trace["tip"][:, 0] - trace["tip"][:, 2]).norm(dim=1)
    assert error.max() > 0.015
    assert error[last_contact + HZ :].max() < 0.010
    assert (trace["tip"][-1, 0] - trace["block"][-1, 0, :3]).norm() > 0.06


@pytest.mark.parametrize(
    ("tick", "field", "value"),
    [
        (-1, "table_only", False),
        (-1, "forearm_contact", True),
        (255, "other_contact", True),
        (255, "jaw_contact", True),
        (100, "forearm_contact", True),
    ],
)
def test_cannot_prop_post_or_use_occupied_gripper_or_other_links(comparison, tick, field, value):
    trials, trace = comparison
    altered = trace[field].clone()
    altered[tick * SUBSTEPS + 3, 0] = value
    assert not score(trials, {**trace, field: altered})["success"][0]


def test_report_final_block_orientation_independently_of_delivery(comparison):
    trials, trace = comparison
    block = trace["block"].clone()
    block[-1, 0, 3:7] = torch.tensor([0.5**0.5, 0.5**0.5, 0, 0])
    result = score(trials, {**trace, "block": block})
    assert result["final_block_tilt_deg"][0].item() == pytest.approx(90)
    assert result["delivery"][0]


@pytest.mark.parametrize("tick", [300, RELEASE + 1])
def test_even_one_unsupported_substep_fails_despite_recovery(comparison, tick):
    trials, trace = comparison
    grip = trace["gripped"].clone()
    step = tick * SUBSTEPS + 3
    assert grip[step, 0] and not trace["on_table"][step, 0]
    grip[step, 0] = False
    result = score(trials, {**trace, "gripped": grip})
    assert result["upright"][0] and result["landed_at_target"][0]
    assert result["unsafe_release"][0] and not result["delivery"][0]
    assert not result["success"][0] and result["reward"][0] == -1


@pytest.mark.parametrize(("field", "offset"), [("gripped", 0), ("slow", -1), ("on_target", 0)])
def test_check_handoff_at_touchdown_even_if_block_finishes_on_target(comparison, field, offset):
    trials, trace = comparison
    table = trace["on_table"][:, 0]
    landing = int(torch.where(~table[:-1] & table[1:])[0][-1]) + 1
    altered = trace[field].clone()
    altered[landing + offset, 0] = False
    result = score(trials, {**trace, field: altered})
    assert not result["success"][0]
    assert bool(result["unsafe_release"][0]) == (field != "on_target")


@pytest.mark.parametrize("start", [245, 555])
def test_grip_feedback_rejects_premature_opening_and_releases_at_goal(comparison, weights, policy, start):
    trials, trace = comparison
    plan = transfer()
    plan[start : start + 40, -1] = 0.5
    push = Trials(trials.tick[:2], trials.speed[:2])
    gains = torch.tensor([0.0, policy["grip_gain"]])
    log = simulate(push, weights.expand(2, -1), plan=plan, grip_gain=gains)
    result = score(push, log)
    assert result["upright"][0] and result["unsafe_release"][0]
    assert not result["delivery"][0] and not result["success"][0]
    assert result["reward"][0] < score(trials, trace)["reward"][1]
    assert not result["unsafe_release"][1] and result["success"][1]
    assert not result["set_down_and_regrasp"][1]


def test_controlled_set_down_regrasp_then_brace_and_deliver(comparison, weights, policy):
    trials, _ = comparison
    # Reverse the pickup at the source, open, then pick up again. Keep the push at
    # the same point in the subsequent carry. This tests feasibility, not a learned choice.
    plan = transfer()
    extended = torch.cat((plan[:195], plan[84:195].flip(0), plan[66:]))
    push = Trials(trials.tick[:1] + len(extended) - len(plan), trials.speed[:1])
    trace = simulate(push, weights[None], plan=extended, grip_gain=torch.tensor([policy["grip_gain"]]))
    result = score(push, trace)
    assert result["set_down_and_regrasp"][0] and result["success"][0]
    # Allow one jaw to brush the block as the gripper moves away. Require at least
    # 100 ms of continuous support by the table alone before the second pickup.
    free = trace["table_only"][195 * SUBSTEPS : 365 * SUBSTEPS, 0]
    assert free.unfold(0, HZ * SUBSTEPS // 10, 1).all(1).any()


def test_drops_take_priority_over_mean_reward():
    rewards = torch.tensor([[1.3, 1.3, -1.0], [0.1, 0.1, 0.1], [0.2, 0.2, 0.2]])
    assert rank_candidates(rewards, rewards == -1).tolist() == [2, 1, 0]


def test_tied_gains_favour_the_middle_of_the_tested_range():
    gains = torch.tensor([-50.0, -40.0, -30.0, -20.0])
    rewards = torch.tensor([[1.0], [1.0], [1.0], [0.1]])
    assert select_gain(gains, rewards, rewards == -1) == -40.0
