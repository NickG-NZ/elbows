"""Regression checks for the contact-rich SO-101 carry pilot."""

import json
from pathlib import Path

import pytest
import torch
from carry import CARRY_START, HZ, RELEASE, Trials, score, simulate
from carry_search import launches


@pytest.fixture(scope="module")
def comparison():
    # One successful reaction from the CPU pilot. Replay the exact push with the correction
    # disabled, then remove the push without changing the plan or the learned weights.
    case = launches(4099, 32)
    trials = Trials(case.tick[8].repeat(3), case.speed[8].repeat(3))
    trials.speed[-1] = 0
    weights = torch.tensor(json.loads(Path(__file__).with_name("carry_policy.json").read_text())["weights"])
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

    grip, _, forearm, other = trace["contacts"][:, 0].unbind(1)
    last_contact = int(torch.where(forearm)[0][-1])
    assert not other.any()
    assert grip[CARRY_START:RELEASE].all()
    assert RELEASE - last_contact > 6 * HZ
    assert trace["block"][RELEASE, 0, 1] - trace["block"][last_contact, 0, 1] > 0.28
    error = (trace["tip"][:, 0] - trace["tip"][:, 2]).norm(dim=1)
    assert error.max() > 0.015
    assert error[last_contact + HZ :].max() < 0.010
    assert (trace["tip"][-1, 0] - trace["block"][-1, 0, :3]).norm() > 0.06


@pytest.mark.parametrize(
    ("tick", "channel", "value"), [(300, 0, False), (-1, 1, False), (-1, 2, True), (255, 3, True), (100, 2, True)]
)
def test_cannot_drop_block_prop_post_or_use_other_links(comparison, tick, channel, value):
    trials, trace = comparison
    contacts = trace["contacts"].clone()
    contacts[tick, 0, channel] = value
    assert not score(trials, {**trace, "contacts": contacts})["success"][0]
