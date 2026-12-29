"""Physical and timing checks for the SO-101 cord pull and rail interception."""

import numpy as np
import pytest
from carry import SUBSTEPS
from cord_scene import CORD, OPEN, SILL
from cord_shutter import DAMPING, FAST_DAMPING, RATE, TRIGGER, report, simulate


@pytest.fixture(scope="module")
def pair():
    return simulate(), simulate(delay=0)


def test_parked_arm_leaves_cord_hanging_and_rail_open():
    data, tick = simulate(parked=True, delay=0)
    assert tick is None
    assert not (data["held"] | data["rail_contact"] | data["impact"]).any()
    assert np.abs(data["height"] - OPEN).max() < 0.001
    assert data["height"][-1] - data["knob"][-1, 2] == pytest.approx(CORD, abs=0.003)


def test_nominal_pull_alone_triggers_the_descent(pair):
    (original, tick), (saved, catch_tick) = pair
    assert tick == catch_tick and tick is not None
    start = tick * SUBSTEPS
    for key, values in original.items():
        np.testing.assert_array_equal(values[:start], saved[key][:start])
    assert original["speed"][start - 1] > TRIGGER
    assert (original["speed"][SUBSTEPS - 1 : start - 1 : SUBSTEPS] <= TRIGGER).all()
    assert original["both"][:start].sum() > 0.8 * RATE
    assert not original["rail_contact"].any()
    baseline = report(original, tick)
    assert baseline["catch_s"] is None
    assert baseline["sill_mps"] > 0.19
    assert baseline["travel_m"] == pytest.approx(OPEN - SILL, abs=0.001)


def test_catch_requires_breaking_contact_then_supporting_the_underside(pair):
    (original, _), (data, tick) = pair
    result = report(data, tick, 0)
    assert result["release_s"] + 0.3 < result["catch_s"] < result["sill_s"]
    assert result["rail_touch_s"] == result["catch_s"]
    assert result["catch_gap_m"] > 0.07
    assert not result["cord_recontact"] and not data["table_hit"].any()
    assert not data["rail_contact"][-RATE:].any()
    assert data["under"].sum() > RATE
    assert result["rebound_m"] < 0.005
    assert result["final_gap_m"] < 0.001
    assert result["sill_mps"] < 0.05
    assert 0 < result["peak_contact_n"] < 10
    assert data["impact"].argmax() > original["impact"].argmax()


@pytest.mark.parametrize("damping,lag", [(DAMPING, 7), (FAST_DAMPING, 2)])
def test_late_contact_can_increase_impact(damping, lag):
    data, tick = simulate(delay=lag, damping=damping)
    result = report(data, tick, lag)
    assert result["response_s"] - result["trigger_s"] == pytest.approx(lag * SUBSTEPS / RATE)
    assert result["rail_touch_s"] < result["sill_s"]
    assert result["sill_mps"] > 0.30
    assert result["peak_contact_n"] > 30


def test_contact_after_sill_cannot_count_as_catch(pair):
    (data, tick), _ = pair
    under = data["under"].copy()
    under[np.argmax(data["impact"]) :] = True
    assert report({**data, "under": under}, tick)["catch_s"] is None
