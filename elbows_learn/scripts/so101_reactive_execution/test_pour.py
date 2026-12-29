"""Check the causal timing and volume accounting of the tabletop pour."""

import math

import numpy as np
import pytest
from pour import CAPACITY, ICE_RATIO, ML, RATE, SIDE, START, experiment, motion, plan, rollout


@pytest.fixture(scope="module")
def trials():
    return experiment()


def test_parked_pitcher_keeps_water_and_ice():
    q = plan()
    data = rollout(motion(q[:1].expand_as(q)))
    assert not data["released"].any()
    assert not data["flow_ml_s"].any()
    assert not data["spill_ml"].any()


def test_volume_balance_including_stream_and_displacement(trials):
    traces, _ = trials
    for trace in traces.values():
        liquid = trace["pitcher_ml"] + trace["glass_ml"] + trace["air_ml"] + trace["spill_ml"]
        np.testing.assert_allclose(liquid, START * ML, atol=1e-8, rtol=0)
        occupied = trace["glass_ml"] + trace["ice_ml"] + trace["free_ml"]
        np.testing.assert_allclose(occupied, CAPACITY * ML, atol=1e-8, rtol=0)
        assert np.all(np.diff(trace["spill_ml"]) >= 0)
        assert trace["air_ml"].max() > 5
        assert trace["air_ml"][-1] == 0


def test_only_ice_pour_overflows_on_matched_motion(trials):
    traces, results = trials
    for key in ("joints", "flow_ml_s", "pitcher_ml"):
        np.testing.assert_array_equal(traces["plain"][key], traces["ice"][key])
    assert results["plain"]["free_ml"] > 5
    assert results["plain"]["spill_ml"] == 0
    ice = results["ice"]
    assert ice["release_s"] < ice["water_contact_s"] < ice["overflow_s"]
    assert 12 < ice["spill_ml"] < 25
    assert ice["peak_displacement_ml"] == pytest.approx(SIDE**3 * ML)
    assert ice["final_displacement_ml"] == pytest.approx(ICE_RATIO * SIDE**3 * ML, abs=0.05)


def test_release_follows_angle_instead_of_clock(trials):
    traces, _ = trials
    ice = traces["ice"]
    poses = (ice["joints"], ice["origin"], ice["frame"])
    retained = rollout(poses, release=math.radians(80))
    assert not retained["released"].any()
    assert retained["spill_ml"][-1] == 0


def test_scripted_rollback_preserves_prefix_and_shows_latency_cost(trials):
    traces, results = trials
    time = results["filmed_command_s"]
    assert time > results["ice"]["water_contact_s"]
    cut = round(time * RATE)
    for key, values in traces["ice"].items():
        np.testing.assert_array_equal(values[:cut], traces["rollback"][key][:cut])
    save = traces["rollback"]
    assert save["air_ml"][cut - 1] > 5
    assert save["spill_ml"][-1] == 0
    assert 0 < save["free_ml"][-1] < 8
    assert abs(save["angle_deg"][-1]) < 1
    sweep = {r["delay_ticks"]: r["spill_ml"] for r in results["rollback"]}
    assert sweep[7] == 0 < sweep[8] < sweep[15]
