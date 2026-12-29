"""Causal checks for nominal-only tabletop comparisons on CPU MuJoCo."""

import numpy as np
import pytest
from carry import SUBSTEPS
from nominal_failures import LEVELS, RATE, TIGHT_GRIP, VIAL_GRIP, plan, report, simulate


@pytest.mark.parametrize("task", LEVELS)
def test_parked_arm_does_not_trigger_event(task):
    for level in LEVELS[task]:
        trace = simulate(task, level, parked=True)
        assert not trace["jaw"].any()
        if task == "shutter":
            assert np.ptp(trace["height"]) < 0.001
            assert not trace["impact"].any()
            assert not trace["arm_contact"].any()
        elif task == "umbrellas":
            assert trace["tilt"].max() < 20
            assert trace["supported"][-1] == (level > 0)
        else:
            assert trace["height"].max() < 0.001
            assert trace["tilt"].max() < 1


def test_extracting_support_tips_only_the_leaning_umbrella():
    upright, leaning = [report("umbrellas", simulate("umbrellas", lean)) for lean in LEVELS["umbrellas"]]
    for case in (upright, leaning):
        assert case["extracted"] and not case["direct_arm_hit"]
    assert not upright["support_at_rest"] and upright["peak_deg"] < 1
    assert leaning["support_at_rest"] and leaning["initial_deg"] < 20
    assert leaning["lift_s"] < leaning["crossed_20_s"] < leaning["last_support_s"] < leaning["crossed_45_s"]
    assert leaning["final_deg"] > 80


def test_shutter_runs_ahead_and_hits_sill_after_push():
    damped, light = [report("shutter", simulate("shutter", damping)) for damping in LEVELS["shutter"]]
    for case in (damped, light):
        assert 0.20 < case["travel_m"] < 0.21
        assert 0 < case["first_touch_s"] < case["impact_s"]
    assert light["free_run_s"] > 0.05
    assert light["impact_s"] < damped["impact_s"]
    assert damped["impact_mps"] < 0.2 and light["impact_mps"] > 1.0


def test_vial_slips_during_fixed_grip_and_tighter_grip_costs_force():
    light, heavy = LEVELS["grasp"]
    nominal = report("grasp", simulate("grasp", light))
    slip = report("grasp", simulate("grasp", heavy))
    tight = report("grasp", simulate("grasp", heavy, grip=TIGHT_GRIP))
    for placed in (nominal, tight):
        assert placed["supported"] and placed["lost_s"] is None
        assert placed["target_error_m"] < 0.01 and placed["final_deg"] < 5
        assert placed["impact_mps"] < 0.1
    assert slip["lift_s"] < slip["lost_s"] < slip["landing_s"]
    assert slip["lift_m"] > 0.09 and slip["release_height_m"] > 0.05
    assert slip["impact_mps"] > 0.8 and not slip["supported"]
    tick = (round(slip["lost_s"] * RATE) - 1) // SUBSTEPS
    assert plan("grasp")[tick, 5].item() == pytest.approx(VIAL_GRIP)
    assert tight["peak_carry_contact_n"] > 2 * slip["peak_carry_contact_n"]


def test_upright_finish_cannot_hide_an_unsupported_landing():
    data = simulate("grasp", LEVELS["grasp"][0])
    land = round(report("grasp", data)["landing_s"] * RATE) - 1
    data["both"][land - 1] = False
    data["jaw"][land - 1] = False
    result = report("grasp", data)
    assert not result["supported"] and result["lost_s"] < result["landing_s"]
