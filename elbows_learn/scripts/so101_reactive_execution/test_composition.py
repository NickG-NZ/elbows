"""Independent task selection, matched disturbances and real handle motion."""

from collections import Counter
from itertools import product

import pytest
import torch
from carry_crossing import CASES, EVENTS
from composition import HOLDOUTS, TIP_CASES, Pair, door_angle_deg, matrix, measure, playback, scenarios, scene
from elbows_sim.tasks.so101_motions import FAMILIES
from elbows_sim.tasks.so101_tracking import PREVIEW
from evaluate_fixtures import evaluate, motion_previews


def test_hold_out_entire_task_objective_pairs():
    expected = set(product(FAMILIES, ("upright", "intercept")))
    held = Counter()
    for fold in range(len(HOLDOUTS)):
        train = set(matrix(fold, "train"))
        test = set(matrix(fold, "held_out"))
        assert train | test == set(matrix(fold, "diagnostic"))
        training_pairs = {(p.task, p.objective) for p in train}
        held_pairs = {(p.task, p.objective) for p in test}
        assert training_pairs.isdisjoint(held_pairs)
        assert len(training_pairs) == 6
        assert training_pairs | held_pairs == expected
        assert {p.task for p in train} == set(FAMILIES)
        assert {p.objective for p in train} == {"upright", "intercept"}
        held.update(held_pairs)
    assert held == Counter(expected)
    assert {p.event for p in matrix(0, "held_out") if p.task == "drawer"} == set(EVENTS)


def test_matched_controls_and_independent_plans():
    n = 3
    for task in FAMILIES:
        payload = "box" if task == "pick_place" else None
        plan, pushes, _ = scenarios(Pair(task, "tip", payload), n, 12)
        assert len(pushes.tick) == len(TIP_CASES) * n
        assert not pushes.speed[-n:].any()
        for event in EVENTS:
            reference, trials, crossing = scenarios(Pair(task, event, payload), n, 12)
            assert len(trials.tick) == len(CASES) * n
            for batch in (*plan.split(n, dim=1), *reference.split(n, dim=1)):
                torch.testing.assert_close(batch, plan[:, :n])
            for tick in trials.tick.split(n):
                torch.testing.assert_close(tick, pushes.tick[:n])
            _, _, other = scenarios(Pair("general", event, None), n, 12)
            torch.testing.assert_close(crossing.initial, other.initial)
            torch.testing.assert_close(crossing.delta, other.delta)
            torch.testing.assert_close(crossing.delta[:n], crossing.delta[n : 2 * n])
            assert not crossing.pass_goal[:n].any() and crossing.pass_goal[n : 2 * n].all()


def test_payload_geometry_varies_independently_of_disturbance():
    for payload in ("box", "cylinder"):
        pair = Pair("pick_place", "roll", payload)
        _, _, batch = scenarios(pair, 1, 123)
        tree = scene(pair, batch)
        assert tree.find("worldbody/body[@name='block']/geom").get("type") == payload
        assert tree.find("worldbody/body[@name='post']/geom").get("type") == "cylinder"


def test_tracking_previews_use_seconds_and_hold_the_endpoint():
    path = torch.arange(60)[:, None].expand(-1, 6) / 50
    path[-3:] = path[-1:].clone()
    frames = motion_previews(path).view(len(path), len(PREVIEW), 12)
    torch.testing.assert_close(frames[1, :, :6], path[1 + torch.tensor(PREVIEW)])
    torch.testing.assert_close(frames[1, :, 6:], torch.ones(len(PREVIEW), 6))
    torch.testing.assert_close(frames[-1, :, :6], path[-1].expand(len(PREVIEW), -1))
    assert not frames[-1, :, 6:].any()


@pytest.mark.parametrize("task,unit", [("door", "N m"), ("drawer", "N")])
def test_friction_probe_separates_fixture_resistance_from_motor_friction(task, unit):
    starts = torch.zeros(1, 6)
    free = evaluate(task, 0, starts, None)
    nominal = evaluate(task, 1, starts, None)
    assert free["sampled_peak_friction_exact_start"] == 0
    assert nominal["unit"] == unit
    assert 0 < nominal["sampled_peak_friction_exact_start"] <= nominal["frictionloss"] + 1e-6
    assert nominal["success"] == [True]
    if task == "door":
        assert nominal["angle_deg"][0] >= 90 and nominal["withdrawn"] == [True]


@pytest.mark.parametrize("task,event", [("door", "tip"), ("drawer", "roll")])
def test_physical_pulls_and_disturbed_controls(task, event):
    pair = Pair(task, event, None)
    plan, trials, crossing = scenarios(pair, 1, 1001)
    log = playback(pair, plan, trials, crossing)
    result = measure(pair, plan, trials, crossing, log)
    assert result["nominal"].all()
    assert result["joint"][-1] and not result["joint"][0]
    assert not result["protected"][0]
    assert (log["handle"][-1, :, 1].abs() > 0.03).all() == (task == "door")
    if event == "roll":
        # Stop and pass have identical physics. Unmodified playback succeeds only at passing.
        torch.testing.assert_close(log["post"][:, 0], log["post"][:, 1])
        assert result["joint"][1]
    if task == "door":
        # In the still control the arm lets go after the initial pull and then
        # contacts the panel again. The first pull alone used to pass.
        angle = door_angle_deg(log["handle_rot"][:, -1])
        assert 20 < angle[545] < 45
        assert log["handle"][0, -1, 0] - log["handle"][545, -1, 0] > 0.065
        assert not log["environment_contact"][545:600, -1].any()
        assert log["environment_contact"][700:975, -1].any()
        assert result["angle_deg"][-1] >= 90
        # Neither an arm still bracing the panel nor a door swinging shut passes.
        for key, value in (("environment_contact", True), ("handle_rot", log["handle_rot"][545])):
            changed = {**log, key: log[key].clone()}
            changed[key][-2] = value
            assert not measure(pair, plan, trials, crossing, changed)["nominal"].any()
    # Even perfect reference tracking cannot pass if the fixture stayed shut.
    log["q"] = plan
    log["handle"] = log["handle"][:1].expand_as(log["handle"])
    log["handle_rot"] = log["handle_rot"][:1].expand_as(log["handle_rot"])
    assert not measure(pair, plan, trials, crossing, log)["nominal"].any()
