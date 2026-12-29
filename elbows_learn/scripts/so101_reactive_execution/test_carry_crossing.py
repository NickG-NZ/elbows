"""Physical and scoring checks independent of the local neural checkpoint."""

import pytest
import torch
from carry import PARAMETERS, SUBSTEPS, CarryPolicy, transfer, world
from carry_actor import OBS_DIM, CarryInputs
from carry_crossing import CASES, EVENTS, crossings, outcomes, simulate_crossing, write_scene
from carry_setdown import LAUNCH, early_roll, scripted_roll
from elbows_sim.tasks.so101_catch_roll import body_z_axis


@pytest.mark.parametrize("event", EVENTS)
def test_stop_and_pass_share_scene_and_launch(event, tmp_path):
    batch = crossings(event, 123, 2)
    for values in (batch.trials.tick, batch.trials.speed, batch.initial, batch.delta):
        torch.testing.assert_close(values[:2], values[2:4])
    assert batch.delta[0, 1] < 0 < batch.delta[1, 1]
    assert not batch.delta[-2:].any()
    axis = body_z_axis(batch.initial[:, 3:7])
    if event == "slide":
        assert (axis[:, 2] == 1).all()
        assert not batch.delta[:, 3:].any()
    else:
        assert (axis[:, 2].abs() < 1e-6).all()
        # The bottom of the rolling cylinder has zero velocity relative to the table.
        offset = torch.tensor([0.0, 0.0, -batch.size[0]]).expand_as(axis)
        torch.testing.assert_close(
            batch.delta[:, :3] + torch.linalg.cross(batch.delta[:, 3:], offset), torch.zeros_like(axis)
        )
        assert bool(batch.delta[0, 0]) == (event == "diagonal")

    path = tmp_path / "scene.xml"
    write_scene(batch, path)
    plan = transfer()[:, None].repeat(1, len(batch.pass_goal), 1)
    inputs = CarryInputs(plan, size=batch.size, pass_goal=batch.pass_goal)
    sim = world(plan.shape[1], mjcf=path)
    try:
        ids = torch.arange(plan.shape[1])
        sim.reset(ids)
        sim.set_body_state("post", ids, batch.initial)
        obs = inputs.observe(0, sim, torch.zeros(len(ids), 2, dtype=torch.bool))
        assert obs[:, OBS_DIM - 1].tolist() == [0, 0, 1, 1, 0, 0, 0, 0]
        obs[:, OBS_DIM - 1] = 0
        torch.testing.assert_close(obs[:2], obs[2:4])
        torch.testing.assert_close(obs[0, OBS_DIM - 7 : OBS_DIM - 4], torch.tensor([*batch.size, 0.0]) * 10)
    finally:
        sim.close()


@pytest.fixture(scope="module")
def early_trace():
    return scripted_roll(record=True)


def test_free_jaw_intercept_regrasp_and_delivery(early_trace):
    trace = early_trace
    for field in ("q", "post", "block", "command"):
        torch.testing.assert_close(trace[field][:LAUNCH, 0], trace[field][:LAUNCH, 1])
    metrics = outcomes(early_roll(), trace)
    assert metrics["success"].all()
    assert metrics["in_tray"].tolist() == [False, True, False, False]
    assert metrics["set_down_and_regrasp"].tolist() == [True, False, False, False]
    assert not metrics["payload_hit"].any()
    assert metrics["clean_touch"].tolist() == [True, False, False, False]
    assert not metrics["unsafe_release"].any()
    contact = trace["jaw_contact"][:, 0]
    assert contact.any()
    assert trace["table_only"][contact, 0].all()
    assert trace["gripped"][torch.where(contact)[0][-1] + 1 :, 0].any()
    assert not metrics["touched"][1:].any()


@pytest.mark.parametrize("fault", ["early", "no_contact", "occupied", "lost_support", "pass_touch", "propped"])
def test_no_credit_for_accidental_or_unsafe_stop(early_trace, fault):
    trace = {key: value.clone() for key, value in early_trace.items()}
    start = LAUNCH * SUBSTEPS
    if fault == "early":
        trace["forearm_contact"][start - 1, 0] = True
    elif fault == "no_contact":
        trace["jaw_contact"][:, 0] = False
    elif fault == "occupied":
        trace["jaw_contact"][start + 1, 0] = True
    elif fault == "lost_support":
        trace["gripped"][start + 1, 0] = False
    elif fault == "pass_touch":
        trace["forearm_contact"][start + 1, 1] = True
    else:
        trace["forearm_contact"][-1, 0] = True
    metrics = outcomes(early_roll(), trace)
    assert not metrics["success"][int(fault == "pass_touch")]
    if fault in ("early", "no_contact", "occupied", "propped"):
        assert not metrics["clean_touch"][0]
    assert bool(metrics["lost_support_within_second"][0]) == (fault == "lost_support")


@pytest.mark.parametrize("event", EVENTS)
def test_fast_objects_reach_the_trays_and_slow_objects_stay(event):
    batch = crossings(event, 2468, 2)
    n = len(CASES) * 2
    plan = transfer()[:, None].repeat(1, n, 1)
    tracker = CarryPolicy(torch.zeros(n, PARAMETERS), plan[0], torch.zeros(n))

    def act(tick, sim, support):
        command, pan = tracker(plan[tick], sim.joint_pos(), sim.body_state("post"), sim.body_state("block")[:, 2])
        return sim.action_of(command), pan

    trace = simulate_crossing(batch, plan, act, record=False)
    metrics = outcomes(batch, trace)
    assert metrics["held_at_launch"].all() and metrics["delivery"].all()
    assert metrics["in_tray"].tolist() == [True] * 4 + [False] * 4
    assert metrics["on_table"].tolist() == [False] * 4 + [True] * 4
    assert not metrics["success"][:2].any()
    assert metrics["success"][2:4].all()
