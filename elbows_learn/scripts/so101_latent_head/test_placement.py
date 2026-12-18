import numpy as np
import pytest
import torch
from placement import score_placement
from rollout import BASKET


@pytest.mark.parametrize(
    ("loss", "open_at", "over_tray", "on_floor", "placed"),
    [
        (7, 6, True, True, True),
        (4, 6, True, True, False),  # Slipped, then happened to land in the tray.
        (7, 6, False, True, False),  # Released outside the tray and bounced in.
        (7, 6, True, False, False),  # Came to rest on another surface.
    ],
)
def test_first_release_and_settling(loss, open_at, over_tray, on_floor, placed):
    steps = np.arange(30)
    blocks = np.tile([*BASKET, 0.010], (len(steps), 1))
    blocks[:loss, 2] = 0.045
    if not over_tray:
        blocks[:loss, 0] -= 0.1
    tips = blocks.copy()
    tips[loss:, 2] += 0.06
    supported = steps < loss
    commands = (steps >= open_at) * 0.15
    score = score_placement(blocks, tips, supported, supported, (steps > loss) & on_floor, commands, 0, 0.0, open_at)
    assert score["placed"] is placed
    assert score["first_jaw_loss_tick"] == loss


@pytest.mark.parametrize(("seed", "count"), [(1400018022, 3), (1400034036, 5)])
def test_soft_fin_expert_places_and_replays_from_reset(seed, count):
    from scripted_expert import run
    from varied_pickup import environment, reset_case, sample_case

    case = sample_case(seed, count)
    sim, ik, rig, _ = environment(count)
    result, rows = run(sim, ik, rig, "a", initial_q=case["initial_q"], objects=case["objects"], check_placement=True)
    assert result["success"] and result["placement_check"]["placed"]
    assert any(
        p["status"] == "placed" and all(p[k] == v for k, v in result["planning"]["selected"].items())
        for p in result["planning"]["previews"]
    )
    # A demonstration must reproduce the accepted transfer in one uninterrupted trial.
    reset_case(sim, case)
    for row in rows:
        sim.set_action(sim.action_of(torch.tensor([row["command"]], dtype=torch.float32)))
        sim.step()
    np.testing.assert_allclose(sim.frame_pos(result["target"])[0], result["final_brick_m"], atol=1e-4, rtol=0)
