import numpy as np
import pytest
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
