"""Contact and release checks for the simulated LEGO pick-and-place task."""

import numpy as np
from rollout import BASKET, FPS, RADIUS, inside_basket

LIFT_HEIGHT_M = 0.015


class BrickContacts:
    """Read the target brick's contacts with the jaw meshes and the tray floor."""

    def __init__(self, sim, target):
        self.data = sim.datas[0]
        self.brick = sim.model.geom(f"{target}_brick").id
        self.half_size = sim.model.geom_size[self.brick]
        self.jaws = {sim.model.geom(n).id for n in ("fixed_jaw", "moving_jaw")}
        self.floor = sim.model.geom("basket_floor").id

    def table_clearance_m(self):
        """Lowest corner of the oriented target box above the pickup table (z=0)."""
        vertical = self.data.geom_xmat[self.brick].reshape(3, 3)[2]
        return float(self.data.geom_xpos[self.brick, 2] - np.abs(vertical) @ self.half_size)

    def read(self):
        pairs = self.data.contact.geom[: self.data.ncon]
        touched = {int(g) for pair in pairs if self.brick in pair for g in pair if g != self.brick}
        only_jaws = touched == self.jaws
        return only_jaws, only_jaws or touched == self.jaws | {self.floor}, touched == {self.floor}


def score_placement(blocks, tips, airborne, jaw_support, tray_floor, jaw_targets, start, surface, release_tick):
    """Follow the first established lift through first contact loss and the end of the replay."""
    settled_ticks = FPS // 2
    local_blocks = blocks - [0, 0, surface]
    settled = local_blocks[-settled_ticks:]
    settled_in_tray = bool(
        len(settled) == settled_ticks
        and all(tray_floor[-settled_ticks:])
        and inside_basket(settled).all()
        and np.linalg.norm(settled - settled[-1], axis=1).max() < 0.001
        and np.linalg.norm(blocks[-1] - tips[-1]) > 0.04
    )
    lifts = np.flatnonzero(airborne[:-2] & airborne[1:-1] & airborne[2:])
    first = int(lifts[0]) if len(lifts) else None
    losses = np.flatnonzero(~np.asarray(jaw_support[first:])) if first is not None else []
    lost = first + int(losses[0]) if len(losses) else None
    released_over_tray = False
    if lost is not None and release_tick is not None:
        held_xy = blocks[lost - 1, :2]
        # The issued jaw target must have opened since pickup.
        released_over_tray = bool(
            start + lost >= release_tick
            and jaw_targets[lost] - min(jaw_targets[first : lost + 1]) >= 0.02
            and np.linalg.norm(held_xy - BASKET) < RADIUS - 0.017
        )
    return {
        "first_airborne_tick": start + first if first is not None else None,
        "first_jaw_loss_tick": start + lost if lost is not None else None,
        "released_over_tray": released_over_tray,
        "settled_in_tray": settled_in_tray,
        "placed": released_over_tray and settled_in_tray,
    }
