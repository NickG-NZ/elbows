"""Optional contact and free-body measurements inside a Warp control step."""

import torch
import warp as wp
from torch import Tensor


@wp.kernel
def _contacts(
    substep: int,
    count: wp.array[int],
    worlds: wp.array[int],
    geoms: wp.array[wp.vec2i],
    labels: wp.array2d[int],
    events: wp.array2d[int],
):
    i = wp.tid()
    if i < count[0]:
        pair = geoms[i]
        if pair[0] >= 0 and pair[1] >= 0:
            bits = labels[pair[0], pair[1]]
            if bits != 0:
                wp.atomic_or(events, substep, worlds[i], bits)


@wp.kernel
def _motion(
    substep: int,
    geom: int,
    velocity: int,
    positions: wp.array2d[wp.vec3],
    velocities: wp.array2d[float],
    motion: wp.array3d[float],
):
    i = wp.tid()
    pos = positions[i, geom]
    for j in range(3):
        motion[substep, i, j] = pos[j]
        motion[substep, i, j + 3] = velocities[i, velocity + j]


class SubstepTrace:
    """Device buffers overwritten on every control step, including during graph replay."""

    def __init__(self, sim, labels: Tensor, geom: str, body: str):
        n = sim.model.ngeom
        if labels.shape != (n, n) or labels.dtype != torch.int32 or not torch.equal(labels, labels.T):
            raise ValueError("Expected a symmetric int32 mask for every geometry pair")
        self.geom = sim.model.geom(geom).id
        if sim.model.geom_bodyid[self.geom] != sim.model.body(body).id:
            raise ValueError("Geometry must belong to the measured free body")
        self.velocity = sim._free[body][1]
        shape = (sim.scene.decimation, sim.num_envs)
        self.events = torch.zeros(*shape, device=sim.device, dtype=torch.int32)
        self.motion = torch.empty(*shape, 6, device=sim.device)
        self._events = wp.from_torch(self.events)
        self._motion = wp.from_torch(self.motion)
        self._labels = wp.from_torch(labels.to(sim.device).contiguous())

    def record(self, data, substep: int) -> None:
        if substep == 0:
            self._events.zero_()
        contacts = data.contact
        wp.launch(
            _contacts,
            dim=data.naconmax,
            inputs=[substep, data.nacon, contacts.worldid, contacts.geom, self._labels, self._events],
        )
        wp.launch(
            _motion,
            dim=self.events.shape[1],
            inputs=[substep, self.geom, self.velocity, data.geom_xpos, data.qvel, self._motion],
        )
