"""Batch the composition benchmark on MuJoCo Warp, retaining the CPU scoring predicates."""

from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from carry import DESTINATION, MAX_LANDING_SPEED, SUBSTEPS, TARGET_RADIUS, Contacts, Trials, world
from carry_crossing import Crossing
from composition import FIXTURES, Pair, scene
from torch import Tensor

# A bit survives any number of contacts (including multiple points on a single jaw).
LEFT, RIGHT, TABLE, OTHER_SUPPORT, ARM, JAW, OTHER, TOP, TRAY, PAYLOAD = (1 << i for i in range(10))


def contact_labels(probe: Contacts) -> Tensor:
    """Encode the same sets of geometry pairs as Contacts.read()."""
    n = len(probe.geoms)
    labels = torch.zeros(n, n, dtype=torch.int32)
    jaws = dict(zip(sorted(probe.jaws), (LEFT, RIGHT), strict=True))
    for geom, body in enumerate(probe.geoms):
        support = TABLE if geom == probe.table else OTHER_SUPPORT | jaws.get(geom, 0)
        if geom in probe.environment:
            touch = TOP if geom == probe.table else TRAY if geom in probe.trays else 0
        elif geom in probe.jaws:
            touch = JAW
        else:
            touch = ARM if body == probe.forearm else OTHER
            if geom == probe.block:
                touch |= PAYLOAD
        labels[probe.block, geom] |= support
        labels[probe.post, geom] |= touch
    return labels | labels.T


def support_flags(events: Tensor) -> tuple[Tensor, Tensor]:
    jaws = LEFT | RIGHT
    return events & jaws == jaws, events & TABLE != 0


def decode(events: Tensor, motion: Tensor) -> dict[str, Tensor]:
    gripped, table = support_flags(events)
    return {
        "gripped": gripped,
        "on_table": table,
        "table_only": table & (events & OTHER_SUPPORT == 0),
        "forearm_contact": events & ARM != 0,
        "jaw_contact": events & JAW != 0,
        "other_contact": events & OTHER != 0,
        "slow": motion[..., 3:].square().sum(-1) <= MAX_LANDING_SPEED**2,
        "on_target": (motion[..., :2] - DESTINATION).square().sum(-1) < TARGET_RADIUS**2,
        "post_on_table": events & TOP != 0,
        "in_tray": events & TRAY != 0,
        "payload_contact": events & PAYLOAD != 0,
    }


class WarpRollouts:
    """Reuse one captured graph for each distinct physical scene and batch size."""

    def __init__(self):
        self.pool = {}

    def close(self):
        for sim, _ in self.pool.values():
            sim.close()
        self.pool.clear()

    def get(self, pair: Pair, crossing: Crossing | None, n: int, resistance: float):
        key = (pair.task, pair.payload, crossing.size if crossing else None, n, resistance)
        if key not in self.pool:
            with TemporaryDirectory() as folder:
                path = Path(folder) / "composition.xml"
                scene(pair, crossing, resistance=resistance).write(path)
                frames = ("handle",) if pair.task in FIXTURES else ()
                sim = world(n, mjcf=path, frames=frames, backend="mjwarp", device="cuda")
            trace = sim.trace_substeps(contact_labels(Contacts(sim)), "payload", "block")
            self.pool[key] = sim, trace
        return self.pool[key]

    def simulate(
        self,
        pair: Pair,
        plan: Tensor,
        trials: Trials,
        crossing: Crossing | None,
        act,
        *,
        initial_joints: Tensor | None,
        resistance: float,
    ) -> dict[str, Tensor]:
        steps, n = plan.shape[:2]
        sim, trace = self.get(pair, crossing, n, resistance)
        ids = torch.arange(n, device=sim.device)
        sim.reset(ids)
        if crossing is not None:
            sim.set_body_state("post", ids, crossing.initial)
            delta = crossing.delta
        else:
            delta = torch.zeros(n, 6)
            delta[:, 1] = trials.speed
            delta[:, 3] = -trials.speed / 0.15
        moving = (delta != 0).any(1)
        launches = {int(t): torch.where(moving & (trials.tick == t))[0].to(sim.device) for t in trials.tick.unique()}
        delta = delta.to(sim.device)
        initial = plan[0] if initial_joints is None else initial_joints
        sim.set_joint_state(ids, initial, torch.zeros_like(initial))
        events = trace.events.new_empty(steps, SUBSTEPS, n)
        motion = trace.motion.new_empty(steps, SUBSTEPS, n, 6)
        support = torch.zeros(n, 2, device=sim.device, dtype=torch.bool)
        samples = []
        for t in range(steps):
            if t in launches:
                hit = launches[t]
                post = sim.body_state("post")[hit]
                post[:, 7:] += delta[hit]
                sim.set_body_state("post", hit, post)
            command, _ = act(t, sim, support)
            sim.set_action(command)
            sim.step()
            events[t].copy_(trace.events)
            motion[t].copy_(trace.motion)
            support = torch.stack(support_flags(events[t, -1]), dim=1)
            sample = {"q": sim.joint_pos(), "post": sim.body_state("post")}
            if pair.payload:
                sample["block"] = sim.body_state("block")
            if pair.task in FIXTURES:
                sample.update(
                    handle=sim.frame_pos("handle"),
                    handle_rot=sim.frame_rot("handle"),
                    tip=sim.frame_pos("gripper_frame_link"),
                    environment_contact=sim.robot_contacts()[:, 1] > 0,
                )
            samples.append(sample)
        # Only transfer telemetry at the episode boundary. PPO samples stay on the GPU.
        log = {key: torch.stack([s[key] for s in samples]).cpu() for key in samples[0]}
        motion = motion.flatten(0, 1).cpu()
        failed = ~torch.isfinite(motion).all(dim=(0, 2))
        for values in log.values():
            failed |= ~torch.isfinite(values.reshape(steps, n, -1)).all(dim=(0, 2))
        log["sim_failed"] = failed
        log.update(decode(events.flatten(0, 1).cpu(), motion))
        return log
