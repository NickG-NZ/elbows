"""SO-101 CPU experiment. Carry a free block across a table while protecting a free cylinder."""

from dataclasses import dataclass, replace
from pathlib import Path

import torch
from elbows_sim.tasks.so101_catch_roll import So101CatchRoll
from torch import Tensor

from elbows_sim import make_sim

HZ = 50
DESTINATION = torch.tensor([0.176, 0.21])
CARRY_START = 180  # block must be clear of the table by 3.6 s
RELEASE = 586  # first open command, after lowering inside the target
BINS = 6
BIN_STEPS = 5
WINDOW = BINS * BIN_STEPS
PARAMETERS = 2 * BINS + 2


def world(count: int):
    # Same arm, jaws and calibrated setpoint response as the rolling-cylinder experiment.
    scene = replace(
        So101CatchRoll().scene,
        name="carry_and_brace",
        assets={"mjcf": Path(__file__).with_name("carry.xml")},
        bodies=("block", "post"),
        cameras=("angled", "main", "aux"),
        physics_dt=0.0025,
        decimation=8,
        max_constraint_rows=256,
    )
    return make_sim("mujoco", scene, count, "cpu")


def transfer() -> Tensor:
    """Joint-space waypoints from the desk rig's pickup IK with a 22 degree approach."""
    above, pick, lift, middle, over, lower, withdraw = [
        [0.7021931859, -0.2319669416, 0.1991709129, 1.2325472579, -0.8612399158],
        [0.7021937621, -0.099123752, 0.6246427065, 0.6742325128, -0.8612397725],
        [0.7021928229, -0.1404498659, -0.2263343667, 1.5665365651, -0.8612411083],
        [-0.0225162435, -0.2350050123, -0.1063345183, 1.528175055, -1.5430023873],
        [-1.0000745895, 0.1035232069, -0.4060808147, 1.4981760364, -2.4777101773],
        [-1.0000740866, 0.0585346995, 0.1851806138, 0.9519026833, -2.4777086352],
        [-1.000074691, 0.0833864023, -0.3331788531, 1.4454134029, -2.4777102512],
    ]
    stages = [
        (above, 0.50, 1, 10),
        (pick, 0.50, 55, 18),
        (pick, -0.02, 30, 12),
        (lift, -0.02, 65, 4),
        (middle, -0.02, 135, 0),
        (over, -0.02, 177, 6),
        (lower, -0.02, 65, 8),
        (lower, 0.50, 30, 15),
        (withdraw, 0.50, 60, 30),
    ]
    previous = torch.tensor([*above, 0.5], dtype=torch.float64)
    segments = []
    for pose, jaw, ramp, hold in stages:
        goal = torch.tensor([*pose, jaw], dtype=torch.float64)
        u = (torch.arange(1, ramp + hold + 1, dtype=torch.float64) / ramp).clamp_max(1)[:, None]
        segments.append(previous + (goal - previous) * u.square() * (3 - 2 * u))
        previous = goal
    plan = torch.cat(segments).float()
    assert plan[RELEASE, -1] > plan[RELEASE - 1, -1]
    return plan


class CarryPolicy:
    """Learn a shoulder-pan correction from 600 ms of cylinder motion. The plan drives the other joints."""

    def __init__(self, weights: Tensor, initial: Tensor):
        self.weights = weights
        self.rates = torch.zeros(len(initial), WINDOW)
        self.previous = initial.clone()
        self.command = initial.clone()
        self.trim = torch.zeros_like(initial)

    def __call__(self, plan: Tensor, joints: Tensor, post: Tensor) -> tuple[Tensor, Tensor]:
        self.rates = torch.roll(self.rates, 1, dims=1)
        self.rates[:, 0] = (-post[:, 10] / 1.2).clamp(-2, 2)
        rates = self.rates.view(len(joints), BINS, BIN_STEPS).mean(-1)
        features = torch.cat((rates, rates.abs() * rates), dim=-1)
        # Learn how the response varies as the shoulder turns away from the post.
        # A zero logit recovers the velocity-only controller. No clock or event label.
        bearing = torch.atan2(-post[:, 1], post[:, 0])
        angle = bearing - joints[:, 0]
        gain = 2 * torch.sigmoid(self.weights[:, -2] + self.weights[:, -1] * angle)
        pan = 0.5 * torch.tanh(gain * (features * self.weights[:, :-2]).sum(1))
        target = plan.repeat(len(joints), 1)
        target[:, 0] += pan
        # Gravity trim and damping adapted from the 30 Hz LEGO pickup expert for 50 Hz.
        self.trim = (self.trim + 0.035 * (target - joints)).clamp(-0.085, 0.085)
        requested = target + self.trim - 4 * (joints - self.previous)
        requested[:, 5] = target[:, 5]
        self.previous = joints.clone()
        self.command = requested.clamp(joints - 0.14, joints + 0.14).clamp(self.command - 0.08, self.command + 0.08)
        return self.command, pan


@dataclass
class Trials:
    tick: Tensor
    speed: Tensor

    def repeat(self, count: int) -> "Trials":
        return Trials(self.tick.repeat(count), self.speed.repeat(count))


class Contacts:
    """CPU diagnostic for the named meshes, sampled after each control tick just like the pickup probe."""

    def __init__(self, sim):
        m = sim.model
        self.geoms = m.geom_bodyid
        self.block = m.geom("payload").id
        self.post = m.geom("cylinder").id
        self.table = m.geom("table").id
        self.jaws = {m.geom(name).id for name in ("fixed_jaw", "moving_jaw")}
        self.forearm = m.body("lower_arm_link").id

    def read(self, data):
        block = set()
        post = set()
        for a, b in data.contact.geom[: data.ncon]:
            if a == self.block or b == self.block:
                block.add(b if a == self.block else a)
            if a == self.post or b == self.post:
                post.add(b if a == self.post else a)
        post.discard(self.table)
        links = {self.geoms[g] for g in post}
        return (
            block == self.jaws,
            block == {self.table},
            self.forearm in links,
            bool(links - {self.forearm}),
        )


@torch.no_grad()
def simulate(trials: Trials, weights: Tensor, record: bool = False) -> dict[str, Tensor]:
    """Disturb the post by changing its velocity once. No push parameters enter the controller."""
    n = len(trials.tick)
    if weights.shape != (n, PARAMETERS) or trials.speed.shape != (n,):
        raise ValueError("Expected a speed and one policy parameter vector per rollout")
    sim = world(n)
    try:
        plan = transfer()
        ids = torch.arange(n)
        sim.reset(ids)
        initial = plan[0].repeat(n, 1)
        sim.set_joint_state(ids, initial, torch.zeros_like(initial))
        control = CarryPolicy(weights, initial)
        probe = Contacts(sim)
        trace = []
        for t, ref in enumerate(plan):
            hit = ids[(trials.tick == t) & (trials.speed != 0)]
            if len(hit):
                post = sim.body_state("post")[hit].clone()
                post[:, 8] += trials.speed[hit]
                post[:, 10] -= trials.speed[hit] / 0.15
                sim.set_body_state("post", hit, post)
            command, pan = control(ref, sim.joint_pos(), sim.body_state("post"))
            sim.set_action(sim.action_of(command))
            sim.step()
            contacts = torch.tensor([probe.read(d) for d in sim.datas])
            sample = {
                "block": sim.body_state("block").clone(),
                "post": sim.body_state("post").clone(),
                "contacts": contacts,
                "pan": pan,
            }
            if record:
                sample.update(
                    q=sim.joint_pos().clone(), tip=sim.frame_pos("gripper_frame_link").clone(), command=command
                )
            trace.append(sample)
        return {key: torch.stack([step[key] for step in trace]) for key in trace[0]}
    finally:
        sim.close()


def score(trials: Trials, log: dict[str, Tensor]) -> dict[str, Tensor]:
    """Require a continuous carry and simultaneous, unsupported rest for the final half second."""
    post = log["post"]
    block = log["block"]
    held, placed, forearm, other = log["contacts"].unbind(2)
    tilt = torch.rad2deg(2 * torch.asin(post[:, :, 4:6].norm(dim=-1).clamp_max(1)))
    tail = slice(-(HZ // 2), None)
    upright = (
        (tilt[tail] < 5)
        & (post[tail, :, 2] > 0.145)
        & (post[tail, :, 7:10].norm(dim=-1) < 0.01)
        & (post[tail, :, 10:].norm(dim=-1) < 0.1)
        & ~forearm[tail]
        & ~other[tail]
    ).all(0) & (tilt.amax(0) < 45)
    distance = (block[:, :, :2] - DESTINATION).norm(dim=-1)
    carry = (held[CARRY_START:RELEASE] & (block[CARRY_START:RELEASE, :, 2] > 0.03)).all(0)
    delivery = (
        carry
        & (distance[RELEASE] < 0.035)
        & (placed[tail] & (distance[tail] < 0.035) & (block[tail, :, 7:10].norm(dim=-1) < 0.01)).all(0)
    )
    early = torch.arange(len(block))[:, None] < trials.tick
    valid = ~(forearm & early).any(0) & ~other.any(0)
    success = upright & delivery & valid
    return {
        "success": success,
        "delivery": delivery,
        "carry": carry,
        "upright": upright,
        "forearm": forearm.any(0),
        "clean_contacts": valid,
        "peak": tilt.amax(0),
        "final": tilt[-1],
        "error_mm": 1000 * distance[-1],
        "reward": success.float()
        - 0.18 * log["pan"].abs().sum(0) / 25
        + 0.2 * delivery.float()
        + 0.1 * torch.exp(-tilt[tail].mean(0) / 10)
        - 0.1 * (~valid).float(),
    }
