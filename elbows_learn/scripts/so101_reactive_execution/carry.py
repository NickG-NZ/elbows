"""SO-101 CPU experiment. Carry a free block across a table while protecting a free cylinder."""

from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import NamedTuple

import torch
from elbows_sim.core.sim import Sim
from elbows_sim.tasks.so101_catch_roll import So101CatchRoll, body_z_axis
from torch import Tensor

from elbows_sim import make_sim

HZ = 50
DESTINATION = torch.tensor([0.176, 0.21])
BLOCK_REST_Z = 0.022  # half-height in carry.xml, in metres
SUBSTEPS = 8  # 400 Hz physics, one action every 20 ms
CARRY_START = 180  # nominal plan landmark, not a release deadline
TARGET_RADIUS = 0.035
MAX_LANDING_SPEED = 0.10  # m/s, conservative pilot threshold for the block centre
RELEASE = 586  # first open command, after lowering inside the target
BINS = 6
BIN_STEPS = 5
WINDOW = BINS * BIN_STEPS
PARAMETERS = 2 * BINS + 2
CARRY_SCENE = Path(__file__).with_name("carry.xml")


def world(
    count: int,
    *,
    single_step: bool = False,
    mjcf: Path = CARRY_SCENE,
    frames: tuple[str, ...] = (),
    backend: str = "mujoco",
    device: str = "cpu",
):
    # Same arm, jaws and calibrated setpoint response as the rolling-cylinder experiment.
    base = So101CatchRoll().scene
    scene = replace(
        base,
        name="carry_and_brace",
        assets={"mjcf": mjcf},
        bodies=("block", "post"),
        frames=(*base.frames, *frames),
        cameras=("angled", "main", "aux"),
        physics_dt=1 / (HZ * SUBSTEPS),
        decimation=1 if single_step else SUBSTEPS,
        max_constraint_rows=256,
    )
    return make_sim(backend, scene, count, device)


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
    # Slightly more wrist flex lets the table support the load before the jaws separate.
    lower[3] += 0.04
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
    """Temporal shoulder correction and a linear jaw correction from privileged block height."""

    def __init__(self, weights: Tensor, initial: Tensor, grip_gain: Tensor):
        self.weights = weights
        self.grip_gain = grip_gain
        self.rates = torch.zeros(len(initial), WINDOW)
        self.previous = initial.clone()
        self.command = initial.clone()
        self.trim = torch.zeros_like(initial)

    def __call__(self, plan: Tensor, joints: Tensor, post: Tensor, block_z: Tensor) -> tuple[Tensor, Tensor]:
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
        target = plan.clone()
        target[:, 0] += pan
        # Signed gain in radians per metre. Zero follows every opening request.
        height = (block_z - BLOCK_REST_Z).clamp_min(0)
        target[:, 5] = (target[:, 5] + self.grip_gain * height).clamp(-0.02, 0.50)
        return self.servo(target, joints), pan

    def servo(self, target: Tensor, joints: Tensor) -> Tensor:
        # Gravity trim and damping adapted from the 30 Hz LEGO pickup expert for 50 Hz.
        self.trim = (self.trim + 0.035 * (target - joints)).clamp(-0.085, 0.085)
        requested = target + self.trim - 4 * (joints - self.previous)
        requested[:, 5] = target[:, 5]
        self.previous = joints.clone()
        self.command = requested.clamp(joints - 0.14, joints + 0.14).clamp(self.command - 0.08, self.command + 0.08)
        return self.command


@dataclass
class Trials:
    tick: Tensor
    speed: Tensor

    def repeat(self, count: int) -> "Trials":
        return Trials(self.tick.repeat(count), self.speed.repeat(count))


class ContactSample(NamedTuple):
    gripped: bool
    on_table: bool
    table_only: bool
    forearm_contact: bool
    jaw_contact: bool
    other_contact: bool
    slow: bool
    on_target: bool
    post_on_table: bool
    in_tray: bool
    payload_contact: bool


class Contacts:
    """Inspect both jaws and the table independently so a supported handoff is visible."""

    def __init__(self, sim):
        m = sim.model
        self.geoms = m.geom_bodyid
        self.block = m.geom("payload").id
        joint = int(m.body("block").jntadr[0])
        self.velocity = int(m.jnt_dofadr[joint])
        self.target_x, self.target_y = DESTINATION.tolist()
        self.post = m.geom("cylinder").id
        self.table = m.geom("table").id
        self.trays = {i for i, body in enumerate(self.geoms) if m.body(body).name in ("left_tray", "right_tray")}
        self.environment = self.trays | {i for i in range(m.ngeom) if m.geom(i).name in ("table", "floor")}
        self.jaws = {m.geom(name).id for name in ("fixed_jaw", "moving_jaw")}
        self.forearm = m.body("lower_arm_link").id

    def read(self, data) -> ContactSample:
        block = set()
        post = set()
        for a, b in data.contact.geom[: data.ncon]:
            if a == self.block or b == self.block:
                block.add(b if a == self.block else a)
            if a == self.post or b == self.post:
                post.add(b if a == self.post else a)
        post_on_table = self.table in post
        in_tray = bool(post & self.trays)
        post.difference_update(self.environment)
        links = {self.geoms[g] for g in post - self.jaws}
        x, y, _ = data.geom_xpos[self.block]
        v = data.qvel[self.velocity : self.velocity + 3]
        return ContactSample(
            self.jaws <= block,
            self.table in block,
            block == {self.table},
            self.forearm in links,
            bool(self.jaws & post),
            bool(links - {self.forearm}),
            bool(v @ v <= MAX_LANDING_SPEED**2),
            bool((x - self.target_x) ** 2 + (y - self.target_y) ** 2 < TARGET_RADIUS**2),
            post_on_table,
            in_tray,
            self.block in post,
        )


@torch.no_grad()
def simulate(
    trials: Trials,
    weights: Tensor,
    record: bool = False,
    *,
    plan: Tensor | None = None,
    grip_gain: Tensor | None = None,
) -> dict[str, Tensor]:
    """Disturb the post by changing its velocity once. No push parameters enter the controller."""
    n = len(trials.tick)
    if weights.shape != (n, PARAMETERS) or trials.speed.shape != (n,):
        raise ValueError("Expected a speed and one policy parameter vector per rollout")
    if plan is None:
        plan = transfer()
    if plan.ndim == 2:
        plan = plan[:, None, :].expand(-1, n, -1)
    if grip_gain is None:
        grip_gain = torch.zeros(n)
    if grip_gain.shape != (n,) or plan.shape[1:] != (n, 6):
        raise ValueError("Expected one grip gain and one six-joint plan per rollout")
    control = CarryPolicy(weights, plan[0], grip_gain)

    def act(tick: int, sim: Sim, support: Tensor) -> tuple[Tensor, Tensor]:
        command, pan = control(plan[tick], sim.joint_pos(), sim.body_state("post"), sim.body_state("block")[:, 2])
        return sim.action_of(command), pan

    return rollout(trials, plan, act, record=record)


@torch.no_grad()
def rollout(
    trials: Trials,
    plan: Tensor,
    act: Callable[[int, Sim, Tensor], tuple[Tensor, Tensor]],
    *,
    record: bool = False,
    mjcf: Path = CARRY_SCENE,
    initial_post: Tensor | None = None,
    velocity_delta: Tensor | None = None,
    frames: tuple[str, ...] = (),
    initial_joints: Tensor | None = None,
) -> dict[str, Tensor]:
    """Hold one normalized action for eight substeps. Only past support readings reach the policy."""
    n = len(trials.tick)
    if plan.ndim != 3 or plan.shape[1:] != (n, 6) or trials.speed.shape != (n,):
        raise ValueError("Expected time × worlds × six joint targets and one push per world")
    if velocity_delta is None:
        velocity_delta = plan.new_zeros(n, 6)
        velocity_delta[:, 1] = trials.speed
        velocity_delta[:, 3] = -trials.speed / 0.15
    moving = (velocity_delta != 0).any(1)
    sim = world(n, single_step=True, mjcf=mjcf, frames=frames)
    try:
        ids = torch.arange(n)
        sim.reset(ids)
        if initial_post is not None:
            sim.set_body_state("post", ids, initial_post)
        initial = (plan[0] if initial_joints is None else initial_joints).contiguous()
        sim.set_joint_state(ids, initial, torch.zeros_like(initial))
        probe = Contacts(sim)
        trace = []
        physics = []
        support = torch.zeros(n, 2, dtype=torch.bool)
        for t in range(len(plan)):
            hit = ids[(trials.tick == t) & moving]
            if len(hit):
                post = sim.body_state("post")[hit].clone()
                post[:, 7:] += velocity_delta[hit]
                sim.set_body_state("post", hit, post)
            action, pan = act(t, sim, support)
            sim.set_action(action)
            # Hold a single 50 Hz command. Sampling only at the end misses short drops.
            readings = []
            for _ in range(SUBSTEPS):
                sim.step()
                readings.append([probe.read(d) for d in sim.datas])
            physics.append(torch.tensor(readings, dtype=torch.bool))
            support = physics[-1][-1, :, :2]  # bilateral jaw contact and table contact
            sample = {
                "block": sim.body_state("block").clone(),
                "post": sim.body_state("post").clone(),
                "pan": pan,
            }
            for name in frames:
                sample[name] = sim.frame_pos(name).clone()
                sample[f"{name}_rot"] = sim.frame_rot(name).clone()
            if frames:
                sample["environment_contact"] = sim.robot_contacts()[:, 1] > 0
            if record:
                sample.update(
                    q=sim.joint_pos().clone(),
                    tip=sim.frame_pos("gripper_frame_link").clone(),
                    command=sim.target_of(action),
                )
            trace.append(sample)
        log = {key: torch.stack([step[key] for step in trace]) for key in trace[0]}
        log.update(zip(ContactSample._fields, torch.cat(physics).unbind(-1), strict=True))
        if record:
            # Keep the 50 Hz contact summary for the replay renderer.
            log["contacts"] = torch.stack(
                (
                    log["gripped"] & ~log["on_table"],
                    log["table_only"],
                    log["forearm_contact"],
                    log["jaw_contact"] | log["other_contact"],
                ),
                dim=-1,
            )[SUBSTEPS - 1 :: SUBSTEPS]
        return log
    finally:
        sim.close()


def support_outcomes(log: dict[str, Tensor]) -> dict[str, Tensor]:
    """Boolean traces are (physics step, world). A later catch cannot erase an unsupported interval."""
    jaws, table, slow, target = log["gripped"], log["on_table"], log["slow"], log["on_target"]
    airborne = jaws & ~table
    lifted = airborne.cummax(dim=0).values
    unsupported = lifted & ~jaws & ~table
    touchdown = ~table[:-1] & table[1:] & lifted[:-1]
    # Require overlap, and use the speed before impact rather than the post-impact reading.
    violation = unsupported.clone()
    violation[1:] |= touchdown & (~jaws[1:] | ~slow[:-1])
    unsafe = violation.any(0)
    # A temporary set-down followed by another lift is allowed. Sliding into the goal
    # after releasing elsewhere is not a delivery.
    released = lifted & log["table_only"]
    lifted_again = airborne & released.cummax(dim=0).values
    steps = torch.arange(1, len(table), device=table.device)[:, None]
    last_landing = torch.where(touchdown, steps, 0).amax(0)
    landed_at_target = target.gather(0, last_landing[None]).squeeze(0) & (last_landing > 0)
    return {
        "unsafe_release": unsafe,
        "first_unsafe_step": torch.where(unsafe, violation.int().argmax(0), -1),
        "set_down_and_regrasp": lifted_again.any(0) & ~unsafe,
        "landed_at_target": landed_at_target,
        "occupied_jaw_contact": (log["jaw_contact"] & ~released).any(0),
    }


def payload_outcomes(trials: Trials, log: dict[str, Tensor]) -> dict[str, Tensor]:
    """Judge the block independently of the other object's goal."""
    block = log["block"]
    support = support_outcomes(log)
    tail = slice(-(HZ // 2), None)
    last_half_second = slice(-(HZ // 2) * SUBSTEPS, None)
    distance = (block[:, :, :2] - DESTINATION).norm(dim=-1)
    # Require an actual pickup before the disturbance, independent of the planned opening tick.
    airborne = (log["gripped"] & ~log["on_table"]).unflatten(0, (-1, SUBSTEPS)).all(1)
    before = torch.arange(len(block))[:, None] < trials.tick
    lifted = (before & airborne & (block[:, :, 2] > 0.03)).any(0)
    carry = lifted & ~support["unsafe_release"]
    delivery = (
        carry
        & support["landed_at_target"]
        & log["table_only"][last_half_second].all(0)
        & ((distance[tail] < TARGET_RADIUS) & (block[tail, :, 7:10].norm(dim=-1) < 0.01)).all(0)
    )
    # Score the final half second, so a block that tips during withdrawal cannot pass.
    axis = body_z_axis(block[tail, :, 3:7].flatten(0, 1)).view(len(block[tail]), -1, 3)
    tilt = axis[:, :, 2].clamp(-1, 1).acos().rad2deg()
    spin = block[tail, :, 10:13].norm(dim=-1)
    upright_delivery = delivery & (tilt <= 10).all(0) & (spin <= 0.2).all(0)
    return {
        **support,
        "delivery": delivery,
        "upright_delivery": upright_delivery,
        "pickup": lifted,
        "carry": carry,
        "error_mm": 1000 * distance[-1],
        # A stable delivery can end on a different face. Track it without changing the task.
        "final_block_tilt_deg": tilt[-1],
    }


def tip_outcomes(trials: Trials, log: dict[str, Tensor], occupied_jaw_contact: Tensor) -> dict[str, Tensor]:
    """Score the post and its contacts independently of the nominal task."""
    post = log["post"]
    forearm, jaw, other = log["forearm_contact"], log["jaw_contact"], log["other_contact"]
    # Contact traces use physics time. Kinematic observations use controller time.
    last_half_second = slice(-(HZ // 2) * SUBSTEPS, None)
    tilt = torch.rad2deg(2 * torch.asin(post[:, :, 4:6].norm(dim=-1).clamp_max(1)))
    tail = slice(-(HZ // 2), None)
    upright = (
        (
            (tilt[tail] < 5)
            & (post[tail, :, 2] > 0.145)
            & (post[tail, :, 7:10].norm(dim=-1) < 0.01)
            & (post[tail, :, 10:].norm(dim=-1) < 0.1)
        ).all(0)
        & (tilt.amax(0) < 45)
        & ~forearm[last_half_second].any(0)
        & ~jaw[last_half_second].any(0)
        & ~other[last_half_second].any(0)
    )
    early = torch.arange(len(forearm))[:, None] < trials.tick * SUBSTEPS
    valid = ~((forearm | jaw) & early).any(0) & ~other.any(0) & ~occupied_jaw_contact
    return {
        "upright": upright,
        "forearm": forearm.any(0),
        "jaw_on_post": jaw.any(0),
        "clean_contacts": valid,
        "peak": tilt.amax(0),
        "final": tilt[-1],
        "tail_mean": tilt[tail].mean(0),
    }


def score(trials: Trials, log: dict[str, Tensor]) -> dict[str, Tensor]:
    """Require continuous support and simultaneous rest after the arm withdraws."""
    support = payload_outcomes(trials, log)
    delivery = support["delivery"]
    unsafe = support["unsafe_release"]
    tip = tip_outcomes(trials, log, support["occupied_jaw_contact"])
    mean_tilt = tip.pop("tail_mean")
    success = tip["upright"] & delivery & tip["clean_contacts"]
    return {
        **support,
        **tip,
        "success": success,
        "upright_success": success & support["upright_delivery"],
        # Dropping the block always loses, even if the post is saved or the block is recovered.
        "reward": torch.where(
            unsafe,
            -torch.ones_like(tip["final"]),
            success.float()
            - 0.18 * log["pan"].abs().sum(0) / 25
            + 0.2 * delivery.float()
            + 0.1 * torch.exp(-mean_tilt / 10)
            - 0.1 * (~tip["clean_contacts"]).float(),
        ),
    }
