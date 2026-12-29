"""Test the frozen carry actor on paired stop and pass commands during a block transfer."""

import argparse
import json
import xml.etree.ElementTree as ET
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from carry import CARRY_SCENE, HZ, SUBSTEPS, Trials, payload_outcomes, rollout, transfer
from carry_actor import ROOT, CarryInputs, PayloadActor
from elbows_sim.core.sim import Sim
from elbows_sim.scenes import ARM_TABLETOP_ROLL
from elbows_sim.tasks.so101_catch_roll import TABLE_X, TABLE_Y, horizontal_axis_quaternion
from torch import Tensor

CHECKPOINT = ROOT / "runs/reactive_execution/carry-neural/v1/warm.pt"
CASES = ("stop", "pass", "settle", "still")
EVENTS = ("roll", "diagonal", "slide")
HANDOVER = 210  # diagnostic only, after pickup and before the earliest disturbance


@dataclass
class Crossing:
    trials: Trials
    initial: Tensor
    delta: Tensor
    pass_goal: Tensor
    size: tuple[float, float]
    sliding: bool
    brake_tick: Tensor | None = None


def crossings(event: str, seed: int, count: int) -> Crossing:
    """Vary the lane and timing and alternate which side the object starts on."""
    if event not in EVENTS or count < 1:
        raise ValueError("Choose a known event and at least one start")
    rng = torch.Generator().manual_seed(seed)
    direction = (torch.arange(count) % 2 * 2 - 1).float()
    x = 0.212 + 0.036 * torch.rand(count, generator=rng)
    y = -direction * (0.274 + 0.008 * torch.rand(count, generator=rng))
    tick = torch.randint(230, 411, (count,), generator=rng)
    fast = 0.40 + 0.06 * torch.rand(count, generator=rng)
    slow = 0.045 + 0.035 * torch.rand(count, generator=rng)
    if event == "slide":
        fast *= 2.1
        slow = 0.36 + (slow - 0.045) * 3
    return paired_crossings(event, x, y, tick, fast, slow)


def paired_crossings(event: str, x: Tensor, y: Tensor, tick: Tensor, fast: Tensor, slow: Tensor) -> Crossing:
    """Only the goal differs between stop and pass. Settle and still keep the stop goal."""
    count = len(tick)
    direction = -y.sign()
    sliding = event == "slide"
    radius, half_length = (0.036, 0.04) if sliding else (0.032, 0.05)
    speed = torch.cat((fast, fast, slow, torch.zeros_like(fast)))
    heading = torch.full_like(direction, 0.12 if event == "diagonal" else 0.0)
    axis = torch.stack((heading.cos(), heading.sin(), torch.zeros_like(x)), dim=-1)
    initial = torch.zeros(count, 13)
    initial[:, 0] = x
    initial[:, 1] = y
    initial[:, 2] = half_length if sliding else radius
    if sliding:
        initial[:, 3] = 1
    else:
        initial[:, 3:7] = horizontal_axis_quaternion(axis)
    velocity = torch.stack((-axis[:, 1], axis[:, 0]), dim=-1) * direction[:, None]
    delta = torch.zeros(len(speed), 6)
    delta[:, :2] = velocity.repeat(len(CASES), 1) * speed[:, None]
    if not sliding:
        delta[:, 3] = -delta[:, 1] / radius
        delta[:, 4] = delta[:, 0] / radius
    return Crossing(
        Trials(tick.repeat(len(CASES)), speed),
        initial.repeat(len(CASES), 1),
        delta,
        torch.tensor([case == "pass" for case in CASES]).repeat_interleave(count),
        (radius, half_length),
        sliding,
    )


def tabletop_scene() -> ET.ElementTree:
    """Keep carry lighting, block and arm. Borrow the finite tabletop and trays from the reach task."""
    tree = ET.parse(CARRY_SCENE)
    scene = tree.find("worldbody")
    table = scene.find("geom[@name='table']")
    tabletop = ET.parse(ARM_TABLETOP_ROLL)
    top = tabletop.find("worldbody/geom[@name='table']")
    floor = tabletop.find("worldbody/geom[@name='floor']")
    del floor.attrib["material"]
    floor.set("rgba", "0.11 0.15 0.2 1")
    scene.append(floor)
    for key in ("type", "pos", "size"):
        table.set(key, top.attrib[key])
    trays = ET.parse(ARM_TABLETOP_ROLL.with_name("arm_tabletop_execution.xml"))
    scene.extend(trays.findall("worldbody/body"))
    return tree


def crossing_scene(batch: Crossing) -> ET.ElementTree:
    tree = tabletop_scene()
    post = tree.find("worldbody/body[@name='post']")
    radius, half_length = batch.size
    cylinder = post.find("geom")
    cylinder.set("size", f"{radius} {half_length}")
    cylinder.set("condim", "6")
    cylinder.set("friction", "0.05 0.005 0.0007" if batch.sliding else "0.8 0.005 0.0007")
    # Low-friction base on the can only. Preserve the table and jaw friction for the block.
    if batch.sliding:
        cylinder.set("priority", "1")
    band = post.find("site")
    band.set("pos", f"0 0 {half_length - 0.012}")
    band.set("size", f"{radius + 0.00015} 0.005")
    return tree


def write_scene(batch: Crossing, path: Path) -> None:
    crossing_scene(batch).write(path)


def run(
    batch: Crossing,
    actor: Callable[[Tensor], Tensor],
    *,
    replay: Tensor | None = None,
    record: bool = False,
    rotation: bool = False,
) -> dict[str, Tensor]:
    plan = transfer()[:, None].expand(-1, len(batch.pass_goal), -1)
    inputs = CarryInputs(plan, size=batch.size, pass_goal=batch.pass_goal, rotation=rotation)

    def act(tick: int, sim: Sim, support: Tensor) -> tuple[Tensor, Tensor]:
        obs = inputs.observe(tick, sim, support)
        if replay is not None and tick < len(replay):
            action = replay[tick].expand(len(obs), -1).contiguous()
        else:
            action = actor(obs).clamp(-1, 1)
        inputs.previous_action = action
        return action, sim.target_of(action)[:, 0] - plan[tick, :, 0]

    return simulate_crossing(batch, plan, act, record=record)


def simulate_crossing(
    batch: Crossing, plan: Tensor, act: Callable[[int, Sim, Tensor], tuple[Tensor, Tensor]], *, record: bool
) -> dict[str, Tensor]:
    def before_control(tick: int, sim: Sim, support: Tensor) -> tuple[Tensor, Tensor]:
        if batch.brake_tick is not None:
            ids = torch.where(batch.brake_tick == tick)[0]
            if len(ids):
                # A second external impulse cancels the straight roll. Keep the current pose
                # and let gravity and contacts act normally thereafter.
                state = sim.body_state("post")[ids].clone()
                state[:, 8] = 0
                state[:, 10] = 0
                sim.set_body_state("post", ids, state)
        return act(tick, sim, support)

    with TemporaryDirectory() as folder:
        path = Path(folder) / "crossing.xml"
        write_scene(batch, path)
        return rollout(
            batch.trials,
            plan,
            before_control,
            record=record,
            mjcf=path,
            initial_post=batch.initial,
            velocity_delta=batch.delta,
        )


def nominal_actions(actor: PayloadActor) -> Tensor:
    """Record one ordinary undisturbed transfer with the original upright post."""
    plan = transfer()[:, None]
    inputs = CarryInputs(plan)
    actions = []

    def act(tick: int, sim: Sim, support: Tensor) -> tuple[Tensor, Tensor]:
        action = actor(inputs.observe(tick, sim, support)).clamp(-1, 1)
        inputs.previous_action = action
        actions.append(action)
        return action, sim.target_of(action)[:, 0] - plan[tick, :, 0]

    rollout(Trials(torch.tensor([HANDOVER]), torch.zeros(1)), plan, act)
    return torch.stack(actions)


def outcomes(batch: Crossing, log: dict[str, Tensor], *, stop_only: bool = False) -> dict[str, Tensor]:
    """Require a real carry at launch, a safe delivery and an independently resting object."""
    payload = payload_outcomes(batch.trials, log)
    tick = batch.trials.tick
    physics = torch.arange(len(log["gripped"]))[:, None]
    before = physics < tick * SUBSTEPS
    airborne = log["gripped"] & ~log["on_table"]
    # An early loss of support during the reaction differs from a bad handoff on final descent.
    first_second = ~before & (physics < (tick + HZ) * SUBSTEPS)
    unsupported = ~log["gripped"] & ~log["on_table"]
    held = airborne.unflatten(0, (-1, SUBSTEPS)).all(1)
    idx = torch.arange(len(tick))
    carrying = held[tick - 1, idx] & (log["block"][tick - 1, idx, 2] > 0.03)

    crossing = crossing_outcomes(batch, log, payload["occupied_jaw_contact"], stop_only=stop_only)
    return {
        **payload,
        "held_at_launch": carrying,
        "lost_support_within_second": carrying & (first_second & unsupported).any(0),
        **crossing,
        "success": carrying & payload["delivery"] & crossing["goal"],
        "upright_success": carrying & payload["upright_delivery"] & crossing["goal"],
    }


def crossing_outcomes(
    batch: Crossing, log: dict[str, Tensor], occupied_jaw_contact: Tensor, *, stop_only: bool = False
) -> dict[str, Tensor]:
    """Score the protected object independently of the nominal task."""
    post = log["post"]
    tick = batch.trials.tick
    before = torch.arange(len(log["gripped"]))[:, None] < tick * SUBSTEPS
    tail = slice(-(HZ // 2), None)
    end = slice(-(HZ // 2) * SUBSTEPS, None)
    x, y, z = post[:, :, :3].unbind(-1)
    quiet = (post[tail, :, 7:10].norm(dim=-1) < 0.03).all(0)
    on_top = (x >= TABLE_X[0]) & (x <= TABLE_X[1]) & (y.abs() <= TABLE_Y[1]) & (z > 0)
    kept = on_top.all(0) & log["post_on_table"][end].all(0) & ~log["in_tray"].any(0) & quiet
    along = y[tail] * batch.delta[:, 1].sign()
    inside = (along > TABLE_Y[1]) & (along < 0.56) & (x[tail] > 0.06) & (x[tail] < 0.40) & (z[tail] < 0)
    passed = inside.all(0) & log["in_tray"][end].all(0) & quiet

    touch = log["forearm_contact"] | log["jaw_contact"] | log["other_contact"]
    valid = ~(touch & before).any(0) & ~log["other_contact"].any(0) & ~occupied_jaw_contact & ~touch[end].any(0)
    if stop_only:
        stop = torch.ones_like(batch.pass_goal)
    else:
        stop = torch.tensor([case == "stop" for case in CASES]).repeat_interleave(len(tick) // len(CASES))
    # Matching the physical outcome by accident, or striking the block with the cylinder, earns no save.
    clean_touch = valid & touch.any(0)
    intervention = clean_touch & kept
    goal = torch.where(stop, intervention, ~touch.any(0) & torch.where(batch.pass_goal, passed, kept))
    return {
        "touched": touch.any(0),
        "clean_touch": clean_touch,
        "payload_hit": log["payload_contact"].any(0),
        "on_table": kept,
        "in_tray": passed,
        "goal": goal,
    }


def evaluate(output: Path, actor: PayloadActor, event: str, seed: int, count: int, record: bool) -> None:
    batch = crossings(event, seed, count)
    replay = nominal_actions(actor)
    modes = {"uninterrupted": replay, "from_reset": None, "after_pickup": replay[:HANDOVER]}
    summary: dict[str, object] = {"seed": seed, "starts": count, "cases": CASES}
    for mode, commands in modes.items():
        log = run(batch, actor, replay=commands, record=record)
        metrics = outcomes(batch, log)
        counts = {k: v.view(len(CASES), count).sum(1).tolist() for k, v in metrics.items() if v.dtype == torch.bool}
        both = metrics["success"].view(len(CASES), count)[:2].all(0)
        summary[mode] = {**counts, "stop_and_pass": int(both.sum())}
        print(event, mode, json.dumps(summary[mode]), flush=True)
        torch.save({"metrics": metrics, "trace": log if record else None}, output / f"{event}_{mode}.pt")
    (output / f"{event}.json").write_text(json.dumps(summary, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--event", choices=EVENTS)
    parser.add_argument("--seed", type=int, default=41201)
    parser.add_argument("--count", type=int, default=16)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    actor = PayloadActor()
    actor.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=True))
    actor.eval()
    args.output.mkdir(exist_ok=True, parents=True)
    for event in (args.event,) if args.event else EVENTS:
        evaluate(args.output, actor, event, args.seed, args.count, args.record)


if __name__ == "__main__":
    main()
