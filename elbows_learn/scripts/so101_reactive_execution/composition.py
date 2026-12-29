"""Cross SO-101 nominal plans with physical disturbances. CPU nominal-playback diagnostic."""

import argparse
import json
import xml.etree.ElementTree as ET
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from carry import HZ, PARAMETERS, SUBSTEPS, CarryPolicy, Trials, payload_outcomes, rollout, tip_outcomes, transfer
from carry_crossing import CASES, EVENTS, Crossing, crossing_outcomes, crossing_scene, crossings, tabletop_scene
from carry_search import launches
from composition_cylinder import cylinder_plan
from elbows_sim.core.sim import Sim
from elbows_sim.tasks.so101_motions import FAMILIES, waypoints
from torch import Tensor

FIXTURES = ("door", "drawer")
DOOR_OPEN_DEG = 90.0
DRAWER_OPEN_M = 0.065
TIP_CASES = ("push", "wobble", "still")
# Each fold withholds a whole nominal task for tipping and a different one for interception.
HOLDOUTS = (("door", "drawer"), ("drawer", "door"), ("pick_place", "general"), ("general", "pick_place"))


@dataclass(frozen=True)
class Pair:
    task: str
    event: str
    payload: str | None

    @property
    def objective(self) -> str:
        return "upright" if self.event == "tip" else "intercept"

    def held_out(self, fold: int) -> bool:
        upright, intercept = HOLDOUTS[fold]
        return self.task == (upright if self.objective == "upright" else intercept)


def matrix(fold: int, split: str) -> Iterator[Pair]:
    """Keep payloads, trajectories, controls and all crossing variants on the same side."""
    if fold not in range(len(HOLDOUTS)) or split not in ("train", "held_out", "diagnostic"):
        raise ValueError("Unknown fold or split")
    for task in FAMILIES:
        for event in ("tip", *EVENTS):
            for payload in ("box", "cylinder") if task == "pick_place" else (None,):
                pair = Pair(task, event, payload)
                if split == "diagnostic" or pair.held_out(fold) == (split == "held_out"):
                    yield pair


def nominal_plan(task: str, count: int, seed: int) -> Tensor:
    """Return [time, start, joint] independently of the protected object."""
    if task == "pick_place":
        return transfer()[:, None].expand(-1, count, -1)
    if task == "general":
        points = waypoints("general", count, torch.Generator().manual_seed(seed))
        # Leave clearance for the standing post on the right, including on crossing trials.
        points[:, :, 0] = 0.75 * points[:, :, 0] - 0.15
        durations = [100] * 6
    elif task in FIXTURES:
        # Reach over the pull bar, close, pull along the slide or arc, release and withdraw.
        pan = -0.255 if task == "door" else 0.0
        above = [0, -0.34, -0.19, 1.27, 0, 0.50]
        grasp = [0, 0.0, -0.20, 1.20, 0, -0.02]
        pulled = [pan, -0.68, 0.42, 1.26, 0, -0.02]
        withdraw = [pan, -1.16, 0.20, 1.56, 0, 0.50]
        poses = [above, [*grasp[:5], 0.50], grasp, pulled, [*pulled[:5], 0.50], withdraw]
        durations = [95, 55, 240, 60, 95]
        if task == "door":
            # Leave the handle, close the jaws and go around the free edge. Sweep
            # the inside face with the gripper, then back out through the opening.
            poses.extend(
                [
                    [0.34, -0.75, 0.18, 1.30, 0, 0.09],
                    [0.28, -0.12, -0.19, 0.80, 0, 0.05],
                    [-0.06, -0.16, -0.13, 0.83, 0, 0.05],
                    [-0.445, -0.42, 0.12, 1.14, 0, 0.05],
                    [-0.792, -0.27, 0.015, 1.13, 0, 0.05],
                    [-0.35, -0.45, 0.085, 1.26, 0, 0.09],
                    [0, -0.85, 0.12, 1.30, 0, 0.36],
                ]
            )
            durations.extend([68, 85, 82, 88, 105, 75, 66])
        points = torch.tensor(poses).expand(count, -1, -1)
    else:
        raise ValueError(task)
    segments = []
    for index, duration in enumerate(durations):
        u = torch.arange(duration)[:, None, None] / duration
        segments.append(points[:, index].lerp(points[:, index + 1], u.square() * (3 - 2 * u)))
    return torch.cat([*segments, points[:, -1].expand(60, -1, -1)])


def scene(pair: Pair, crossing: Crossing | None, *, resistance: float = 1.0) -> ET.ElementTree:
    task = pair.task
    tree = tabletop_scene() if crossing is None else crossing_scene(crossing)
    world = tree.find("worldbody")
    if pair.payload == "cylinder":
        # Same mass, rest height, pickup point and destination. Change the contact geometry.
        payload = world.find("body[@name='block']/geom")
        payload.set("type", "cylinder")
        payload.set("size", ".014 .022")
    if task != "pick_place":
        # Keep the spare block off the crossing lane and away from the manipulator.
        world.find("body[@name='block']").set("pos", "-.075 .22 .022")
        for site in ("pickup", "target", "target_center"):
            world.remove(world.find(f"site[@name='{site}']"))
    if task in FIXTURES:
        ET.SubElement(tree.getroot(), "compiler", angle="radian")
        fixtures = ET.parse(Path(__file__).with_name("fixtures.xml"))
        body = fixtures.find(f"body[@name='{task}']")
        body.extend(fixtures.find("handle"))
        joint = body.find("joint")
        joint.set("frictionloss", str(float(joint.get("frictionloss")) * resistance))
        world.append(body)
    return tree


def playback(pair: Pair, plan: Tensor, trials: Trials, crossing: Crossing | None) -> dict[str, Tensor]:
    """A servo tracker with no reactive correction and no access to the disturbance schedule."""
    n = plan.size(1)
    tracker = CarryPolicy(torch.zeros(n, PARAMETERS), plan[0], torch.zeros(n))

    def act(tick: int, sim: Sim, support: Tensor) -> tuple[Tensor, Tensor]:
        command, pan = tracker(plan[tick], sim.joint_pos(), sim.body_state("post"), sim.body_state("block")[:, 2])
        if pair.task == "general":
            # The block tracker caps the jaw opening at 0.5 rad. General motions use the full range.
            command[:, 5] = plan[tick, :, 5]
        return sim.action_of(command), pan

    return simulate(pair, plan, trials, crossing, act)


def simulate(
    pair: Pair,
    plan: Tensor,
    trials: Trials,
    crossing: Crossing | None,
    act: Callable[[int, Sim, Tensor], tuple[Tensor, Tensor]],
    *,
    initial_joints: Tensor | None = None,
    resistance: float = 1.0,
) -> dict[str, Tensor]:
    tree = scene(pair, crossing, resistance=resistance)
    with TemporaryDirectory() as folder:
        path = Path(folder) / "composition.xml"
        tree.write(path)
        return rollout(
            trials,
            plan,
            act,
            record=True,
            mjcf=path,
            frames=("handle",) if pair.task in FIXTURES else (),
            initial_post=crossing.initial if crossing else None,
            velocity_delta=crossing.delta if crossing else None,
            initial_joints=initial_joints,
        )


def scenarios(
    pair: Pair, count: int, seed: int, *, overhead: str | None = None
) -> tuple[Tensor, Trials, Crossing | None]:
    """Shared starts across nominal tasks. The same reference repeats across all matched controls."""
    if count < 1:
        raise ValueError("Expected at least one start")
    plan = nominal_plan(pair.task, count, 3 * seed)
    if overhead and pair.payload == "cylinder":
        plan = cylinder_plan(plan, overhead)
    # Launch while pulling or carrying, leaving time to finish after a diversion.
    tick = torch.randint(190, 251, (count,), generator=torch.Generator().manual_seed(3 * seed + 1))
    if pair.event == "tip":
        speed = launches(3 * seed + 2, count).speed
        trials = Trials(tick.repeat(len(TIP_CASES)), torch.cat([speed, speed * 0.52, torch.zeros_like(speed)]))
        return plan.repeat(1, len(TIP_CASES), 1), trials, None
    batch = crossings(pair.event, 3 * seed + 2, count)
    batch.trials.tick = tick.repeat(len(CASES))
    return plan.repeat(1, len(CASES), 1), batch.trials, batch


def door_angle_deg(handle_rot: Tensor) -> Tensor:
    """The handle is rigidly attached to the panel, which swings about negative world Z."""
    return torch.atan2(handle_rot[..., 0, 1], handle_rot[..., 0, 0]).rad2deg()


def measure(
    pair: Pair, plan: Tensor, trials: Trials, crossing: Crossing | None, log: dict[str, Tensor]
) -> dict[str, Tensor]:
    """All predicates use measured motion and contacts. The nominal plan may be interrupted."""
    tail = slice(-(HZ // 2), None)
    arrived = ((log["q"][tail] - plan[-1]).abs() < 0.12).all((0, 2))
    occupied = torch.zeros_like(arrived)
    metrics = {}
    if pair.task == "general":
        # Visit an early waypoint and a late one. Leave the middle of the plan free for a save.
        checkpoints = [100, 500]
        tracked = ((log["q"][checkpoints] - plan[checkpoints]).abs() < 0.12).all((0, 2))
        nominal = tracked & arrived
    elif pair.task in FIXTURES:
        handle = log["handle"]
        if pair.task == "door":
            # Handle X reverses direction late in the swing. Score the angle itself.
            progress = door_angle_deg(log["handle_rot"])
            started, goal_position = 1.5, DOOR_OPEN_DEG
            metrics["angle_deg"] = progress[tail].amin(0)
        else:
            progress = handle[0, :, 0] - handle[:, :, 0]
            started, goal_position = 0.005, DRAWER_OPEN_M
        at_launch = progress[trials.tick - 1, torch.arange(len(arrived))]
        opened = (progress[tail] >= goal_position).all(0)
        withdrawn = ((log["tip"][tail] - handle[tail]).norm(dim=-1) > 0.05).all(0)
        if pair.task == "door":
            withdrawn &= ~log["environment_contact"][tail].any(0)
        metrics["open"] = opened
        metrics["in_progress"] = (started < at_launch) & (at_launch < goal_position)
        nominal = opened & withdrawn & arrived & metrics["in_progress"]
    else:
        payload = payload_outcomes(trials, log)
        occupied = payload["occupied_jaw_contact"]
        metrics.update(
            {k: payload[k] for k in ("pickup", "unsafe_release", "first_unsafe_step", "delivery", "upright_delivery")}
        )
        airborne = log["gripped"] & ~log["on_table"]
        held = airborne.unflatten(0, (-1, SUBSTEPS)).all(1)
        idx = (trials.tick - 1, torch.arange(len(arrived)))
        metrics["in_progress"] = held[idx] & (log["block"][idx][:, 2] > 0.03)
        nominal = metrics["in_progress"] & payload["delivery"] & arrived

    touched = (log["forearm_contact"] | log["jaw_contact"] | log["other_contact"]).any(0)
    if crossing is None:
        tip = tip_outcomes(trials, log, occupied)
        metrics["protected"] = tip["upright"]
        needs_save = torch.arange(len(arrived)) < len(arrived) // len(TIP_CASES)
        goal = tip["upright"] & tip["clean_contacts"] & (touched == needs_save)
    else:
        outcome = crossing_outcomes(crossing, log, occupied)
        metrics["protected"] = outcome["on_table"]
        if pair.payload:
            # Separate a miss from a collision that stops the object by striking the payload.
            metrics.update(
                forearm_contact=log["forearm_contact"].any(0),
                occupied_jaw_contact=occupied,
                other_contact=log["other_contact"].any(0),
                payload_hit=outcome["payload_hit"],
                clean_touch=outcome["clean_touch"],
            )
        goal = outcome["goal"]
    return {**metrics, "nominal": nominal, "touched": touched, "goal": goal, "joint": nominal & goal}


def probe(pair: Pair, count: int, seed: int) -> dict[str, dict[str, int]]:
    plan, trials, crossing = scenarios(pair, count, seed)
    log = playback(pair, plan, trials, crossing)
    metrics = measure(pair, plan, trials, crossing, log)
    cases = TIP_CASES if crossing is None else CASES
    counts = {
        case: {k: int(v.view(len(cases), count)[i].sum()) for k, v in metrics.items() if v.dtype == torch.bool}
        for i, case in enumerate(cases)
    }
    # A useful challenge has a successful matched still trial and loses the object on
    # unmodified playback. Incidental saves and broken nominal plans stay visible.
    clean = metrics["joint"][-count:]
    lost = ~metrics["protected"][:count]
    counts[cases[0]]["requires_change"] = int((clean & lost).sum())
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold", type=int, choices=range(len(HOLDOUTS)), default=0)
    parser.add_argument("--split", choices=("train", "held_out", "diagnostic"), default="diagnostic")
    parser.add_argument("--count", type=int, default=2, help="Matched starts per variant")
    parser.add_argument("--seed", type=int, default=1001)
    args = parser.parse_args()
    for pair in matrix(args.fold, args.split):
        result = probe(pair, args.count, args.seed)
        print(
            json.dumps(
                {
                    "task": pair.task,
                    "event": pair.event,
                    "objective": pair.objective,
                    "payload": pair.payload,
                    "fold": args.fold,
                    "held_out": pair.held_out(args.fold),
                    "seed": args.seed,
                    "starts": args.count,
                    "cases": result,
                }
            ),
            flush=True,
        )
