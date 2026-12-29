"""Evaluate a frozen free-space motion tracker on physical pulls with no second-object disturbance."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from carry import HZ, PARAMETERS, CarryPolicy, world
from composition import DOOR_OPEN_DEG, DRAWER_OPEN_M, FIXTURES, Pair, door_angle_deg, nominal_plan, scene
from elbows_learn.rl import MLPPolicy
from elbows_sim.tasks.so101_tracking import HISTORY, PREVIEW
from torch import Tensor


def motion_previews(plan: Tensor) -> Tensor:
    """Match So101Tracking's position and velocity preview, with a stationary endpoint."""
    padded = torch.cat([plan[:1], plan, plan[-1:]])
    velocity = 0.5 * HZ * (padded[2:] - padded[:-2])
    motion = torch.cat([plan, velocity], -1)
    ticks = torch.arange(len(plan))[:, None] + torch.tensor(PREVIEW)
    return motion[ticks.clamp_max(len(plan) - 1)].flatten(1)


def friction_sample(data, dof: int) -> float:
    """Dry friction alone on a passive joint. Contact forces and damping are separate."""
    # The CPU backend stores friction rows after equality constraints. An unloaded
    # joint with frictionloss=0 has no row. The row index can change with contacts.
    for row in range(data.ne, data.ne + data.nf):
        if data.efc_id[row] == dof:
            return abs(float(data.efc_force[row]))
    return 0.0


@torch.no_grad()
def evaluate(task: str, multiplier: float, offsets: Tensor, policy: MLPPolicy | None) -> dict:
    """Use the same initial joint offsets for every friction value and controller."""
    if task not in FIXTURES or multiplier < 0:
        raise ValueError("Expected a door or drawer and nonnegative resistance")
    tree = scene(Pair(task, "tip", None), None)
    joint = tree.find(f"worldbody/body[@name='{task}']/joint")
    resistance = float(joint.get("frictionloss")) * multiplier
    joint.set("frictionloss", str(resistance))
    plan = nominal_plan(task, 1, 0)[:, 0]
    n = len(offsets)
    initial = plan[0] + offsets
    tokens = policy.encode_plan(motion_previews(plan)) if policy is not None else None
    tracker = CarryPolicy(torch.zeros(n, PARAMETERS), initial, torch.zeros(n))
    with TemporaryDirectory() as folder:
        path = Path(folder) / "pull.xml"
        tree.write(path)
        sim = world(n, mjcf=path, frames=("handle",))
        try:
            ids = torch.arange(n)
            sim.reset(ids)
            sim.set_joint_state(ids, initial, torch.zeros_like(initial))
            start = sim.frame_pos("handle")[:, 0].clone()
            dof = int(sim.model.body(task).dofadr[0])
            peak_friction = 0.0
            action = sim.action_of(initial)
            history = None
            handles, tips, joints = [], [], []
            angles, contacts = [], []
            for tick, target in enumerate(plan):
                q = sim.joint_pos()
                if policy is None:
                    command, _ = tracker(target.expand(n, -1), q, sim.body_state("post"), sim.body_state("block")[:, 2])
                    action = sim.action_of(command)
                else:
                    state = torch.cat([q, sim.joint_vel(), action], -1)[:, None]
                    history = (
                        state.expand(-1, HISTORY, -1) if history is None else torch.cat([state, history[:, :-1]], 1)
                    )
                    action = policy.act_from_token(tokens[tick].expand(n, -1), history.flatten(1))
                sim.set_action(action)
                sim.step()
                # Sample the exact start at the end of each 50 Hz control interval.
                peak_friction = max(peak_friction, friction_sample(sim.datas[0], dof))
                if tick >= len(plan) - HZ // 2:
                    handles.append(sim.frame_pos("handle").clone())
                    tips.append(sim.frame_pos("gripper_frame_link").clone())
                    joints.append(sim.joint_pos().clone())
                    if task == "door":
                        angles.append(door_angle_deg(sim.frame_rot("handle")))
                        contacts.append(sim.robot_contacts()[:, 1] > 0)
        finally:
            sim.close()

    handle = torch.stack(handles)
    travel = start - handle[:, :, 0].amax(0)
    withdrawn = ((torch.stack(tips) - handle).norm(dim=-1) > 0.05).all(0)
    if task == "door":
        angle = torch.stack(angles).amin(0)
        opened = angle >= DOOR_OPEN_DEG
        withdrawn &= ~torch.stack(contacts).any(0)
    else:
        opened = travel >= DRAWER_OPEN_M
    settled = ((torch.stack(joints) - plan[-1]).abs() < 0.12).all((0, 2))
    return {
        "task": task,
        "controller": "script" if policy is None else "policy",
        "frictionloss": resistance,
        "sampled_peak_friction_exact_start": peak_friction,
        "unit": "N" if task == "drawer" else "N m",
        "travel_mm": (1000 * travel).tolist(),
        "angle_deg": angle.tolist() if task == "door" else None,
        "withdrawn": withdrawn.tolist(),
        "opened": opened.tolist(),
        "success": (opened & withdrawn & settled).tolist(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--seed", type=int, default=31)
    parser.add_argument("--starts", type=int, default=16, help="Perturbed starts in addition to the exact start")
    parser.add_argument("--multipliers", nargs="+", type=float, default=[0, 1, 4, 16, 64])
    args = parser.parse_args()
    torch.set_num_threads(1)
    policy = MLPPolicy.load(args.checkpoint)[0]
    # SuperSONIC Table 32 uses ±0.02 rad on these tasks. Index 0 is the unperturbed control.
    offsets = 0.04 * torch.rand(args.starts + 1, 6, generator=torch.Generator().manual_seed(args.seed)) - 0.02
    offsets[0] = 0
    for task in FIXTURES:
        for multiplier in args.multipliers:
            for controller in (None, policy):
                result = evaluate(task, multiplier, offsets, controller)
                print(json.dumps({"seed": args.seed, "multiplier": multiplier, **result}), flush=True)
