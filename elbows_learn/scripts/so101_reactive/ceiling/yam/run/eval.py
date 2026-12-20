"""Evaluate a YAM tip policy on fresh tip starts, one episode per world, and record each episode for the failure
breakdown. `EVAL_POLICY=trained` loads train.py's policy from $AR_OUT_DIR/policy.pt; `held` holds the ready pose.

Prints `METRIC` lines (success and fell, overall, by fall direction and by object height) and writes
$AR_OUT_DIR/episodes_<policy>.npz: per episode the start (object position, lean heading, size, mass, shape), the
outcome, and when and where the robot first touched the object.

Fall direction: the angle between the object's lean and straight toward the arm's base, under 45 deg "toward", else
"sideways" (the task never leans objects within 45 deg of straight away).
"""

from __future__ import annotations

import itertools
import math
import os

import env as task_env
import numpy as np
import torch
from elbows_sim.tasks.pose import GRIPPER_FRAME
from elbows_sim.tasks.so101_catch_roll import body_z_axis
from elbows_sim.tasks.so101_reactive import BODIES, TOUCH_FORCE
from yam_tip import READY_POSE

EPISODES = int(os.environ.get("EVAL_EPISODES", "4096"))
SEED = 20261219
HEIGHT_BINS = (0.12, 0.24, 0.36, 0.48, 0.61)  # m, the object's full height


class HeldArm:
    def __init__(self, action: torch.Tensor):
        self.action = action

    def act(self, observation: torch.Tensor) -> torch.Tensor:
        return self.action.expand(len(observation), -1)

    def reset(self, env_ids: torch.Tensor) -> None:
        pass


def axis_distance(point: torch.Tensor, centre: torch.Tensor, axis: torch.Tensor, half_height: torch.Tensor):
    """Distance from points to objects' axis segments."""
    along = ((point - centre) * axis).sum(-1).clamp(-half_height, half_height)
    return (point - centre - along[:, None] * axis).norm(dim=-1)


@torch.no_grad()
def evaluate(policy_name: str, out_dir: str) -> dict[str, float]:
    env = task_env.make_env(EPISODES, SEED)
    task, sim = env.task, env.sim
    observation = env.reset(seed=SEED)
    if policy_name == "held":
        policy = HeldArm(sim.action_of(torch.tensor([READY_POSE], device=env.device)))
    else:
        from train import load_policy

        # "trained": the final policy; "trained_tNNN": the checkpoint after NNN minutes.
        checkpoint = "policy.pt" if policy_name == "trained" else policy_name.replace("trained_", "policy_") + ".pt"
        policy = load_policy(os.path.join(out_dir, checkpoint), env.device)
    policy.reset(torch.arange(EPISODES, device=env.device))

    start = task.object_state(sim).clone()
    half_extents = task.half_extents.clone()
    axis = body_z_axis(start[:, 3:7])
    lean = torch.atan2(axis[:, 1], axis[:, 0])
    toward_base = torch.atan2(-start[:, 1], -start[:, 0])
    off_toward = torch.rad2deg(torch.remainder(lean - toward_base + math.pi, 2 * math.pi) - math.pi).abs()

    n = EPISODES
    done = torch.zeros(n, dtype=torch.bool, device=env.device)
    outcome = {key: torch.zeros(n, device=env.device) for key in ("success", "object_rest", "fell", "touched")}
    length = torch.zeros(n, device=env.device)
    first_touch_step = torch.full((n,), -1.0, device=env.device)
    touch_gripper_gap = torch.full((n,), math.nan, device=env.device)  # gripper frame to the object's axis
    touch_tilt = torch.full((n,), math.nan, device=env.device)  # deg
    min_gripper_gap = torch.full((n,), math.inf, device=env.device)
    step = 0
    while not bool(done.all()):
        result = env.step(policy.act(observation["policy"]).clamp(-1, 1))
        step += 1
        observation = result.obs
        ended = result.terminated | result.truncated
        live = ~done & ~ended  # this step's state is still the first episode's
        state = task.object_state(sim)
        object_axis = body_z_axis(state[:, 3:7])
        gap = axis_distance(sim.frame_pos(GRIPPER_FRAME), state[:, :3], object_axis, half_extents[:, 2])
        touching = (sim.robot_contact_force() - sim.robot_contact_force(allowed_bodies=BODIES)) > TOUCH_FORCE
        first = live & touching & (first_touch_step < 0)
        first_touch_step[first] = step
        touch_gripper_gap[first] = gap[first]
        touch_tilt[first] = torch.rad2deg(torch.acos(object_axis[first, 2].clamp(-1, 1)))
        min_gripper_gap[live] = torch.minimum(min_gripper_gap[live], gap[live])
        ended_ids = ended.nonzero().squeeze(-1)
        if len(ended_ids):
            episode = result.info["episode"]
            new = ~done[ended_ids]
            for key, values in outcome.items():
                values[ended_ids[new]] = episode[key][new].to(env.device)
            length[ended_ids[new]] = step
            done[ended_ids] = True
            policy.reset(ended_ids)
    env.close()

    records = {
        "start_state": start,
        "half_extents": half_extents,
        "shape": task.shape.float(),
        "mass": task.object_shape[:, 2],
        "off_toward_deg": off_toward,
        "length": length,
        "first_touch_step": first_touch_step,
        "touch_gripper_gap": touch_gripper_gap,
        "touch_tilt_deg": touch_tilt,
        "min_gripper_gap": min_gripper_gap,
        **outcome,
    }
    np.savez(os.path.join(out_dir, f"episodes_{policy_name}.npz"), **{k: v.cpu().numpy() for k, v in records.items()})

    # saved: the object up and at rest on the table at the end, whether or not the arm is still (success also needs
    # the arm slower than 0.2 rad/s and touching nothing but the object).
    stats = {
        "success": outcome["success"].mean().item(),
        "saved": outcome["object_rest"].mean().item(),
        "fell": outcome["fell"].mean().item(),
    }
    toward = off_toward < 45
    for name, mask in (("toward", toward), ("sideways", ~toward)):
        stats[f"{name}_share"] = mask.float().mean().item()
        stats[f"{name}_success"] = outcome["success"][mask].mean().item()
        stats[f"{name}_saved"] = outcome["object_rest"][mask].mean().item()
        stats[f"{name}_fell"] = outcome["fell"][mask].mean().item()
    height = 2 * half_extents[:, 2]
    for low, high in itertools.pairwise(HEIGHT_BINS):
        mask = (height >= low) & (height < high)
        stats[f"h{round(100 * low)}_{round(100 * high)}_success"] = outcome["success"][mask].mean().item()
        stats[f"h{round(100 * low)}_{round(100 * high)}_saved"] = outcome["object_rest"][mask].mean().item()
    stats["touched"] = outcome["touched"].mean().item()
    return {f"{policy_name}_{key}": 100 * value for key, value in stats.items()}


def main() -> None:
    out_dir = os.environ.get("AR_OUT_DIR", "artifacts")
    for policy_name in os.environ.get("EVAL_POLICY", "trained").split(","):
        for key, value in evaluate(policy_name, out_dir).items():
            print(f"METRIC {key}={value:.3f}", flush=True)


if __name__ == "__main__":
    main()
