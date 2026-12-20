"""PPO with a fixed offset per sampled action, or an expert prefix excluded from PPO."""

from __future__ import annotations

import hashlib
import math
import os
from dataclasses import dataclass
from pathlib import Path

import torch
from elbows_learn.rl import MLPPolicy, PPOConfig
from elbows_learn.rl.ppo import mlp
from elbows_learn.rl.ppo_training import Rollout, advantages_and_returns, update
from elbows_sim.core.kinematics import UrdfKinematics
from elbows_sim.tasks.pose import GRIPPER_FRAME
from elbows_sim.tasks.so101_reactive_execution import SAVE
from intervention import CACHE, DEVICE, OBS_DIM, TRACK_DIM, Actor, Inputs
from torch import Tensor, nn

from elbows_sim import TaskEnv

# Training-only inputs following actor observations: offset, strength, remaining help time, episode phase.
CONTEXT = 9
SOURCES = {
    "tracker": (
        "runs/tracking/tracking-b394e7b-4k-s0-token-slow/policy_latest.pt",
        "5cb627867f58df2f864f6d65d2b7fbbcfe2d29d57ddabc0566216855638a3744",
    ),
    "catcher": (
        "runs/catch_roll/warp_v9/v9-16k-s0/policy.pt",
        "c45d7445c5b0581b988f279ce9868c0dca3b74a3fc7c8af7a6efc89ff512aa86",
    ),
}


def expert(name: str) -> MLPPolicy:
    local, expected = SOURCES[name]
    path = CACHE / f"{name}.pt" if "AR_CACHE_DIR" in os.environ else Path(__file__).resolve().parents[3] / local
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Unexpected {name} checkpoint")
    policy, _ = MLPPolicy.load(path, DEVICE)
    policy.model.requires_grad_(False)
    return policy


class Learner(nn.Module):
    def __init__(self, tracker: MLPPolicy, std: float):
        super().__init__()
        self.actor = Actor()
        self.actor.track.load_state_dict(tracker.model.actor.state_dict())
        self.actor.norm.load_state_dict(tracker.model.norm.state_dict())
        self.log_std = nn.Parameter(torch.full((6,), math.log(std)))
        self.critic = mlp(OBS_DIM + CONTEXT, (256, 256), 1, 1.0)
        self.norm = nn.Identity()

    def dist(self, x: Tensor) -> torch.distributions.Normal:
        # Use the exact same detached shift for sampling and every PPO minibatch.
        bias = x[:, OBS_DIM : OBS_DIM + 6]
        return torch.distributions.Normal(self.actor(x[:, :OBS_DIM]) + bias, self.log_std.exp())

    def value(self, x: Tensor) -> Tensor:
        return self.critic(x).squeeze(-1)


@dataclass(frozen=True)
class Schedule:
    method: str
    strength: float
    prefix: Tensor

    @classmethod
    def make(cls, method: str, strength: float, launch: Tensor, selected: Tensor) -> Schedule:
        if method not in {"plain", "reverse", "residual"} or not 0 <= strength <= 1:
            raise ValueError("Invalid training schedule")
        prefix = torch.zeros_like(launch)
        if method == "reverse" and strength > 0:
            # From 2 s of interception, back through contact to launch, then back to the reset.
            cut = (launch * min(1.0, 4 * strength) + 100 * max(0.0, (4 * strength - 1) / 3)).round().long()
            prefix = torch.where(selected, cut, 0)
        return cls(method, strength if method == "residual" else 0.0, prefix)


def optimizer_for(model: Learner, cfg: PPOConfig, tracker_lr: float) -> torch.optim.Optimizer:
    return torch.optim.Adam(
        [
            {"params": model.actor.track.parameters(), "lr": tracker_lr},
            {"params": [*model.actor.scene.parameters(), model.log_std], "lr": cfg.lr},
            {"params": model.critic.parameters(), "lr": cfg.critic_lr},
        ]
    )


def reference_poses(env: TaskEnv, inputs: Inputs) -> Tensor:
    scene = env.task.scene
    fk = UrdfKinematics(scene.robot.urdf, scene.actuated_joints)
    q = inputs.motion[:, :, :6]
    poses = [fk.transforms(x)[GRIPPER_FRAME] for x in q.flatten(0, 1).split(32768)]
    return torch.cat(poses).view(*q.shape[:2], 4, 4)


def reach_reward(env: TaskEnv, inputs: Inputs, poses: Tensor, tick: int) -> Tensor:
    # Reward actual hand pose and opening. During saves there is no path cost and
    # credit for endpoint recovery starts only when the cylinder is released at rest.
    task, sim = env.task, env.sim
    divert = (task.case == SAVE) & (task.tick >= task.launch)
    ref = torch.where(divert[:, None, None], poses[-1], poses[tick])
    jaw = torch.where(divert, task.end[:, 5], inputs.motion[tick, :, 5])
    d2 = (sim.frame_pos(GRIPPER_FRAME) - ref[:, :3, 3]).square().sum(-1)
    trace = (sim.frame_rot(GRIPPER_FRAME) * ref[:, :3, :3]).sum((1, 2))
    angle = ((trace - 1) / 2).clamp(-1, 1).acos()
    opening = (sim.joint_pos()[:, 5] - jaw).square()
    score = (
        0.4 * torch.exp(-d2 / 0.04**2) + 0.3 * torch.exp(-((angle / 0.22) ** 2)) + 0.3 * torch.exp(-opening / 0.10**2)
    )
    return 0.5 * score * (~divert | task.at_goal)


@torch.no_grad()
def collect_episode(
    env: TaskEnv, model: Learner, tracker: MLPPolicy, catcher: MLPPolicy, method: str, strength: float, seed: int
) -> tuple[Rollout, Tensor, dict]:
    task = env.task
    raw = env.reset(seed=seed)["policy"]
    plan = Inputs(env)
    poses = reference_poses(env, plan)
    horizon = task.max_episode_steps
    n = env.num_envs
    launch = task.launch.clone()
    # Keep a fraction of full, unassisted saves throughout both curricula.
    selected = (task.case == SAVE) & (
        torch.rand(n, generator=torch.Generator().manual_seed(seed + 9000)).to(env.device) < 0.8
    )
    schedule = Schedule.make(method, strength, launch, selected)
    assist = schedule.strength * selected.float()
    data = Rollout.allocate(horizon, n, OBS_DIM + CONTEXT, 6, env.device)
    need_experts = method != "plain" and strength > 0
    cases = task.case.clone()
    valid = torch.arange(horizon, device=env.device)[:, None] >= schedule.prefix
    for tick in range(horizon):
        obs = plan.observe(tick, raw)
        shift = obs.new_zeros((n, 6))
        left = (launch + 100 - tick).clamp(0, 100) / 100
        if need_experts:
            base = tracker.act({"policy": obs[:, :TRACK_DIM]})
            catch = catcher.act({"policy": raw[:, : task.catch_roll_dim]})
            active = selected & (tick >= launch) & (tick < launch + 100)
            demonstration = torch.where(active[:, None], catch, base)
            shift = (demonstration - base) * schedule.strength
        # Assistance, clock and countdown are private to the rollout and critic.
        context = torch.stack([assist, assist * left, torch.full_like(left, tick / horizon)], -1)
        x = torch.cat([obs, shift, context], -1)
        dist = model.dist(x)
        sampled = dist.sample()
        action = sampled
        if method == "reverse" and need_experts:
            action = torch.where(valid[tick, :, None], sampled, demonstration)
        data.observations[tick] = x
        data.actions[tick] = sampled
        data.log_probs[tick] = dist.log_prob(sampled).sum(-1)
        data.values[tick] = model.value(x)
        result = env.step(action)
        if result.truncated.any():
            raise RuntimeError("Simulation failure during synchronous rollout")
        raw = result.obs["policy"]
        data.dones[tick] = result.terminated.float()
        # TaskEnv resets every world after the final reward. Its terminal reward already scores the hold.
        data.rewards[tick] = result.reward
        if tick < horizon - 1:
            data.rewards[tick] += reach_reward(env, plan, poses, tick + 1)
    ep = result.info["episode"]
    stats = {
        name: round(ep[name][cases == SAVE].mean().item(), 4) for name in ("success", "object_goal", "touched", "reach")
    }
    stats["learner_steps"] = int(valid.sum())
    return data, valid, stats


def learn(model: Learner, optimizer: torch.optim.Optimizer, data: Rollout, valid: Tensor, cfg: PPOConfig):
    # Terminal bootstrap is masked. GAE is backward-only and every retained suffix is uninterrupted.
    if not data.dones[-1].all() or data.dones[:-1].any():
        raise RuntimeError("Expected complete synchronous episodes")
    advantages, returns = advantages_and_returns(model, data, data.observations[-1], cfg)
    batch = Rollout(
        *(
            getattr(data, k)[valid].unsqueeze(0)
            for k in ("observations", "actions", "log_probs", "rewards", "dones", "values")
        )
    )
    stats = update(model, optimizer, batch, advantages[valid], returns[valid], cfg, 0.0)
    if stats is None:
        raise RuntimeError("Non-finite PPO loss")
    return stats
