"""Nominal SO-101 motion following with a 50 Hz state history and a 10 Hz reference preview."""

import torch
from torch import Tensor

from ..core.sim import Sim
from ..core.spec import SceneSpec, TensorSpec
from ..core.task import Task
from ..formats.urdf import urdf_joints
from ..robots.so101 import so101_robot
from ..scenes import ARM_TABLETOP
from .pose import GRIPPER_FRAME
from .so101_motions import FAMILIES, MOVING_STEPS, SEGMENT, STEPS, MotionBank

PREVIEW = tuple(range(0, 50, 5))
MOTION_DIM = len(PREVIEW) * 12
HISTORY = 10


class So101Tracking(Task):
    instruction = "track the requested motion with the arm and gripper"
    max_episode_steps = STEPS

    def __init__(
        self, *, family: str = "mixed", motion_seed: int = 0, random_start: bool = True, outcome_only: bool = False
    ):
        if family != "mixed" and family not in FAMILIES:
            raise ValueError(f"Expected mixed or one of {FAMILIES}, got {family!r}")
        self.family, self.motion_seed, self.random_start = family, motion_seed, random_start
        self.outcome_only = outcome_only
        robot = so101_robot(None, "actuators_robotd.toml", self_collision=True)
        self.scene = SceneSpec(
            name="so101_tracking",
            assets={"mjcf": ARM_TABLETOP},
            actuated_joints=tuple(j.name for j in urdf_joints(robot.urdf)),
            frames=(GRIPPER_FRAME,),
            cameras=("front", "top"),
            robot=robot,
        )

    def observation_spec(self) -> dict[str, TensorSpec]:
        # The expert is a training label only. No command shortcut in the actor.
        return {"policy": TensorSpec((MOTION_DIM + HISTORY * 18,)), "expert": TensorSpec((6,))}

    def bind(self, num_envs: int, device: torch.device) -> None:
        super().bind(num_envs, device)
        self.bank = MotionBank.build(self.scene, self.family, self.motion_seed, device)
        self.offsets = torch.tensor(PREVIEW, device=device)
        self.clip = torch.zeros(num_envs, device=device, dtype=torch.long)
        self.tick = torch.zeros_like(self.clip)
        self.history = torch.zeros(num_envs, HISTORY, 18, device=device)
        self.sums = torch.zeros(num_envs, 4, device=device)
        self.hold = torch.zeros_like(self.clip)
        self.contact = torch.zeros(num_envs, device=device, dtype=torch.bool)

    def reset(self, sim: Sim, env_ids: Tensor, rng: torch.Generator) -> None:
        sim.reset(env_ids)
        n = len(env_ids)
        count = len(self.bank.reference)
        if not self.random_start and n <= count:
            # Test on distinct full motions within each evaluation batch.
            clips = torch.randperm(count, generator=rng)[:n]
        else:
            clips = torch.randint(count, (n,), generator=rng)
        clips = clips.to(self.device)
        ticks = torch.zeros(n, dtype=torch.long)
        if self.random_start:
            # Half of starts rehearse a full episode. Others have at least one segment left.
            ticks = torch.randint(MOVING_STEPS - SEGMENT, (n,), generator=rng)
            ticks[torch.rand(n, generator=rng) < 0.5] = 0
        ticks = ticks.to(self.device)
        self.clip[env_ids], self.tick[env_ids] = clips, ticks
        q, dq = self.bank.reference[clips, ticks].chunk(2, dim=-1)
        if self.random_start:
            q = q + 0.025 * (2 * torch.rand(n, 6, generator=rng) - 1).to(self.device)
        sim.set_joint_state(env_ids, q, dq)
        self.history[env_ids] = torch.cat([q, dq, sim.action_of(q)], -1)[:, None]
        self.sums[env_ids] = 0
        self.hold[env_ids] = 0
        self.contact[env_ids] = False

    def observe(self, sim: Sim) -> dict[str, Tensor]:
        ticks = (self.tick[:, None] + self.offsets).clamp_max(STEPS)
        motion = self.bank.reference[self.clip[:, None], ticks]
        return {
            "policy": torch.cat([motion.flatten(1), self.history.flatten(1)], -1),
            "expert": sim.action_of(self.bank.command[self.clip, self.tick]).clamp(-1, 1),
        }

    def advance(self, sim: Sim) -> None:
        self.tick += 1
        self.contact |= sim.robot_contacts().sum(-1) > 0

    def reward(self, sim: Sim, action: Tensor) -> Tensor:
        q, dq = sim.joint_pos(), sim.joint_vel()
        ref, velocity = self.bank.reference[self.clip, self.tick].chunk(2, -1)
        err = q - ref
        pose = self.bank.pose[self.clip, self.tick]
        distance_sq = (sim.frame_pos(GRIPPER_FRAME) - pose[:, :3, 3]).square().sum(-1)
        # trace(R_ref^T R) gives the geodesic orientation error, including roll.
        trace = (pose[:, :3, :3] * sim.frame_rot(GRIPPER_FRAME)).sum((1, 2))
        angle = ((trace - 1) / 2).clamp(-1, 1).acos()
        speed = self.bank.speed[self.clip, self.tick]
        sigma = 0.01 + 0.09 * ((speed - 0.05) / 0.05).clamp(0, 1)
        previous = self.history[:, 0, 12:]
        self.history = self.history.roll(1, dims=1)
        self.history[:, 0] = torch.cat([q, dq, action], -1)
        self.sums += torch.stack([err.square().mean(-1), distance_sq, angle.square(), torch.ones_like(angle)], -1)
        settled = (err.abs().amax(-1) < 0.12) & (dq.norm(dim=-1) < 0.3)
        self.hold = (self.hold + 1) * settled
        opening = torch.exp(-(err[:, 5] / 0.10).square())
        position = torch.exp(-distance_sq / sigma.square())
        orientation = torch.exp(-(angle / 0.22).square())
        if self.outcome_only:
            # Score the realised tool pose and jaw opening. Joint posture, speed and the
            # command itself are not targets here. Keep the original metrics for comparison.
            return 0.4 * position + 0.3 * orientation + 0.3 * opening - 5.0 * self.contact
        smooth = (action - previous).square().sum(-1)
        return (
            0.35 * torch.exp(-(err[:, :5] / 0.16).square()).mean(-1)
            + 0.15 * opening
            + 0.15 * torch.exp(-((dq - velocity) / 0.8).square()).mean(-1)
            + 0.20 * position
            + 0.15 * orientation
            - 0.10 * smooth
            - 5.0 * self.contact
        )

    def terminated(self, sim: Sim) -> Tensor:
        return self.contact | (self.tick >= STEPS)

    def metrics(self, sim: Sim) -> dict[str, Tensor]:
        joint, hand, rotation = (self.sums[:, :3] / self.sums[:, 3:].clamp_min(1)).sqrt().unbind(-1)
        finished = (self.tick >= STEPS) & (self.hold >= 15) & ~self.contact
        return {
            "joint_rmse": joint,
            "hand_mm": 1000 * hand,
            "rotation_deg": torch.rad2deg(rotation),
            "contact": self.contact.float(),
            "finished": finished.float(),
            "success": (finished & (joint < 0.08) & (hand < 0.025) & (rotation < 0.15)).float(),
        }
