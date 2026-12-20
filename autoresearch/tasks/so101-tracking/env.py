"""Frozen simulator setup. Import before constructing a Warp simulator."""

from __future__ import annotations

import atexit
import os
import shutil
from pathlib import Path

import torch
from elbows_sim.core.sim import Sim
from elbows_sim.tasks.so101_tracking import So101Tracking
from motions import MAX_STEPS, SETTLE, TRAIN_CLIPS, build_clips
from torch import Tensor

from elbows_sim import TaskEnv, make_sim


def prepare_cache() -> None:
    # Compile on local disk and persist kernels between Modal containers.
    if "AR_CACHE_DIR" not in os.environ or "WARP_CACHE_PATH" in os.environ:
        return
    cache = Path(os.environ["AR_CACHE_DIR"]) / "tracking-warp"
    local = Path("/tmp/tracking-warp")
    if cache.is_dir():
        shutil.copytree(cache, local, dirs_exist_ok=True)
    local.mkdir(exist_ok=True)
    os.environ["WARP_CACHE_PATH"] = str(local)
    atexit.register(shutil.copytree, local, cache, dirs_exist_ok=True)


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if DEVICE.type == "cuda":
    prepare_cache()


class Tracking(So101Tracking):
    """Use the standard tracking scene, outcome reward and history with variable-length plans."""

    max_episode_steps = MAX_STEPS

    def __init__(self, family: str, seed: int, bank_size: int, general_share: float):
        super().__init__(family=family, motion_seed=seed, random_start=family == "mixed", outcome_only=True)
        self.bank_size = bank_size
        self.general_share = general_share

    def bind(self, num_envs: int, device: torch.device) -> None:
        super().bind(num_envs, device)
        self.refresh(self.motion_seed, self.bank_size)

    def refresh(self, seed: int, bank_size: int) -> None:
        """Replace the entire bank before a full reset, never during a rollout."""
        self.bank = build_clips(self.scene, self.family, seed, self.device, bank_size)

    def reset(self, sim: Sim, env_ids: Tensor, rng: torch.Generator) -> None:
        sim.reset(env_ids)
        n = len(env_ids)
        size = len(self.bank.length)
        if self.random_start:
            # The last three equal-sized partitions contain the manipulation clips.
            split = size - 3 * (size // 6)
            ids = torch.where(
                torch.rand(n, generator=rng) < self.general_share,
                torch.randint(split, (n,), generator=rng),
                torch.randint(split, size, (n,), generator=rng),
            )
        else:
            ids = torch.randperm(size, generator=rng)[:n]
        clips = ids.to(self.device)
        self.clip[env_ids] = clips
        ticks = torch.zeros(n, device=self.device, dtype=torch.long)
        if self.random_start:
            offset = (torch.rand(n, generator=rng) * 2 - 1).clamp_min(0).to(self.device)
            ticks = (offset * (self.bank.length[clips] - SETTLE - 20)).long()
        self.tick[env_ids] = ticks
        # Sample frequency and damping independently around each joint's measured fit.
        noise = (2 * torch.rand(2, n, 6, generator=rng) - 1).to(self.device)
        scale = torch.where(self.bank.stress[clips, None], noise.sign() * (0.15 + 0.05 * noise.abs()), 0.10 * noise)
        sim.set_servo_response_scale(env_ids, 1 + scale[0], 1 + scale[1])
        q, dq = self.bank.reference[clips, ticks].chunk(2, -1)
        if self.random_start:
            q = q + 0.025 * (2 * torch.rand(n, 6, generator=rng) - 1).to(self.device)
        sim.set_joint_state(env_ids, q, dq)
        self.history[env_ids] = torch.cat([q, dq, sim.action_of(q)], -1)[:, None]
        self.sums[env_ids] = 0
        self.hold[env_ids] = 0
        self.contact[env_ids] = False

    def observe(self, sim: Sim) -> dict[str, Tensor]:
        reveal = self.bank.reveal[self.clip]
        end = torch.where(self.tick < reveal, reveal, self.bank.length[self.clip])
        ticks = torch.minimum(self.tick[:, None] + self.offsets, end[:, None])
        motion = self.bank.reference[self.clip[:, None], ticks]
        return {
            "policy": torch.cat([motion.flatten(1), self.history.flatten(1)], -1),
            "expert": sim.action_of(self.bank.command[self.clip, self.tick]).clamp(-1, 1),
        }

    def terminated(self, sim: Sim) -> Tensor:
        return self.contact | (self.tick >= self.bank.length[self.clip])

    def metrics(self, sim: Sim) -> dict[str, Tensor]:
        stats = super().metrics(sim)
        finished = (self.tick >= self.bank.length[self.clip]) & (self.hold >= 15) & ~self.contact
        stats["finished"] = finished.float()
        stats["success"] = (
            finished
            & (stats["joint_rmse"] < 0.08)
            & (stats["hand_mm"] < 25)
            & (torch.deg2rad(stats["rotation_deg"]) < 0.15)
        ).float()
        return stats


def make_env(
    num_envs: int, seed: int, family: str = "mixed", *, bank_size: int = TRAIN_CLIPS, general_share: float = 0.5
) -> TaskEnv:
    training = family == "mixed"
    task = Tracking(family, seed, bank_size if training else num_envs, general_share)
    backend = "mjwarp" if DEVICE.type == "cuda" else "mujoco"
    return TaskEnv(task, make_sim(backend, task.scene, num_envs, DEVICE), seed=seed)
