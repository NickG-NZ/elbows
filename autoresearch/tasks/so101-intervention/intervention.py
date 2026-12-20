"""One plan-conditioned policy for SO-101. The actor never sees the scenario or expert."""

from __future__ import annotations

import atexit
import os
import shutil
from pathlib import Path

import torch
from elbows_learn.rl.ppo import MotionActor, RunningNorm, mlp
from elbows_sim.tasks.so101_catch_roll import RandomisationConfig
from elbows_sim.tasks.so101_reactive_execution import So101ReactiveExecution
from elbows_sim.tasks.so101_tracking import HISTORY, MOTION_DIM, PREVIEW
from torch import Tensor, nn

from elbows_sim import TaskEnv, make_sim

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
JOINTS = 6
HISTORY_DIM = HISTORY * 3 * JOINTS
TRACK_DIM = MOTION_DIM + HISTORY_DIM
# Hand centre, object position, linear and angular velocity, axis, shape, relative position, goal.
SCENE_DIM = 7 * 3 + 1
OBS_DIM = TRACK_DIM + SCENE_DIM
CACHE = Path(os.environ.get("AR_CACHE_DIR", "/tmp")) / "so101-intervention-v1"


def prepare_cache() -> None:
    if DEVICE.type != "cuda" or "WARP_CACHE_PATH" in os.environ:
        return
    local = Path("/tmp/intervention-warp")
    cached = CACHE / "warp"
    # Bootstrap from the tracking kernels. Only this task's cache is written.
    source = cached if cached.exists() else CACHE.parent / "tracking-warp"
    if source.exists():
        shutil.copytree(source, local, dirs_exist_ok=True)
    local.mkdir(exist_ok=True)
    os.environ["WARP_CACHE_PATH"] = str(local)
    atexit.register(shutil.copytree, local, cached, dirs_exist_ok=True)


def make_worlds(n: int) -> TaskEnv:
    prepare_cache()
    task = So101ReactiveExecution(randomisation=RandomisationConfig(observe_mass=False), tracking_weight=0.0)
    backend = "mjwarp" if DEVICE.type == "cuda" else "mujoco"
    sim = make_sim(backend, task.scene, n, DEVICE)
    return TaskEnv(task, sim)


class Inputs:
    """All worlds start together. Only the reference is precomputed, never the observed scene."""

    def __init__(self, env: TaskEnv):
        task = env.task
        times = torch.arange(-1, task.max_episode_steps + max(PREVIEW) + 2, device=env.device)
        q = torch.vmap(task.reference)(times)
        dq = (q[2:] - q[:-2]) / (2 * env.spec.control_dt)
        self.motion = torch.cat((q[1:-1], dq), dim=-1)
        self.offsets = torch.tensor(PREVIEW, device=env.device)
        self.history = None
        self.env = env
        if task.catch_roll_dim != 39:
            raise ValueError("Unexpected catch-roll state layout")

    def observe(self, tick: int, raw: Tensor) -> Tensor:
        env = self.env
        state = torch.cat((env.sim.joint_pos(), env.sim.joint_vel(), env.task.previous_action), dim=-1)[:, None]
        if self.history is None:
            self.history = state.expand(-1, HISTORY, -1)
        else:
            self.history = torch.cat((state, self.history[:, :-1]), dim=1)
        plan = self.motion[tick + self.offsets].transpose(0, 1)
        # The existing reach task ends with the pass bit. Both still and save have keep intent.
        return torch.cat((plan.flatten(1), self.history.flatten(1), raw[:, 18:39], raw[:, -1:]), dim=-1)


class Actor(nn.Module):
    """One MLP with the tracker's encoder weights and an expanded final decoder."""

    def __init__(self):
        super().__init__()
        self.norm = RunningNorm(TRACK_DIM)
        self.track = MotionActor(TRACK_DIM, MOTION_DIM, (256, 128), JOINTS)
        # The new features enter the six motor outputs with zero weight at initialization.
        self.scene = mlp(128 + SCENE_DIM + 18, (256, 128), JOINTS, 0.0, nn.SiLU)
        self.register_buffer(
            "scale", torch.tensor([5.0, 5.0, 5.0] * 2 + [3.0, 3.0, 3.0] + [1.0] * 9 + [5.0, 5.0, 5.0, 1.0])
        )

    def forward(self, obs: Tensor) -> Tensor:
        x = self.norm(obs[:, :TRACK_DIM])
        token = self.track.motion(x[:, :MOTION_DIM])
        history = self.track.history(x[:, MOTION_DIM:])
        extra = obs[:, TRACK_DIM:] * self.scale
        features = torch.cat([token, history, x[:, MOTION_DIM : MOTION_DIM + 18], extra], dim=-1)
        return self.track.decoder(torch.cat([token, history], -1)) + self.scene(features)
