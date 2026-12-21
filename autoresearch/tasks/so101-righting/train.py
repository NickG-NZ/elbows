"""Train an SO-101 multi-shape righting policy within `$AR_TIME_BUDGET` seconds and save `$AR_OUT_DIR/policy.pt`.

DAPG + Reference State Initialization (RSI) + multi-stage reward shaping + state-dependent exploration + GAE timeout
bootstrapping:
- Loads/collects balanced 5-shape demonstrations via `expert.py` (cached under `$AR_CACHE_DIR`).
- Pretrains the actor + privileged-state auxiliary head via de-confounded BC (`previous_action` dropout/noise, Huber).
- Trains with `RSIShapedRightingTask`: fixes the vanishing stillness gate, zero-slope tilt at lying-flat, and mid-episode
  table contact fear, while initializing a fading fraction of episodes (`rsi_start_prob -> 0`) from mid-trajectory demo
  states across all 5 shapes so RL immediately visits grasp/lift/place/release/settle on cylinders, boxes, and bottles.
- Uses state-dependent `log_std_head` (so exploration stays active when searching and drops near zero while settling),
  GAE timeout bootstrapping (stationary value targets for a time-blind critic), critic warmup, and fading BC loss so the
  second half of training is 100% pure outcome-driven RL on fresh `t = 0` starts.

Contract with eval.py: write `$AR_OUT_DIR/policy.pt`, define `load_policy(path, device)` returning an object with
`act(observation)` ([n, 54] -> [n, 6] in [-1, 1]) and `reset(env_ids)`, and save learning-curve checkpoints every
`$AR_CHECKPOINT_MIN` minutes under `$AR_OUT_DIR/checkpoints/policy_tMMM.pt`.
"""

from __future__ import annotations

import math
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import env as task_env
import torch
import torch.nn.functional as F
from elbows_sim.tasks.pose import GRIPPER_FRAME
from elbows_sim.tasks.so101_catch_roll import uniform_sampler
from torch import Tensor, nn

from elbows_sim import TaskEnv, make_sim

PRIVILEGED_STATE = 15  # exact [pos(3), vel(3), 0.1*angvel(3), z_axis(3), x_axis(3)] at critic[:, 54:69]
ACTION_DIM = task_env.ACTION_DIM
NUM_SHAPES = len(task_env.RIGHT_SHAPES)
SHOULDER_X = 0.0388353
AUG_DIM = 82  # 51 non-zero policy features + 31 robot-centric geometric & stillness features


def augment_obs(obs: Tensor) -> Tensor:
    """Deterministic robot-centric geometric & stillness features from 54-D policy obs -> 82-D."""
    grip = obs[:, 18:21]
    pos = obs[:, 21:24]
    linvel = obs[:, 24:27]
    angvel10 = obs[:, 27:30]
    z_ax = obs[:, 30:33]
    x_ax = obs[:, 33:36]
    hz = 0.1 * obs[:, 43:44]
    dp = obs[:, 48:51]

    rel_x = pos[:, 0:1] - SHOULDER_X
    rel_y = pos[:, 1:2]
    r_obj = torch.sqrt(rel_x * rel_x + rel_y * rel_y + 1e-8)
    rx, ry = rel_x / r_obj, rel_y / r_obj
    r_grip = torch.sqrt((grip[:, 0:1] - SHOULDER_X) ** 2 + grip[:, 1:2] ** 2 + 1e-8)

    def proj_rt(v: Tensor) -> Tensor:
        return torch.cat([v[:, 0:1] * rx + v[:, 1:2] * ry, -v[:, 0:1] * ry + v[:, 1:2] * rx], dim=-1)

    base_err = pos[:, 2:3] - hz
    top_vec = pos + (0.35 * hz) * z_ax - grip
    handle_vec = pos + 0.043 * x_ax - grip
    grip_dist = dp.norm(dim=-1, keepdim=True)
    top_dist = top_vec.norm(dim=-1, keepdim=True)
    arm_speed = obs[:, 6:12].norm(dim=-1, keepdim=True)
    obj_speed = linvel.norm(dim=-1, keepdim=True)
    obj_ang_speed = angvel10.norm(dim=-1, keepdim=True)
    upright_err = 1.0 - z_ax[:, 2:3]

    return torch.cat(
        [
            obs[:, :51],
            proj_rt(dp),
            proj_rt(z_ax),
            proj_rt(x_ax),
            proj_rt(linvel),
            proj_rt(angvel10),
            proj_rt(top_vec),
            proj_rt(handle_vec),
            base_err,
            top_vec,
            handle_vec,
            grip_dist,
            top_dist,
            r_obj,
            r_grip,
            rx,
            ry,
            arm_speed,
            obj_speed,
            obj_ang_speed,
            upright_err,
        ],
        dim=-1,
    )


def _mat_to_quat(rot: Tensor) -> Tensor:
    """Convert batch of 3x3 rotation matrices [..., 3, 3] to (w, x, y, z) unit quaternions."""
    r00, r01, r02 = rot[..., 0, 0], rot[..., 0, 1], rot[..., 0, 2]
    r10, r11, r12 = rot[..., 1, 0], rot[..., 1, 1], rot[..., 1, 2]
    r20, r21, r22 = rot[..., 2, 0], rot[..., 2, 1], rot[..., 2, 2]
    tr = r00 + r11 + r22
    w = torch.zeros_like(tr)
    x = torch.zeros_like(tr)
    y = torch.zeros_like(tr)
    z = torch.zeros_like(tr)

    m0 = tr > 0
    s0 = torch.sqrt((tr[m0] + 1.0).clamp(min=1e-8)) * 2.0
    w[m0], x[m0], y[m0], z[m0] = 0.25 * s0, (r21[m0] - r12[m0]) / s0, (r02[m0] - r20[m0]) / s0, (r10[m0] - r01[m0]) / s0

    m1 = (~m0) & (r00 > r11) & (r00 > r22)
    s1 = torch.sqrt((1.0 + r00[m1] - r11[m1] - r22[m1]).clamp(min=1e-8)) * 2.0
    w[m1], x[m1], y[m1], z[m1] = (r21[m1] - r12[m1]) / s1, 0.25 * s1, (r01[m1] + r10[m1]) / s1, (r02[m1] + r20[m1]) / s1

    m2 = (~m0) & (~m1) & (r11 > r22)
    s2 = torch.sqrt((1.0 + r11[m2] - r00[m2] - r22[m2]).clamp(min=1e-8)) * 2.0
    w[m2], x[m2], y[m2], z[m2] = (r02[m2] - r20[m2]) / s2, (r01[m2] + r10[m2]) / s2, 0.25 * s2, (r12[m2] + r21[m2]) / s2

    m3 = (~m0) & (~m1) & (~m2)
    s3 = torch.sqrt((1.0 + r22[m3] - r00[m3] - r11[m3]).clamp(min=1e-8)) * 2.0
    w[m3], x[m3], y[m3], z[m3] = (r10[m3] - r01[m3]) / s3, (r02[m3] + r20[m3]) / s3, (r12[m3] + r21[m3]) / s3, 0.25 * s3

    q = torch.stack([w, x, y, z], dim=-1)
    return q / q.norm(dim=-1, keepdim=True).clamp(min=1e-8)


def build_rsi_bank(
    demos: dict[str, Tensor], joint_middle: Tensor, joint_half_range: Tensor, dev: torch.device
) -> dict[int, dict[str, Tensor]]:
    """Build per-shape Reference State Initialization state bank directly from cached demos."""
    p = demos["policy_obs"]
    c = demos["critic_obs"]
    ep_steps = int(demos["steps_per_episode"])
    n_eps = p.shape[0] // ep_steps
    p_ep = p.view(n_eps, ep_steps, -1)
    c_ep = c.view(n_eps, ep_steps, -1)
    shapes = demos["episode_shapes"].long()

    pos = c_ep[:, :, 54:57]
    lin = c_ep[:, :, 57:60]
    ang = 10.0 * c_ep[:, :, 60:63]
    z_ax = c_ep[:, :, 63:66]
    z_ax = z_ax / z_ax.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    x_ax = c_ep[:, :, 66:69]
    y_ax = torch.cross(z_ax, x_ax, dim=-1)
    y_ax = y_ax / y_ax.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    x_ax = torch.cross(y_ax, z_ax, dim=-1)
    quat = _mat_to_quat(torch.stack([x_ax, y_ax, z_ax], dim=-1))
    obj_state = torch.cat([pos, quat, lin, ang], dim=-1)

    jm = joint_middle.detach().cpu()
    jhr = joint_half_range.detach().cpu()
    if "joint_pos" in demos and "joint_vel" in demos:
        qpos = demos["joint_pos"].view(n_eps, ep_steps, ACTION_DIM)
        qvel = demos["joint_vel"].view(n_eps, ep_steps, ACTION_DIM)
    else:
        qpos = p_ep[:, :, 0:6] * jhr + jm
        qvel = 10.0 * p_ep[:, :, 6:12]
    prev_act = p_ep[:, :, 12:18]
    he = 0.1 * c_ep[:, 0, 69:72]
    mass = c_ep[:, 0, 72]

    bank: dict[int, dict[str, Tensor]] = {}
    for s in range(len(task_env.RIGHT_SHAPES)):
        idx = (shapes == s).nonzero().squeeze(-1)
        if len(idx) == 0:
            continue
        he_s = he[idx]
        if s == task_env.CYLINDER:
            gd_s = torch.stack([he_s[:, 0], torch.zeros_like(he_s[:, 0]), torch.zeros_like(he_s[:, 0])], dim=-1)
        elif s == task_env.BOX:
            z0 = pos[idx, 0, 2]
            upper = torch.where((z0 - he_s[:, 0]).abs() < (z0 - he_s[:, 1]).abs(), he_s[:, 1], he_s[:, 0])
            gd_s = torch.stack([upper, torch.zeros_like(upper), torch.zeros_like(upper)], dim=-1)
        else:
            gd_val = torch.tensor(task_env.COMPOUND_SPECS[s][1], dtype=torch.float32)
            gd_s = gd_val.expand(len(idx), 3).clone()
        bank[s] = {
            "obj_state": obj_state[idx].to(dev),
            "qpos": qpos[idx].to(dev),
            "qvel": qvel[idx].to(dev),
            "prev_act": prev_act[idx].to(dev),
            "he": he_s.to(dev),
            "gd": gd_s.to(dev),
            "mass": mass[idx].to(dev),
        }
    return bank


class RSIShapedRightingTask(task_env.RightingTask):
    """Training-only task combining multi-stage reward shaping and fading Reference State Initialization."""

    def __init__(self, *args, rsi_t_range: tuple[int, int] = (30, 215), **kwargs):
        super().__init__(*args, **kwargs)
        self.rsi_bank: dict[int, dict[str, Tensor]] | None = None
        self.rsi_prob: float = 0.0
        self.rsi_t_min, self.rsi_t_max = rsi_t_range

    def bind(self, num_envs: int, device: torch.device) -> None:
        super().bind(num_envs, device)
        self.is_rsi = torch.zeros(num_envs, dtype=torch.bool, device=device)

    def set_rsi_bank(self, demos: dict[str, Tensor], rsi_prob: float) -> None:
        self.rsi_bank = build_rsi_bank(demos, self.joint_middle, self.joint_half_range, self.device)
        self.rsi_prob = rsi_prob

    def reset(self, sim, env_ids: Tensor, rng: torch.Generator) -> None:
        super().reset(sim, env_ids, rng)
        self.is_rsi[env_ids] = False
        if self.rsi_bank is None or self.rsi_prob <= 0.0 or len(env_ids) == 0:
            return

        rsi_mask = torch.rand(len(env_ids), generator=rng) < self.rsi_prob
        if not bool(rsi_mask.any()):
            return

        rsi_ids = env_ids[rsi_mask.to(env_ids.device)]
        self.is_rsi[rsi_ids] = True
        rsi_shapes = self.shape[rsi_ids]
        limits = sim.joint_limits().to(self.device)
        q_lo, q_hi = limits[:, 0] + 1e-3, limits[:, 1] - 1e-3
        hist_len = len(self.object_history)

        for s in range(len(task_env.RIGHT_SHAPES)):
            if s not in self.rsi_bank:
                continue
            sub = (rsi_shapes == s).nonzero().squeeze(-1)
            if len(sub) == 0:
                continue
            ids_s = rsi_ids[sub]
            m = len(ids_s)
            b = self.rsi_bank[s]
            pick = torch.randint(0, b["he"].shape[0], (m,), generator=rng).to(self.device)
            t0 = torch.randint(self.rsi_t_min, self.rsi_t_max + 1, (m,), generator=rng).to(self.device)

            he_s = b["he"][pick]
            gd_s = b["gd"][pick]
            mass_s = b["mass"][pick]
            if s == task_env.CYLINDER:
                sz = torch.stack([he_s[:, 0], he_s[:, 2], torch.zeros(m, device=self.device)], dim=-1)
                hollow = torch.full((m,), 0.5, device=self.device)
                sim.set_body_size_and_mass(
                    "object", ids_s, sz.to(sim.device), mass_s.to(sim.device), hollow.to(sim.device)
                )
            elif s == task_env.BOX:
                sim.set_body_size_and_mass("object_box", ids_s, he_s.to(sim.device), mass_s.to(sim.device))

            self.half_extents[ids_s] = he_s
            self.grasp_dims[ids_s] = gd_s
            self.mass[ids_s] = mass_s
            self.object_shape[ids_s] = torch.stack([he_s[:, 0], he_s[:, 2], mass_s], dim=-1)

            obs_he = he_s.clone()
            obs_gd = gd_s.clone()
            if self.randomisation.size_noise:
                noise = self.randomisation.size_noise
                scale = uniform_sampler(rng, m)((1 - noise, 1 + noise), m, 3).to(self.device)
                obs_he = obs_he * scale
                obs_gd = obs_gd * scale[:, :1]
            self.observed_half_extents[ids_s] = obs_he
            self.observed_grasp_dims[ids_s] = obs_gd
            if self.randomisation.observe_mass:
                self.observed_mass[ids_s] = mass_s

            obj_t0 = b["obj_state"][pick, t0]
            self._write_body_state(sim, task_env.RIGHT_BODIES[s], ids_s, obj_t0)
            qpos_t0 = b["qpos"][pick, t0].clamp(min=q_lo, max=q_hi)
            sim.set_joint_state(ids_s, qpos_t0, b["qvel"][pick, t0])
            self.previous_action[ids_s] = b["prev_act"][pick, t0]
            for h in range(hist_len):
                self.object_history[h, ids_s] = b["obj_state"][pick, (t0 - h).clamp(min=0)]
            self.touched[ids_s] = t0 >= 45

    def reward(self, sim, action: Tensor) -> Tensor:
        rc = self.reward_config
        out = self._outcome(sim)
        pos, z_axis, tilt_cos = out["pos"], out["z_axis"], out["tilt_cos"]
        speed, ang_speed, on_table = out["speed"], out["ang_speed"], out["on_table"]
        self.touched |= out["touching_object"]

        hz = self.half_extents[:, 2]
        gripper = sim.frame_pos(GRIPPER_FRAME)
        along_frac = torch.full_like(hz, 0.30)
        along_frac = torch.where(self.shape == task_env.BOTTLE, torch.full_like(hz, 0.50), along_frac)
        along_frac = torch.where(self.shape == task_env.CUP, torch.full_like(hz, 0.50), along_frac)
        grasp_point = pos + (along_frac * hz)[:, None] * z_axis
        gap = (grasp_point - gripper).norm(dim=-1)

        standing_free = on_table & out["upright"] & out["base_on_table"] & ~out["any_contact"]
        arm_speed = sim.joint_vel().norm(dim=-1)
        still_lim = rc.still_arm_speed or 0.2
        exact_success = standing_free & out["at_rest"] & (arm_speed < still_lim)

        not_free = (~standing_free).float()
        reach = (0.05 * torch.exp(-gap / 0.12) + 0.05 * torch.exp(-gap / 0.03)) * not_free

        # Monotonic lift progress when grasped/lifted (capped well below placed + standing_free)
        lift_z = ((pos[:, 2] - self.half_extents[:, 0]) / 0.06).clamp(0.0, 1.0)
        grasp_lift = 0.15 * lift_z * (~standing_free & on_table).float()

        up = tilt_cos.clamp(min=0.0)
        down = (-tilt_cos).clamp(min=0.0)
        lifted = (pos[:, 2] / hz.clamp(min=0.02)).clamp(0.0, 1.0)
        orient = ((0.20 * up + 0.30 * (up**2)) * (0.30 + 0.70 * lifted) - 0.05 * down) * on_table.float()

        base_close = torch.exp(-(pos[:, 2] - hz).abs() / 0.025)
        placed = 0.50 * (up**4) * base_close * on_table.float()

        obj_rest = torch.exp(-speed / 0.06) * torch.exp(-ang_speed / 0.30)
        steady_pre = 0.25 * obj_rest * (on_table & out["upright"] & out["base_on_table"] & out["any_contact"]).float()

        free_f = standing_free.float()
        vert_precision = 0.30 * torch.exp(-(1.0 - tilt_cos).clamp(min=0.0) / 0.005) * free_f
        arm_calm = 0.50 * torch.exp(-arm_speed / 0.80) + 0.50 * torch.exp(-arm_speed / 0.15)
        free_bonus = (1.20 + 0.80 * obj_rest + 1.20 * arm_calm) * free_f + 0.80 * exact_success.float()
        clearance = 0.30 * ((pos - gripper).norm(dim=-1) / 0.08).clamp(0.0, 1.0) * free_f

        table_pen_w = torch.where(out["upright"] & out["base_on_table"], 0.30, 0.05)
        table_pen = table_pen_w * (out["other_force"] / 10.0).clamp(max=5.0)
        vel_sq = (sim.joint_vel() ** 2).sum(-1)
        act_diff_sq = ((action - self.previous_action) ** 2).sum(-1)
        settle_vel_pen = 0.10 * free_f * vel_sq.clamp(max=10.0)
        settle_act_pen = 0.05 * free_f * act_diff_sq

        reward = (
            reach
            + grasp_lift
            + orient
            + placed
            + steady_pre
            + vert_precision
            + free_bonus
            + clearance
            - rc.fall_penalty * (~on_table).float()
            - table_pen
            - rc.velocity_penalty * vel_sq
            - rc.action_rate_penalty * act_diff_sq
            - settle_vel_pen
            - settle_act_pen
        )
        self.previous_action = action.detach().clone()
        return reward

    def metrics(self, sim) -> dict[str, Tensor]:
        m = super().metrics(sim)
        m["is_rsi"] = self.is_rsi.float()
        return m


def make_train_env(num_envs: int, seed: int, rsi_t_range: tuple[int, int]) -> TaskEnv:
    task = RSIShapedRightingTask(**task_env.TASK_KWARGS, rsi_t_range=rsi_t_range)
    backend = "mjwarp" if torch.cuda.is_available() else "mujoco"
    dev = torch.device("cpu") if backend == "mujoco" else task_env.device()
    return TaskEnv(task, make_sim(backend, task.scene, num_envs, dev), seed=seed)


@dataclass
class Config:
    num_envs: int = 8192
    rollout_steps: int = 32
    epochs: int = 4
    minibatches: int = 8
    gamma: float = 0.993  # 6 s (300-step) multi-stage horizon (+53% credit to initial grasp)
    gae_lambda: float = 0.95
    clip: float = 0.2
    lr: float = 1e-3
    desired_kl: float = 0.01
    lr_bounds: tuple[float, float] = (4.5e-5, 5e-3)
    ent_coef: float = 0.0002
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    actor_hidden: tuple[int, ...] = (512, 512, 256)
    critic_hidden: tuple[int, ...] = (1024, 512, 256)
    init_log_std: float = -1.0
    aux_coef: float = 0.1
    aux_horizon: int = 10
    # DAPG + RSI options:
    use_dapg: bool = True
    demo_episodes: int = 250
    bc_steps: int = 3000
    bc_batch_size: int = 2048
    bc_lr: float = 5e-4
    bc_prev_drop: float = 0.65
    bc_prev_noise: float = 0.25
    bc_joint_noise: float = 0.015
    dapg_init_log_std: float = -1.6
    dapg_desired_kl: float = 0.020
    dapg_max_actor_lr: float = 1e-3
    critic_warmup_iters: int = 20
    dapg_bc_coef: float = 0.10
    dapg_fade_fraction: float = 0.12
    rsi_start_prob: float = 0.50
    rsi_fade_fraction: float = 0.40
    rsi_t_min: int = 25
    rsi_t_max: int = 235


class RunningNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("var", torch.ones(dim))
        self.register_buffer("count", torch.tensor(eps))

    @torch.no_grad()
    def update(self, x: Tensor) -> None:
        batch_mean, batch_var, batch_count = x.mean(0), x.var(0, unbiased=False), x.shape[0]
        delta, total = batch_mean - self.mean, self.count + batch_count
        self.mean += delta * batch_count / total
        self.var = (
            self.var * self.count + batch_var * batch_count + delta**2 * self.count * batch_count / total
        ) / total
        self.var.clamp_(min=1e-4)
        self.count = total

    def forward(self, x: Tensor) -> Tensor:
        return ((x - self.mean) / torch.sqrt(self.var + self.eps)).clamp(-10.0, 10.0)


def mlp(inputs: int, hidden: tuple[int, ...], outputs: int, out_gain: float) -> nn.Sequential:
    layers: list[nn.Module] = []
    width = inputs
    for size in hidden:
        layers += [nn.Linear(width, size), nn.ELU()]
        width = size
    layers.append(nn.Linear(width, outputs))
    for layer in layers:
        if isinstance(layer, nn.Linear):
            nn.init.orthogonal_(layer.weight, gain=math.sqrt(2))
            nn.init.zeros_(layer.bias)
    nn.init.orthogonal_(layers[-1].weight, gain=out_gain)
    return nn.Sequential(*layers)


class ActorCritic(nn.Module):
    def __init__(self, obs_dim: int, critic_dim: int, act_dim: int, config: Config, init_log_std: float):
        super().__init__()
        self.norm = RunningNorm(AUG_DIM)
        self.critic_norm = RunningNorm(critic_dim)
        self.actor = mlp(AUG_DIM, config.actor_hidden, act_dim, out_gain=0.01)
        self.critic = mlp(critic_dim, config.critic_hidden, NUM_SHAPES, out_gain=1.0)
        self.log_std_head = nn.Linear(config.actor_hidden[-1], act_dim)
        nn.init.orthogonal_(self.log_std_head.weight, gain=0.01)
        nn.init.constant_(self.log_std_head.bias, init_log_std)
        self.aux_head = nn.Sequential(
            nn.Linear(config.actor_hidden[-1], 256), nn.ELU(), nn.Linear(256, 2 * PRIVILEGED_STATE)
        )
        self.state_norm = RunningNorm(PRIVILEGED_STATE)

    def _std(self, features: Tensor) -> Tensor:
        return self.log_std_head(features).clamp(-4.5, -0.8).exp()

    def dist_from_norm(self, norm_obs: Tensor) -> torch.distributions.Normal:
        features = self.actor[:-1](norm_obs)
        return torch.distributions.Normal(self.actor[-1](features), self._std(features))

    def dist_and_aux_from_norm(self, norm_obs: Tensor) -> tuple[torch.distributions.Normal, Tensor]:
        features = self.actor[:-1](norm_obs)
        return torch.distributions.Normal(self.actor[-1](features), self._std(features)), self.aux_head(features)

    def value_from_norm(self, norm_critic_obs: Tensor, shape_idx: Tensor) -> Tensor:
        return self.critic(norm_critic_obs).gather(-1, shape_idx.unsqueeze(-1)).squeeze(-1)

    def dist(self, obs: Tensor) -> torch.distributions.Normal:
        return self.dist_from_norm(self.norm(augment_obs(obs)))

    def dist_and_aux(self, obs: Tensor) -> tuple[torch.distributions.Normal, Tensor]:
        return self.dist_and_aux_from_norm(self.norm(augment_obs(obs)))

    def value(self, critic_obs: Tensor) -> Tensor:
        shape_idx = critic_obs[:, -NUM_SHAPES:].argmax(dim=-1)
        return self.value_from_norm(self.critic_norm(critic_obs), shape_idx)

    def deterministic(self, obs: Tensor) -> Tensor:
        return self.actor(self.norm(augment_obs(obs))).clamp(-1.0, 1.0)


class LoadedPolicy:
    def __init__(self, model: ActorCritic):
        self.model = model

    @torch.no_grad()
    def act(self, observation: Tensor) -> Tensor:
        return self.model.deterministic(observation)

    def reset(self, env_ids: Tensor) -> None:
        pass


def load_policy(path: str | Path, device: torch.device) -> LoadedPolicy:
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    cfg = Config(**checkpoint["config"])
    model = ActorCritic(
        checkpoint["obs_dim"], checkpoint["critic_dim"], checkpoint["act_dim"], cfg, cfg.init_log_std
    ).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return LoadedPolicy(model)


def save_checkpoint(path: Path, model: ActorCritic, obs_dim: int, critic_dim: int, config: Config) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "obs_dim": obs_dim,
            "critic_dim": critic_dim,
            "act_dim": ACTION_DIM,
            "config": asdict(config),
        },
        path,
    )


def corrupt_bc_obs(obs: Tensor, config: Config, prev_mean: Tensor | None = None) -> Tensor:
    """Break `previous_action` causal confusion (indices 12:18) and add small joint jitter during BC."""
    out = obs.clone()
    if config.bc_prev_drop > 0.0 or config.bc_prev_noise > 0.0:
        prev = out[:, 12:18]
        if config.bc_prev_noise > 0.0:
            prev = prev + torch.randn_like(prev) * config.bc_prev_noise
        if config.bc_prev_drop > 0.0:
            keep = (torch.rand(out.shape[0], 1, device=out.device) >= config.bc_prev_drop).float()
            fill = prev_mean.unsqueeze(0) if prev_mean is not None else 0.0
            prev = prev * keep + fill * (1.0 - keep)
        out[:, 12:18] = prev
    if config.bc_joint_noise > 0.0:
        out[:, 0:6] = out[:, 0:6] + torch.randn_like(out[:, 0:6]) * config.bc_joint_noise
    return out


def pretrain_bc(model: ActorCritic, demos: dict[str, Tensor], config: Config, dev: torch.device) -> float:
    p_obs = demos["policy_obs"].to(dev)
    c_obs = demos["critic_obs"].to(dev)
    acts = demos["actions"].to(dev)
    ep_steps = int(demos["steps_per_episode"])
    n_total = p_obs.shape[0]
    n_eps = n_total // ep_steps

    states = c_obs[:, task_env.POLICY_DIM : task_env.POLICY_DIM + PRIVILEGED_STATE]
    model.norm.update(augment_obs(p_obs))
    model.critic_norm.update(c_obs)
    model.state_norm.update(states)
    norm_states = model.state_norm(states)
    prev_mean = model.norm.mean[12:18].clone()

    ep_states = norm_states.view(n_eps, ep_steps, PRIVILEGED_STATE)
    fut_states = torch.zeros_like(ep_states)
    fut_valid = torch.zeros(n_eps, ep_steps, device=dev)
    h = config.aux_horizon
    if ep_steps > h:
        fut_states[:, : ep_steps - h] = ep_states[:, h:]
        fut_valid[:, : ep_steps - h] = 1.0
    fut_states_flat = fut_states.reshape(n_total, PRIVILEGED_STATE)
    fut_valid_flat = fut_valid.reshape(n_total)

    params = [*model.actor.parameters(), *model.aux_head.parameters()]
    opt = torch.optim.Adam(params, lr=config.bc_lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=config.bc_steps, eta_min=1e-5)
    last_loss = 0.0
    for step in range(1, config.bc_steps + 1):
        idx = torch.randint(0, n_total, (config.bc_batch_size,), device=dev)
        ob_in = corrupt_bc_obs(p_obs[idx], config, prev_mean)
        dist, aux = model.dist_and_aux(ob_in)
        bc_err = F.smooth_l1_loss(dist.loc, acts[idx], beta=0.05)
        cur_aux = (aux[:, :PRIVILEGED_STATE] - norm_states[idx]).pow(2).mean()
        fut_err = (aux[:, PRIVILEGED_STATE:] - fut_states_flat[idx]).pow(2).mean(-1)
        fut_aux = (fut_err * fut_valid_flat[idx]).sum() / fut_valid_flat[idx].sum().clamp(min=1.0)
        loss = bc_err + config.aux_coef * (cur_aux + fut_aux)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(params, config.max_grad_norm)
        opt.step()
        sched.step()
        last_loss = float(bc_err.item())
        if step % 500 == 0 or step == config.bc_steps:
            print(f"[BC] step {step}/{config.bc_steps} smooth_l1={last_loss:.5f}", flush=True)
    return last_loss


def train(config: Config, *, budget_s: float, seed: int, out_dir: Path, cache_dir: Path) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    dev = task_env.device()
    demos = None
    if config.use_dapg:
        import expert

        demos = expert.get_or_collect_demos(cache_dir, target_episodes=config.demo_episodes, seed=100 + seed)
        print(f"loaded {demos['episodes']} demo episodes ({demos['actions'].shape[0]:,} transitions)", flush=True)

    num_envs = config.num_envs if torch.cuda.is_available() else min(config.num_envs, 64)
    env = make_train_env(num_envs, seed, (config.rsi_t_min, config.rsi_t_max))
    if demos is not None and config.rsi_start_prob > 0.0:
        env.task.set_rsi_bank(demos, config.rsi_start_prob)

    obs_dict = env.reset(seed=seed)
    obs, critic_obs = obs_dict["policy"], obs_dict["critic"]
    obs_dim, critic_dim = obs.shape[-1], critic_obs.shape[-1]

    init_std = config.dapg_init_log_std if config.use_dapg else config.init_log_std
    model = ActorCritic(obs_dim, critic_dim, ACTION_DIM, config, init_std).to(dev)

    demo_p_obs = demo_acts = prev_mean = None
    if demos is not None:
        pretrain_bc(model, demos, config, dev)
        demo_p_obs = demos["policy_obs"].to(dev)
        demo_acts = demos["actions"].to(dev)
        prev_mean = model.norm.mean[12:18].clone()

    actor_params = [*model.actor.parameters(), *model.log_std_head.parameters(), *model.aux_head.parameters()]
    critic_params = list(model.critic.parameters())
    actor_lr = min(3e-4, config.dapg_max_actor_lr) if config.use_dapg else config.lr
    actor_opt = torch.optim.Adam(actor_params, lr=actor_lr, eps=1e-5)
    critic_opt = torch.optim.Adam(critic_params, lr=config.lr, eps=1e-5)

    n, steps = num_envs, config.rollout_steps
    aug_observations = torch.zeros(steps, n, AUG_DIM, device=dev)
    critic_observations = torch.zeros(steps, n, critic_dim, device=dev)
    shape_ids = torch.zeros(steps, n, dtype=torch.long, device=dev)
    states = torch.zeros(steps, n, PRIVILEGED_STATE, device=dev)
    actions = torch.zeros(steps, n, ACTION_DIM, device=dev)
    log_probs = torch.zeros(steps, n, device=dev)
    rewards = torch.zeros(steps, n, device=dev)
    dones = torch.zeros(steps, n, device=dev)
    values = torch.zeros(steps, n, device=dev)

    ckpt_dir = out_dir / "checkpoints"
    checkpoint_min = float(os.environ.get("AR_CHECKPOINT_MIN", "10"))
    next_ckpt = 1
    start = time.perf_counter()
    iteration = 0
    desired_kl = config.dapg_desired_kl if config.use_dapg else config.desired_kl
    max_actor_lr = config.dapg_max_actor_lr if config.use_dapg else config.lr_bounds[1]
    ep_succ: list[Tensor] = []
    ep_free: list[Tensor] = []
    ep_shape: list[Tensor] = []
    ep_rsi: list[Tensor] = []
    ep_fail: list[Tensor] = []

    while time.perf_counter() - start < budget_s:
        iteration += 1
        elapsed = time.perf_counter() - start
        progress = min(1.0, elapsed / max(budget_s, 1.0))
        in_critic_warmup = config.use_dapg and (iteration <= config.critic_warmup_iters)
        if config.use_dapg and not in_critic_warmup:
            fade = max(0.0, 1.0 - progress / max(config.dapg_fade_fraction, 1e-6))
            bc_weight = config.dapg_bc_coef * fade
        else:
            bc_weight = 0.0
        if config.use_dapg and config.rsi_start_prob > 0.0:
            rsi_fade = max(0.0, 1.0 - progress / max(config.rsi_fade_fraction, 1e-6))
            env.task.rsi_prob = config.rsi_start_prob * rsi_fade

        # Smooth late-stage precision polishing over final 35% of budget + full cosine critic LR decay.
        if progress <= 0.65:
            polish = 1.0
        else:
            polish = 0.5 * (1.0 + math.cos(math.pi * (progress - 0.65) / 0.35))
        cur_desired_kl = 0.008 + (desired_kl - 0.008) * polish
        cur_lr_floor = 8e-6 + (config.lr_bounds[0] - 8e-6) * polish
        cur_lr_max = 6e-5 + (max_actor_lr - 6e-5) * polish
        cur_ent_coef = config.ent_coef * polish
        actor_opt.param_groups[0]["lr"] = min(cur_lr_max, max(cur_lr_floor, actor_opt.param_groups[0]["lr"]))
        critic_opt.param_groups[0]["lr"] = 1.5e-4 + (config.lr - 1.5e-4) * 0.5 * (1.0 + math.cos(math.pi * progress))

        with torch.no_grad():
            for t in range(steps):
                aug_o = augment_obs(obs)
                sh_t = critic_obs[:, -NUM_SHAPES:].argmax(dim=-1)
                if not config.use_dapg:
                    model.norm.update(aug_o)
                model.critic_norm.update(critic_obs)
                raw_state = critic_obs[:, obs_dim : obs_dim + PRIVILEGED_STATE]
                model.state_norm.update(raw_state)
                states[t] = model.state_norm(raw_state)
                aug_observations[t] = aug_o
                critic_observations[t] = critic_obs
                shape_ids[t] = sh_t
                dist = model.dist_from_norm(model.norm(aug_o))
                action = dist.sample()
                actions[t] = action
                log_probs[t] = dist.log_prob(action).sum(-1)
                values[t] = model.value_from_norm(model.critic_norm(critic_obs), sh_t)

                step_res = env.step(action.clamp(-1.0, 1.0))
                obs, critic_obs = step_res.obs["policy"], step_res.obs["critic"]
                done_mask = step_res.terminated | step_res.truncated
                timeout = step_res.truncated.clone()
                if "episode" in step_res.info:
                    ep = step_res.info["episode"]
                    if "sim_failed" in ep:
                        done_ids = done_mask.nonzero().squeeze(-1)
                        sf = ep["sim_failed"].reshape(-1)
                        timeout[done_ids[sf > 0.5]] = False
                        ep_fail.append(sf)
                    if "success" in ep:
                        ep_succ.append(ep["success"].reshape(-1))
                        ep_free.append(ep["standing_free"].reshape(-1))
                        ep_shape.append(ep["shape"].reshape(-1).long())
                        ep_rsi.append(ep["is_rsi"].reshape(-1))

                # Timeout bootstrapping keeps infinite-horizon critic values stationary at the 300-step limit.
                rewards[t] = step_res.reward + config.gamma * values[t] * timeout.float()
                dones[t] = done_mask.float()

            next_val = model.value(critic_obs)
            advantages = torch.zeros_like(rewards)
            gae = torch.zeros_like(next_val)
            for t in reversed(range(steps)):
                nonterm = 1.0 - dones[t]
                delta = rewards[t] + config.gamma * next_val * nonterm - values[t]
                gae = delta + config.gamma * config.gae_lambda * nonterm * gae
                advantages[t] = gae
                next_val = values[t]
            returns = advantages + values

            h = config.aux_horizon
            future_states = torch.zeros_like(states)
            future_valid = torch.zeros(steps, n, device=dev)
            if steps > h:
                future_states[: steps - h] = states[h:]
                for t in range(steps - h):
                    future_valid[t] = (1.0 - dones[t : t + h]).prod(0)

        batch = steps * n
        with torch.no_grad():
            norm_obs_flat = model.norm(aug_observations.reshape(batch, -1))
            norm_c_obs_flat = model.critic_norm(critic_observations.reshape(batch, -1))
        flat = (
            states.reshape(batch, -1),
            future_states.reshape(batch, -1),
            future_valid.reshape(batch),
            norm_obs_flat,
            norm_c_obs_flat,
            shape_ids.reshape(batch),
            actions.reshape(batch, -1),
            log_probs.reshape(batch),
            advantages.reshape(batch),
            returns.reshape(batch),
        )
        mb_size = max(1, batch // config.minibatches)
        kl_sum, updates = 0.0, 0
        for _ in range(config.epochs):
            perm = torch.randperm(batch, device=dev)
            for i in range(config.minibatches):
                idx = perm[i * mb_size : (i + 1) * mb_size]
                st_b, fut_b, fut_v_b, norm_o_b, norm_c_b, sh_b, act_b, old_lp_b, adv_b, ret_b = (x[idx] for x in flat)

                value_loss = (model.value_from_norm(norm_c_b, sh_b) - ret_b).pow(2).mean()
                critic_opt.zero_grad()
                (config.vf_coef * value_loss).backward()
                nn.utils.clip_grad_norm_(critic_params, config.max_grad_norm)
                critic_opt.step()

                if in_critic_warmup:
                    continue

                dist, aux = model.dist_and_aux_from_norm(norm_o_b)
                cur_err = (aux[:, :PRIVILEGED_STATE] - st_b).pow(2).mean(-1)
                fut_err = (aux[:, PRIVILEGED_STATE:] - fut_b).pow(2).mean(-1)
                fut_loss = (fut_err * fut_v_b).sum() / fut_v_b.sum().clamp(min=1.0)
                aux_loss = cur_err.mean() + fut_loss

                log_ratio = dist.log_prob(act_b).sum(-1) - old_lp_b
                ratio = log_ratio.exp()
                adv_norm = (adv_b - adv_b.mean()) / (adv_b.std() + 1e-8)
                policy_loss = -torch.min(
                    ratio * adv_norm, ratio.clamp(1.0 - config.clip, 1.0 + config.clip) * adv_norm
                ).mean()
                entropy = dist.entropy().sum(-1).mean()

                bc_loss = torch.tensor(0.0, device=dev)
                if bc_weight > 0.0 and demo_p_obs is not None and demo_acts is not None:
                    d_idx = torch.randint(0, demo_p_obs.shape[0], (config.bc_batch_size,), device=dev)
                    demo_dist = model.dist(corrupt_bc_obs(demo_p_obs[d_idx], config, prev_mean))
                    bc_loss = F.smooth_l1_loss(demo_dist.loc, demo_acts[d_idx], beta=0.05)

                actor_loss = policy_loss - cur_ent_coef * entropy + config.aux_coef * aux_loss + bc_weight * bc_loss
                if not torch.isfinite(actor_loss):
                    raise FloatingPointError("non-finite actor loss")
                actor_opt.zero_grad()
                actor_loss.backward()
                nn.utils.clip_grad_norm_(actor_params, config.max_grad_norm)
                actor_opt.step()

                with torch.no_grad():
                    kl = ((ratio - 1.0) - log_ratio).mean().item()
                if kl > 1.5 * cur_desired_kl:
                    actor_opt.param_groups[0]["lr"] = max(cur_lr_floor, actor_opt.param_groups[0]["lr"] / 1.2)
                elif kl < 0.75 * cur_desired_kl:
                    actor_opt.param_groups[0]["lr"] = min(cur_lr_max, actor_opt.param_groups[0]["lr"] * 1.2)
                kl_sum += kl
                updates += 1

        elapsed_min = (time.perf_counter() - start) / 60.0
        if checkpoint_min > 0 and elapsed_min >= next_ckpt * checkpoint_min:
            minutes = round(next_ckpt * checkpoint_min)
            next_ckpt += 1
            save_checkpoint(ckpt_dir / f"policy_t{minutes:03d}.pt", model, obs_dim, critic_dim, config)

        if iteration % 20 == 0 or iteration == 1:
            if ep_succ:
                s_all = torch.cat(ep_succ)
                f_all = torch.cat(ep_free)
                sh_all = torch.cat(ep_shape)
                r_all = torch.cat(ep_rsi) > 0.5
                fresh = ~r_all
                fresh_succ = s_all[fresh].mean().item() if fresh.any() else float("nan")
                rsi_succ = s_all[r_all].mean().item() if r_all.any() else float("nan")
                free_val = f_all[fresh].mean().item() if fresh.any() else f_all.mean().item()
                per_sh = " ".join(
                    f"{name[:3]}:"
                    f"{(s_all[fresh & (sh_all == idx)].mean().item() if (fresh & (sh_all == idx)).any() else float('nan')):.2f}/"
                    f"{(s_all[r_all & (sh_all == idx)].mean().item() if (r_all & (sh_all == idx)).any() else float('nan')):.2f}"
                    for idx, name in enumerate(task_env.RIGHT_SHAPES)
                )
                fail_rate = torch.cat(ep_fail).mean().item() if ep_fail else 0.0
            else:
                fresh_succ = rsi_succ = free_val = float("nan")
                fail_rate = 0.0
                per_sh = ""
            with torch.no_grad():
                std_sample = model.dist(obs).scale.mean(-1)
                s10, s50, s90 = torch.quantile(std_sample, torch.tensor([0.1, 0.5, 0.9], device=dev)).tolist()
            mean_kl = kl_sum / max(updates, 1)
            print(
                f"iter {iteration:4d} min {elapsed_min:5.1f} steps {iteration * batch:,} "
                f"fresh {fresh_succ:.3f} rsi {rsi_succ:.3f} free {free_val:.3f} [{per_sh}] "
                f"p_rsi {env.task.rsi_prob:.2f} bc_w {bc_weight:.2f} kl {mean_kl:.4f} "
                f"lr {actor_opt.param_groups[0]['lr']:.2e} std {s10:.3f}/{s50:.3f}/{s90:.3f} fail {fail_rate:.4f}",
                flush=True,
            )
            ep_succ.clear()
            ep_free.clear()
            ep_shape.clear()
            ep_rsi.clear()
            ep_fail.clear()

    env.close()
    save_checkpoint(out_dir / "policy.pt", model, obs_dim, critic_dim, config)
    print(f"finished {iteration} iterations in {(time.perf_counter() - start) / 60.0:.1f} min", flush=True)


if __name__ == "__main__":
    train(
        Config(),
        budget_s=float(os.environ.get("AR_TIME_BUDGET", "60")),
        seed=int(os.environ.get("AR_SEED", "0")),
        out_dir=Path(os.environ.get("AR_OUT_DIR", "artifacts")),
        cache_dir=Path(os.environ.get("AR_CACHE_DIR", os.path.expanduser("~/.cache/autoresearch"))),
    )
