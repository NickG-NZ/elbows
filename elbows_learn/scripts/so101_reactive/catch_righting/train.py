"""Train an SO-101 catch + righting policy (tip catch & stand-up + floor recovery + untouched wobble/still).

Warm-starts directly from a trained `so101-righting` policy (e.g. `afcae951/policy.pt`, identical 54-D policy obs
and 82-D geometric `augment_obs`), initializes a fresh 20-head (4 scenarios x 5 shapes) asymmetric critic with
critic warmup, then runs shaped PPO with GAE timeout bootstrapping and late-stage cosine precision polishing.
"""

from __future__ import annotations

import argparse
import dataclasses
import math
import os
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from elbows_sim.core.sim import Sim
from elbows_sim.tasks.pose import GRIPPER_FRAME
from elbows_sim.tasks.so101_catch_roll import TABLE_X, TABLE_Y
from torch import Tensor, nn

from elbows_sim import TaskEnv, make_sim

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import task as cr_task

PRIVILEGED_STATE = 15  # exact [pos(3), vel(3), 0.1*angvel(3), z_axis(3), x_axis(3)] at critic[:, 54:69]
ACTION_DIM = cr_task.ACTION_DIM
NUM_SHAPES = len(cr_task.RIGHT_SHAPES)
NUM_SCENARIOS = len(cr_task.SCENARIOS)
NUM_HEADS = NUM_SCENARIOS * NUM_SHAPES
SHOULDER_X = 0.0388353
AUG_DIM = 82  # exact match with afcae951 for direct warm-start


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


class ShapedCatchRightingTask(cr_task.CatchRightingTask):
    """Training reward unifying mid-fall tip catch, post-fall floor righting, and untouched wobble/still."""

    def reward(self, sim: Sim, action: Tensor) -> Tensor:
        rc = self.reward_config
        out = self._outcome(sim)
        pos, z_axis, tilt_cos, speed = out["pos"], out["z_axis"], out["tilt_cos"], out["speed"]
        on_table = out["on_table"]
        touching = out["touching_object"]
        any_contact = out["any_contact"]

        harmless = (self.scenario == cr_task.WOBBLE) | (self.scenario == cr_task.STILL)
        is_tip = self.scenario == cr_task.TIP
        active = ~harmless

        # Detect one-time transitions before mutating episode trackers.
        first_false_touch = harmless & (~self.touched) & touching
        first_fall_flat = is_tip & (~self.ever_fell_flat) & (tilt_cos < cr_task.FALLEN_TILT_COS)

        self.touched |= touching
        self.ever_fell_flat |= tilt_cos < cr_task.FALLEN_TILT_COS
        self.max_tilt_deg = torch.maximum(self.max_tilt_deg, out["tilt_deg"])

        hz = self.half_extents[:, 2]
        gripper = sim.frame_pos(GRIPPER_FRAME)
        arm_speed = sim.joint_vel().norm(dim=-1)
        standing_free = on_table & out["upright"] & out["base_on_table"] & ~any_contact

        rest = torch.exp(-((speed / 0.08) ** 2)) * torch.exp(-((out["ang_speed"] / 0.50) ** 2))
        calm = torch.exp(-((arm_speed / 0.55) ** 2))
        exact_success = standing_free & out["at_rest"] & (arm_speed < (rc.still_arm_speed or 0.2))

        # --- Harmless scenarios (wobble / still): full bonus only when completely untouched ---
        harmless_ok = harmless & standing_free & (~self.touched)
        harmless_rew = (
            harmless_ok.float() * (2.2 + 0.50 * rest + 0.50 * calm + 0.90 * exact_success.float())
            - 2.5 * first_false_touch.float()
            - 0.15 * (harmless & touching).float()
        )

        # --- Mid-fall tip catch shaping (active & never fell flat yet) ---
        mid_tip = is_tip & (~self.ever_fell_flat)
        vel = out["state"][:, 7:10]
        ang = out["state"][:, 10:13]
        offset_upper = (0.55 * hz)[:, None] * z_axis
        upper_pt = pos + offset_upper
        upper_vel = vel + torch.cross(ang, offset_upper, dim=-1)
        lead_pt = upper_pt + 0.14 * upper_vel
        lead_pt = torch.stack(
            [lead_pt[:, 0].clamp(*TABLE_X), lead_pt[:, 1].clamp(*TABLE_Y), upper_pt[:, 2].clamp(min=0.02)], dim=-1
        )
        lead_gap = (lead_pt - gripper).norm(dim=-1)
        intercept_reach = 0.50 * torch.exp(-lead_gap / 0.10) * (mid_tip & ~standing_free).float()
        mid_up = (
            0.80 * tilt_cos.clamp(0.0, 1.0) * (mid_tip & on_table).float()
            + 1.00
            * ((tilt_cos - cr_task.NEAR_UPRIGHT_COS) / (1.0 - cr_task.NEAR_UPRIGHT_COS)).clamp(0.0, 1.0)
            * (mid_tip & on_table & out["base_on_table"]).float()
        )
        mid_save_bonus = 1.50 * (mid_tip & standing_free).float() * (0.4 + 0.6 * rest * calm)

        # --- Floor-recovery righting shaping (fallen anchor OR missed tip after hitting table) ---
        floor_mode = active & self.ever_fell_flat
        grasp_point = pos + 0.25 * hz[:, None] * z_axis
        gap = (grasp_point - gripper).norm(dim=-1)
        reach = 0.18 * torch.exp(-gap / 0.12) * (floor_mode & ~standing_free).float()

        up_lin = tilt_cos.clamp(0.0, 1.0)
        lifted = (pos[:, 2] / hz).clamp(0.0, 1.0)
        grasp_lift = (
            0.22 * ((pos[:, 2] - self.half_extents[:, 0]) / 0.04).clamp(0.0, 1.0) * (floor_mode & on_table).float()
        )
        orient = (
            0.55 * (0.4 * up_lin + 0.6 * up_lin * up_lin) * (0.25 + 0.75 * lifted) * (floor_mode & on_table).float()
        )
        near_up = ((tilt_cos - cr_task.NEAR_UPRIGHT_COS) / (1.0 - cr_task.NEAR_UPRIGHT_COS)).clamp(0.0, 1.0)
        placed = 0.80 * near_up * (floor_mode & on_table & out["base_on_table"]).float()
        steady_pre = 0.20 * rest * (floor_mode & on_table & out["upright"] & out["base_on_table"]).float()

        # --- Shared active standing-free + clearance ---
        active_free = (active & standing_free).float() * (
            2.20 + 0.50 * rest + 0.50 * calm + 0.90 * exact_success.float()
        )
        clearance = 0.35 * ((pos - gripper).norm(dim=-1) / 0.06).clamp(0.0, 1.0) * (active & standing_free).float()

        # Relaxed table-contact penalty while actively grasping from the floor; strict once upright or harmless.
        contact_w = torch.where(floor_mode & ~standing_free, 0.08, rc.contact_penalty)

        reward = (
            harmless_rew
            + intercept_reach
            + mid_up
            + mid_save_bonus
            + reach
            + grasp_lift
            + orient
            + placed
            + steady_pre
            + active_free
            + clearance
            - 2.0 * first_fall_flat.float()
            - rc.fall_penalty * (~on_table).float()
            - contact_w * (out["other_force"] / 10.0).clamp(max=5.0)
            - rc.velocity_penalty * (sim.joint_vel() ** 2).sum(-1)
            - rc.action_rate_penalty * ((action - self.previous_action) ** 2).sum(-1)
        )
        self.previous_action = action.detach().clone()
        return reward


def make_train_env(num_envs: int, seed: int, task_kwargs: dict | None = None) -> TaskEnv:
    task = ShapedCatchRightingTask(**(cr_task.TASK_KWARGS if task_kwargs is None else task_kwargs))
    backend = "mjwarp" if torch.cuda.is_available() else "mujoco"
    dev = torch.device("cpu") if backend == "mujoco" else cr_task.device()
    return TaskEnv(task, make_sim(backend, task.scene, num_envs, dev), seed=seed)


@dataclass
class Config:
    num_envs: int = 8192
    rollout_steps: int = 32
    epochs: int = 4
    minibatches: int = 8
    gamma: float = 0.993
    harmless_gamma: float = 0.985
    gae_lambda: float = 0.95
    clip: float = 0.2
    value_coef: float = 1.0
    ent_coef: float = 0.0
    aux_coef: float = 0.1
    aux_horizon: int = 10
    lr: float = 1e-3
    actor_lr: float = 8e-5
    max_actor_lr: float = 1.5e-4
    desired_kl: float = 0.010
    lr_floor: float = 2e-5
    polish_start: float = 0.65
    polish_final_kl: float = 0.005
    polish_final_lr_floor: float = 6e-6
    polish_final_max_lr: float = 4e-5
    critic_final_lr: float = 1.5e-4
    max_grad_norm: float = 1.0
    critic_warmup_iters: int = 30
    warm_log_std_bump: float = 0.15
    floor_anchor_coef: float = 0.25
    floor_anchor_fade: float = 0.50
    log_std_min: float = -4.5
    log_std_max: float = -2.0
    actor_hidden: tuple[int, ...] = (512, 512, 256)
    critic_hidden: tuple[int, ...] = (512, 512, 256)


class RunningNorm(nn.Module):
    def __init__(self, size: int, epsilon: float = 1e-5):
        super().__init__()
        self.register_buffer("mean", torch.zeros(size))
        self.register_buffer("var", torch.ones(size))
        self.register_buffer("count", torch.tensor(epsilon))

    @torch.no_grad()
    def update(self, x: Tensor) -> None:
        batch = x.reshape(-1, x.shape[-1])
        n = batch.shape[0]
        if n == 0:
            return
        mean = batch.mean(0)
        var = batch.var(0, unbiased=False)
        delta = mean - self.mean
        total = self.count + n
        self.mean = self.mean + delta * n / total
        m2 = self.var * self.count + var * n + delta.pow(2) * self.count * n / total
        self.var = (m2 / total).clamp(min=1e-6)
        self.count = total

    def forward(self, x: Tensor) -> Tensor:
        return ((x - self.mean) / self.var.sqrt()).clamp(-10.0, 10.0)


def mlp(in_dim: int, hidden: tuple[int, ...], out_dim: int) -> nn.Sequential:
    layers: list[nn.Module] = []
    dim = in_dim
    for h in hidden:
        layers.extend([nn.Linear(dim, h), nn.ELU()])
        dim = h
    layers.append(nn.Linear(dim, out_dim))
    return nn.Sequential(*layers)


class ActorCritic(nn.Module):
    def __init__(self, obs_dim: int, critic_dim: int, action_dim: int, config: Config):
        super().__init__()
        self.norm = RunningNorm(AUG_DIM)
        self.critic_norm = RunningNorm(critic_dim)
        self.state_norm = RunningNorm(PRIVILEGED_STATE)
        self.actor = mlp(AUG_DIM, config.actor_hidden, action_dim)
        self.log_std_head = nn.Linear(config.actor_hidden[-1], action_dim)
        nn.init.zeros_(self.log_std_head.weight)
        nn.init.constant_(self.log_std_head.bias, -2.5)
        self.aux_head = nn.Linear(config.actor_hidden[-1], 2 * PRIVILEGED_STATE)
        self.critic = mlp(critic_dim, config.critic_hidden, NUM_HEADS)
        self.log_std_min = config.log_std_min
        self.log_std_max = config.log_std_max

    def _actor_trunk_from_norm(self, x: Tensor) -> Tensor:
        for layer in self.actor[:-1]:
            x = layer(x)
        return x

    def dist_and_aux_from_norm(self, x: Tensor) -> tuple[torch.distributions.Normal, Tensor]:
        h = self._actor_trunk_from_norm(x)
        mean = self.actor[-1](h)
        log_std = self.log_std_head(h).clamp(self.log_std_min, self.log_std_max)
        return torch.distributions.Normal(mean, log_std.exp()), self.aux_head(h)

    def dist_from_aug(self, aug: Tensor) -> torch.distributions.Normal:
        h = self._actor_trunk_from_norm(self.norm(aug))
        mean = self.actor[-1](h)
        log_std = self.log_std_head(h).clamp(self.log_std_min, self.log_std_max)
        return torch.distributions.Normal(mean, log_std.exp())

    def value(self, critic_obs: Tensor, head_id: Tensor) -> Tensor:
        vals = self.critic(self.critic_norm(critic_obs))
        return vals.gather(-1, head_id.unsqueeze(-1)).squeeze(-1)

    def value_from_norm(self, norm_c: Tensor, head_id: Tensor) -> Tensor:
        vals = self.critic(norm_c)
        return vals.gather(-1, head_id.unsqueeze(-1)).squeeze(-1)

    @torch.no_grad()
    def act(self, obs: Tensor) -> Tensor:
        return self.actor(self.norm(augment_obs(obs)))

    def reset(self, env_ids: Tensor) -> None:
        pass


def warm_start_from_righting(
    model: ActorCritic, ckpt_path: Path, dev: torch.device, log_std_bump: float
) -> ActorCritic:
    """Copy pretrained actor, log_std_head, aux_head, and observation norms from a `so101-righting` checkpoint,
    returning a frozen reference copy for the fading floor-recovery anchor."""
    ckpt = torch.load(ckpt_path, map_location=dev, weights_only=True)
    src = ckpt.get("model") or ckpt["state_dict"]
    dst = model.state_dict()
    copied = 0
    for key, val in src.items():
        if (
            key.startswith(("actor.", "log_std_head.", "aux_head.", "norm.", "state_norm."))
            and key in dst
            and dst[key].shape == val.shape
        ):
            dst[key].copy_(val)
            copied += 1
    if copied == 0:
        raise RuntimeError(f"no actor/norm tensors matched from {ckpt_path}")
    model.load_state_dict(dst)

    # Keep a frozen copy of the pretrained righting actor BEFORE bumping exploration std.
    ref_cfg = Config()
    ref_model = ActorCritic(ckpt["obs_dim"], model.critic_norm.mean.numel(), ckpt["act_dim"], ref_cfg).to(dev)
    ref_model.load_state_dict(model.state_dict())
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    with torch.no_grad():
        model.log_std_head.bias.add_(log_std_bump)
    print(
        f"warm-started {copied} actor/log_std/norm tensors from {ckpt_path} (log_std bump={log_std_bump:+.2f})",
        flush=True,
    )
    return ref_model


def save_checkpoint(path: Path, model: ActorCritic, obs_dim: int, critic_dim: int, config: Config) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "obs_dim": obs_dim,
            "critic_dim": critic_dim,
            "action_dim": ACTION_DIM,
            "config": asdict(config),
            "state_dict": model.state_dict(),
        },
        path,
    )


def load_policy(path: str | Path, dev: torch.device) -> ActorCritic:
    ckpt = torch.load(path, map_location=dev, weights_only=True)
    raw = ckpt["config"]
    cfg = Config(
        **{
            k: (tuple(v) if isinstance(v, list) else v)
            for k, v in raw.items()
            if k in {f.name for f in dataclasses.fields(Config)}
        }
    )
    model = ActorCritic(ckpt["obs_dim"], ckpt["critic_dim"], ckpt["action_dim"], cfg).to(dev)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model


def train(
    config: Config,
    *,
    budget_s: float,
    seed: int,
    out_dir: Path,
    warm_start: Path | None = None,
) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    dev = cr_task.device()
    num_envs = config.num_envs if torch.cuda.is_available() else min(config.num_envs, 64)
    env = make_train_env(num_envs, seed)
    obs_dict = env.reset(seed=seed)
    obs, critic_obs = obs_dict["policy"], obs_dict["critic"]
    obs_dim, critic_dim = obs.shape[-1], critic_obs.shape[-1]

    model = ActorCritic(obs_dim, critic_dim, ACTION_DIM, config).to(dev)
    ref_model: ActorCritic | None = None
    if warm_start is not None and warm_start.is_file():
        ref_model = warm_start_from_righting(model, warm_start, dev, config.warm_log_std_bump)
    else:
        print("training from scratch (no warm-start checkpoint provided)", flush=True)

    actor_params = [*model.actor.parameters(), *model.log_std_head.parameters(), *model.aux_head.parameters()]
    critic_params = list(model.critic.parameters())
    actor_lr = config.actor_lr
    actor_opt = torch.optim.Adam(actor_params, lr=actor_lr, eps=1e-5)
    critic_opt = torch.optim.Adam(critic_params, lr=config.lr, eps=1e-5)

    n, steps = num_envs, config.rollout_steps
    aug_obs_buf = torch.zeros(steps, n, AUG_DIM, device=dev)
    critic_obs_buf = torch.zeros(steps, n, critic_dim, device=dev)
    head_ids_buf = torch.zeros(steps, n, dtype=torch.long, device=dev)
    gammas_buf = torch.zeros(steps, n, device=dev)
    states_buf = torch.zeros(steps, n, PRIVILEGED_STATE, device=dev)
    actions_buf = torch.zeros(steps, n, ACTION_DIM, device=dev)
    log_probs_buf = torch.zeros(steps, n, device=dev)
    rewards_buf = torch.zeros(steps, n, device=dev)
    dones_buf = torch.zeros(steps, n, device=dev)
    values_buf = torch.zeros(steps, n, device=dev)
    is_floor_buf = torch.zeros(steps, n, device=dev)
    ref_act_buf = torch.zeros(steps, n, ACTION_DIM, device=dev)

    ckpt_dir = out_dir / "checkpoints"
    checkpoint_min = float(os.environ.get("AR_CHECKPOINT_MIN", "10"))
    next_ckpt = 1
    start = time.perf_counter()
    iteration = 0

    ep_sc: list[Tensor] = []
    ep_succ: list[Tensor] = []
    ep_mid: list[Tensor] = []
    ep_rec: list[Tensor] = []
    ep_false: list[Tensor] = []
    ep_fail: list[Tensor] = []

    while time.perf_counter() - start < budget_s:
        iteration += 1
        frac = min(1.0, (time.perf_counter() - start) / max(budget_s, 1.0))

        # Full-run cosine critic LR + late-stage cosine precision polishing (proven in afcae951).
        cos_full = 0.5 * (1.0 + math.cos(math.pi * frac))
        cur_critic_lr = config.critic_final_lr + (config.lr - config.critic_final_lr) * cos_full
        for pg in critic_opt.param_groups:
            pg["lr"] = cur_critic_lr

        if frac <= config.polish_start:
            cur_desired_kl = config.desired_kl
            cur_lr_floor = config.lr_floor
            cur_max_lr = config.max_actor_lr
            cur_ent_coef = config.ent_coef
        else:
            p = (frac - config.polish_start) / max(1e-6, 1.0 - config.polish_start)
            cp = 0.5 * (1.0 + math.cos(math.pi * p))
            cur_desired_kl = config.polish_final_kl + (config.desired_kl - config.polish_final_kl) * cp
            cur_lr_floor = config.polish_final_lr_floor + (config.lr_floor - config.polish_final_lr_floor) * cp
            cur_max_lr = config.polish_final_max_lr + (config.max_actor_lr - config.polish_final_max_lr) * cp
            cur_ent_coef = config.ent_coef * cp

        with torch.no_grad():
            for t in range(steps):
                aug = augment_obs(obs)
                model.norm.update(aug)
                model.critic_norm.update(critic_obs)
                st = critic_obs[:, cr_task.POLICY_DIM : cr_task.POLICY_DIM + PRIVILEGED_STATE]
                model.state_norm.update(st)
                sh_id = obs[:, 36:41].argmax(dim=-1)
                sc_id = critic_obs[:, -NUM_SCENARIOS:].argmax(dim=-1)
                head_id = sc_id * NUM_SHAPES + sh_id
                harmless_t = (sc_id == cr_task.WOBBLE) | (sc_id == cr_task.STILL)
                gamma_t = torch.where(harmless_t, config.harmless_gamma, config.gamma)

                dist = model.dist_from_aug(aug)
                action = dist.sample()
                aug_obs_buf[t] = aug
                critic_obs_buf[t] = critic_obs
                head_ids_buf[t] = head_id
                gammas_buf[t] = gamma_t
                states_buf[t] = model.state_norm(st)
                actions_buf[t] = action
                log_probs_buf[t] = dist.log_prob(action).sum(-1)
                values_buf[t] = model.value(critic_obs, head_id)
                # Anchor floor-recovery only on geometries inside afcae951's original training distribution
                # (tall cylinder/box/bottle); let watertight cups/mugs and new short+wide / short+thin variants adapt freely.
                b_idx = env.task.body_idx
                hz_t = env.task.half_extents[:, 2]
                r_t = env.task.half_extents[:, :2].amax(dim=-1)
                orig_geom = (
                    ((b_idx == 0) & (hz_t >= 0.050) & (r_t <= 0.0165))
                    | ((b_idx == 1) & (hz_t >= 0.050) & (r_t <= 0.0165))
                    | (b_idx == 8)
                )
                is_floor_buf[t] = (env.task.ever_fell_flat & orig_geom).float()
                if ref_model is not None:
                    ref_act_buf[t] = ref_model.actor(ref_model.norm(aug))

                res = env.step(action.clamp(-1, 1))
                rew = res.reward
                timeout_boot = res.truncated & ~res.terminated
                if "episode" in res.info:
                    ep = res.info["episode"]
                    ep_sc.append(ep["scenario"].detach().cpu())
                    ep_succ.append(ep["success"].detach().cpu())
                    ep_mid.append(ep["caught_midair"].detach().cpu())
                    ep_rec.append(ep["recovered_floor"].detach().cpu())
                    ep_false.append(ep["false_intervention"].detach().cpu())
                    ep_fail.append(ep["sim_failed"].detach().cpu())
                    if bool(timeout_boot.any()):
                        ended_ids = (res.terminated | res.truncated).nonzero().squeeze(-1)
                        failed_at_t = torch.zeros(n, dtype=torch.bool, device=dev)
                        failed_at_t[ended_ids] = ep["sim_failed"].to(dev) > 0.5
                        timeout_boot = timeout_boot & ~failed_at_t
                if bool(timeout_boot.any()):
                    rew = rew + torch.where(timeout_boot, gamma_t * values_buf[t], torch.zeros_like(rew))
                rewards_buf[t] = rew
                dones_buf[t] = (res.terminated | res.truncated).float()
                obs, critic_obs = res.obs["policy"], res.obs["critic"]

            last_sh = obs[:, 36:41].argmax(dim=-1)
            last_sc = critic_obs[:, -NUM_SCENARIOS:].argmax(dim=-1)
            last_v = model.value(critic_obs, last_sc * NUM_SHAPES + last_sh)

            advantages = torch.zeros_like(rewards_buf)
            gae = torch.zeros(n, device=dev)
            for t in reversed(range(steps)):
                nv = last_v if t == steps - 1 else values_buf[t + 1]
                nt = 1.0 - dones_buf[t]
                delta = rewards_buf[t] + gammas_buf[t] * nv * nt - values_buf[t]
                gae = delta + gammas_buf[t] * config.gae_lambda * nt * gae
                advantages[t] = gae
            returns = advantages + values_buf

            h = config.aux_horizon
            fut_states = torch.zeros_like(states_buf)
            fut_valid = torch.zeros(steps, n, device=dev)
            if steps > h:
                alive = torch.ones(steps - h, n, device=dev)
                for k in range(h):
                    alive = alive * (1.0 - dones_buf[k : steps - h + k])
                fut_states[: steps - h] = states_buf[h:]
                fut_valid[: steps - h] = alive

            flat_norm_obs = model.norm(aug_obs_buf.reshape(-1, AUG_DIM))
            flat_norm_c = model.critic_norm(critic_obs_buf.reshape(-1, critic_dim))

        flat_head = head_ids_buf.reshape(-1)
        flat_act = actions_buf.reshape(-1, ACTION_DIM)
        flat_lp = log_probs_buf.reshape(-1)
        flat_adv = advantages.reshape(-1)
        flat_adv = (flat_adv - flat_adv.mean()) / (flat_adv.std() + 1e-8)
        flat_ret = returns.reshape(-1)
        flat_val = values_buf.reshape(-1)
        flat_st = states_buf.reshape(-1, PRIVILEGED_STATE)
        flat_fut = fut_states.reshape(-1, PRIVILEGED_STATE)
        flat_fv = fut_valid.reshape(-1)
        flat_floor = is_floor_buf.reshape(-1)
        flat_ref_act = ref_act_buf.reshape(-1, ACTION_DIM)

        batch_n = steps * n
        mb_size = batch_n // config.minibatches
        warming = warm_start is not None and iteration <= config.critic_warmup_iters
        anchor_w = (
            config.floor_anchor_coef * max(0.0, 1.0 - frac / max(config.floor_anchor_fade, 1e-6))
            if ref_model is not None and config.floor_anchor_coef > 0.0
            else 0.0
        )
        kl_acc = 0.0
        kl_cnt = 0

        for _ in range(config.epochs):
            perm = torch.randperm(batch_n, device=dev)
            for idx in perm.split(mb_size):
                v_pred = model.value_from_norm(flat_norm_c[idx], flat_head[idx])
                v_clip = flat_val[idx] + (v_pred - flat_val[idx]).clamp(-config.clip, config.clip)
                v_loss = 0.5 * torch.maximum((v_pred - flat_ret[idx]).pow(2), (v_clip - flat_ret[idx]).pow(2)).mean()
                critic_opt.zero_grad()
                (config.value_coef * v_loss).backward()
                nn.utils.clip_grad_norm_(critic_params, config.max_grad_norm)
                critic_opt.step()

                if warming:
                    continue

                dist, aux = model.dist_and_aux_from_norm(flat_norm_obs[idx])
                new_lp = dist.log_prob(flat_act[idx]).sum(-1)
                log_r = new_lp - flat_lp[idx]
                ratio = log_r.exp()
                with torch.no_grad():
                    kl = ((ratio - 1.0) - log_r).mean().item()
                kl_acc += kl
                kl_cnt += 1

                surr1 = flat_adv[idx] * ratio
                surr2 = flat_adv[idx] * ratio.clamp(1.0 - config.clip, 1.0 + config.clip)
                pi_loss = -torch.minimum(surr1, surr2).mean()
                ent = dist.entropy().sum(-1).mean()
                cur_aux = (aux[:, :PRIVILEGED_STATE] - flat_st[idx]).pow(2).mean()
                f_err = (aux[:, PRIVILEGED_STATE:] - flat_fut[idx]).pow(2).mean(-1)
                fut_aux = (f_err * flat_fv[idx]).sum() / flat_fv[idx].sum().clamp(min=1.0)
                loss = pi_loss - cur_ent_coef * ent + config.aux_coef * (cur_aux + fut_aux)
                if anchor_w > 0.0:
                    fl = flat_floor[idx]
                    anchor_mse = ((dist.loc - flat_ref_act[idx]).pow(2).mean(-1) * fl).sum() / fl.sum().clamp(min=1.0)
                    loss = loss + anchor_w * anchor_mse

                actor_opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(actor_params, config.max_grad_norm)
                actor_opt.step()

        mean_kl = kl_acc / max(kl_cnt, 1)
        if not warming and kl_cnt > 0:
            if mean_kl > 1.5 * cur_desired_kl:
                actor_lr = max(cur_lr_floor, actor_lr / 1.2)
            elif mean_kl < 0.75 * cur_desired_kl:
                actor_lr = min(cur_max_lr, actor_lr * 1.2)
            actor_lr = min(max(actor_lr, cur_lr_floor), cur_max_lr)
            for pg in actor_opt.param_groups:
                pg["lr"] = actor_lr

        elapsed = time.perf_counter() - start
        if checkpoint_min > 0 and elapsed >= next_ckpt * checkpoint_min * 60:
            tag = f"policy_t{round(next_ckpt * checkpoint_min):03d}.pt"
            save_checkpoint(ckpt_dir / tag, model, obs_dim, critic_dim, config)
            next_ckpt += 1

        if iteration % 20 == 0 or iteration == 1:
            if ep_sc:
                sc_all = torch.cat(ep_sc).long()
                su_all = torch.cat(ep_succ)
                mi_all = torch.cat(ep_mid)
                re_all = torch.cat(ep_rec)
                fa_all = torch.cat(ep_false)
                fl_all = torch.cat(ep_fail)
                tip_m = sc_all == cr_task.TIP
                wob_m = sc_all == cr_task.WOBBLE
                stl_m = sc_all == cr_task.STILL
                fal_m = sc_all == cr_task.FALLEN
                tip_s = su_all[tip_m].mean().item() if bool(tip_m.any()) else float("nan")
                mid_s = mi_all[tip_m].mean().item() if bool(tip_m.any()) else float("nan")
                rec_s = re_all[tip_m].mean().item() if bool(tip_m.any()) else float("nan")
                wob_s = su_all[wob_m].mean().item() if bool(wob_m.any()) else float("nan")
                stl_s = su_all[stl_m].mean().item() if bool(stl_m.any()) else float("nan")
                fal_s = su_all[fal_m].mean().item() if bool(fal_m.any()) else float("nan")
                false_r = fa_all[wob_m | stl_m].mean().item() if bool((wob_m | stl_m).any()) else float("nan")
                fail_r = fl_all.mean().item()
                ep_sc.clear()
                ep_succ.clear()
                ep_mid.clear()
                ep_rec.clear()
                ep_false.clear()
                ep_fail.clear()
            else:
                tip_s = mid_s = rec_s = wob_s = stl_s = fal_s = false_r = fail_r = float("nan")
            with torch.no_grad():
                std_q = torch.quantile(
                    model.dist_from_aug(aug_obs_buf[-1]).scale.reshape(-1), torch.tensor([0.1, 0.5, 0.9], device=dev)
                )
            print(
                f"iter {iteration:4d} min {elapsed / 60:5.1f} steps {iteration * batch_n:,} "
                f"tip {tip_s:.3f} (mid {mid_s:.3f} rec {rec_s:.3f}) wob {wob_s:.3f} stl {stl_s:.3f} "
                f"fal {fal_s:.3f} false {false_r:.3f} kl {mean_kl:.4f} lr {actor_lr:.2e} "
                f"std {std_q[0]:.3f}/{std_q[1]:.3f}/{std_q[2]:.3f} fail {fail_r:.4f}",
                flush=True,
            )

    save_checkpoint(out_dir / "policy.pt", model, obs_dim, critic_dim, config)
    env.close()
    print(f"finished {iteration} iterations in {(time.perf_counter() - start) / 60:.1f} min", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=int(os.environ.get("AR_SEED", "0")))
    parser.add_argument("--budget-s", type=float, default=float(os.environ.get("AR_TIME_BUDGET", "1800")))
    parser.add_argument("--out-dir", type=Path, default=Path(os.environ.get("AR_OUT_DIR", "artifacts")))
    parser.add_argument("--warm-start", type=Path, default=None)
    args = parser.parse_args()
    warm = args.warm_start
    if warm is None:
        default_warm = HERE / "warm_start.pt"
        if default_warm.is_file():
            warm = default_warm
    train(Config(), budget_s=args.budget_s, seed=args.seed, out_dir=args.out_dir, warm_start=warm)


if __name__ == "__main__":
    main()
