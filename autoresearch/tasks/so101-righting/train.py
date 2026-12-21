"""Train an SO-101 multi-shape righting policy within `$AR_TIME_BUDGET` seconds and save `$AR_OUT_DIR/policy.pt`.

Baseline on `main`: asymmetric PPO from scratch (based on reactive autoresearch v2's best `0e5b814b` / `1558fffa`:
512-512-256 actor on 54-D delayed/noisy policy obs, 1024-512-256 critic on 78-D privileged obs, actor auxiliary head
regressing current and +0.2 s future exact 15-D object state, TF32, KL-adaptive actor LR).

Setting `Config.use_dapg = True` enables DAPG: collects/loads successful demonstrations via `expert.py` (cached under
`$AR_CACHE_DIR`), pretrains actor + aux head via BC, warms up the critic with actor frozen, then anneals the BC loss
to zero so the final phase of training is pure outcome-driven RL.

Contract with eval.py: write `$AR_OUT_DIR/policy.pt`, define `load_policy(path, device)` returning an object with
`act(observation)` ([n, 54] -> [n, 6] in [-1, 1]) and `reset(env_ids)`, and save learning-curve checkpoints every
`$AR_CHECKPOINT_MIN` minutes under `$AR_OUT_DIR/checkpoints/policy_tMMM.pt`.
"""

from __future__ import annotations

import dataclasses
import math
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import env as task_env
import torch
from elbows_sim.tasks.pose import GRIPPER_FRAME
from torch import Tensor, nn

from elbows_sim import TaskEnv, make_sim

PRIVILEGED_STATE = 15  # exact [pos(3), vel(3), 0.1*angvel(3), z_axis(3), x_axis(3)] at critic[:, 54:69]
ACTION_DIM = task_env.ACTION_DIM
NUM_SHAPES = len(task_env.RIGHT_SHAPES)
EXTRA_FEAT_DIM = 30
SHOULDER_PIVOT_X = 0.0388353


def to_env_action(u: Tensor) -> Tensor:
    """Map latent action u in [-1, 1]^6 to env action, remapping joint 5 onto the usable 0-58 mm jaw range."""
    u = u.clamp(-1.0, 1.0)
    act = u.clone()
    act[..., 5] = 0.57 * u[..., 5] - 0.43
    return act


def shape_weights_for_progress(progress: float) -> dict[str, float]:
    """Hard-Shapes-First curriculum: 94% solid shafts (cyl/box/bot) for 0-35%, ramping to uniform 20% by 45%."""
    early = {"cylinder": 0.30, "box": 0.30, "bottle": 0.34, "cup": 0.03, "mug": 0.03}
    uniform = {s: 0.20 for s in task_env.RIGHT_SHAPES}
    if progress <= 0.35:
        return early
    if progress >= 0.45:
        return uniform
    alpha = (progress - 0.35) / 0.10
    return {s: early[s] * (1.0 - alpha) + uniform[s] * alpha for s in task_env.RIGHT_SHAPES}


def _geom_features(
    gripper: Tensor,
    pos: Tensor,
    vel: Tensor,
    angvel_scaled: Tensor,
    z_axis: Tensor,
    x_axis: Tensor,
    shape_oh: Tensor,
    hz: Tensor,
    jvel_scaled: Tensor,
) -> Tensor:
    """30 robot-centric radial-frame, keypoint-offset, and task-stage features from state tensors."""
    rel_obj_x = pos[:, 0] - SHOULDER_PIVOT_X
    rel_obj_y = pos[:, 1]
    r_obj = torch.hypot(rel_obj_x, rel_obj_y).clamp(min=1e-4)
    er_x, er_y = rel_obj_x / r_obj, rel_obj_y / r_obj
    et_x, et_y = -er_y, er_x

    rel_grip_x = gripper[:, 0] - SHOULDER_PIVOT_X
    rel_grip_y = gripper[:, 1]
    r_grip = torch.hypot(rel_grip_x, rel_grip_y).clamp(min=1e-4)
    d_bearing = torch.atan2(rel_obj_y, rel_obj_x) - torch.atan2(rel_grip_y, rel_grip_x)

    dp = pos - gripper
    dp_r = dp[:, 0] * er_x + dp[:, 1] * er_y
    dp_t = dp[:, 0] * et_x + dp[:, 1] * et_y
    z_r = z_axis[:, 0] * er_x + z_axis[:, 1] * er_y
    z_t = z_axis[:, 0] * et_x + z_axis[:, 1] * et_y
    x_r = x_axis[:, 0] * er_x + x_axis[:, 1] * er_y
    x_t = x_axis[:, 0] * et_x + x_axis[:, 1] * et_y

    top_pt = pos + hz[:, None] * z_axis
    base_pt = pos - hz[:, None] * z_axis
    grasp_frac = 0.30 + 0.40 * shape_oh[:, 2] + 0.20 * shape_oh[:, 4]
    grasp_diff = (pos + (grasp_frac * hz)[:, None] * z_axis) - gripper
    handle_gap = (pos + 0.043 * x_axis - gripper).norm(dim=-1, keepdim=True)

    return torch.cat(
        [
            r_obj[:, None],
            r_grip[:, None],
            (r_obj - r_grip)[:, None],
            d_bearing[:, None],
            dp_r[:, None],
            dp_t[:, None],
            dp[:, 2:3],
            z_r[:, None],
            z_t[:, None],
            x_r[:, None],
            x_t[:, None],
            top_pt - gripper,
            base_pt - gripper,
            grasp_diff,
            handle_gap,
            base_pt[:, 2:3],
            top_pt[:, 2:3],
            pos[:, 2:3] - hz[:, None],
            dp.norm(dim=-1, keepdim=True),
            grasp_diff.norm(dim=-1, keepdim=True),
            (10.0 * jvel_scaled).norm(dim=-1, keepdim=True),
            vel.norm(dim=-1, keepdim=True),
            (10.0 * angvel_scaled).norm(dim=-1, keepdim=True),
            (1.0 - z_axis[:, 2:3]).clamp(min=0.0),
        ],
        dim=-1,
    )


def featurize_policy(obs: Tensor) -> Tensor:
    extra = _geom_features(
        gripper=obs[:, 18:21],
        pos=obs[:, 21:24],
        vel=obs[:, 24:27],
        angvel_scaled=obs[:, 27:30],
        z_axis=obs[:, 30:33],
        x_axis=obs[:, 33:36],
        shape_oh=obs[:, 36:41],
        hz=0.1 * obs[:, 43],
        jvel_scaled=obs[:, 6:12],
    )
    return torch.cat([obs, extra], dim=-1)


def featurize_critic(critic_obs: Tensor) -> Tensor:
    extra = _geom_features(
        gripper=critic_obs[:, 18:21],
        pos=critic_obs[:, 54:57],
        vel=critic_obs[:, 57:60],
        angvel_scaled=critic_obs[:, 60:63],
        z_axis=critic_obs[:, 63:66],
        x_axis=critic_obs[:, 66:69],
        shape_oh=critic_obs[:, 73:78],
        hz=0.1 * critic_obs[:, 71],
        jvel_scaled=critic_obs[:, 6:12],
    )
    return torch.cat([critic_obs, extra], dim=-1)


class ShapedRightingTask(task_env.RightingTask):
    """Training-only reward shaping: fixes vanishing stillness gate, zero-slope tilt at 0, and mid-episode table fear."""

    def bind(self, num_envs: int, device: torch.device) -> None:
        super().bind(num_envs, device)
        self.max_up = torch.zeros(num_envs, device=device)

    def reset(self, sim, env_ids: Tensor, rng: torch.Generator) -> None:
        super().reset(sim, env_ids, rng)
        self.max_up[env_ids] = 0.0

    def reward(self, sim, action: Tensor) -> Tensor:
        rc = self.reward_config
        out = self._outcome(sim)
        pos, z_axis, tilt_cos = out["pos"], out["z_axis"], out["tilt_cos"]
        speed, ang_speed, on_table = out["speed"], out["ang_speed"], out["on_table"]
        self.touched |= out["touching_object"]
        up = tilt_cos.clamp(min=0.0)
        down = (-tilt_cos).clamp(min=0.0)
        self.max_up = torch.maximum(self.max_up, up)

        hz = self.half_extents[:, 2]
        r_rest = self.half_extents[:, 0]
        gripper = sim.frame_pos(GRIPPER_FRAME)
        is_shaft = (self.shape == task_env.CYLINDER) | (self.shape == task_env.BOX) | (self.shape == task_env.BOTTLE)
        # Exact jaw midpoint for solid shafts so reaching straddles instead of knocking/rolling; cup/mug keep exact proven reward.
        x_g = sim.frame_rot(GRIPPER_FRAME)[:, :, 0]
        jaw_gap = ((12.1 + 50.8 * sim.joint_pos()[:, 5]) / 1000.0).clamp(min=0.0)
        pinch_pos = gripper - (0.5 * jaw_gap)[:, None] * x_g
        reach_origin = torch.where(is_shaft[:, None], pinch_pos, gripper)

        along_frac = torch.full_like(hz, 0.30)
        along_frac = torch.where(
            (self.shape == task_env.CYLINDER) | (self.shape == task_env.BOX),
            torch.full_like(hz, 0.25),
            along_frac,
        )
        along_frac = torch.where(self.shape == task_env.BOTTLE, torch.full_like(hz, 0.45), along_frac)
        along_frac = torch.where(self.shape == task_env.CUP, torch.full_like(hz, 0.70), along_frac)
        grasp_point = pos + (along_frac * hz)[:, None] * z_axis
        gap = (grasp_point - reach_origin).norm(dim=-1)

        standing_free = on_table & out["upright"] & out["base_on_table"] & ~out["any_contact"]
        arm_speed = sim.joint_vel().norm(dim=-1)
        still_lim = rc.still_arm_speed or 0.2
        exact_success = standing_free & out["at_rest"] & (arm_speed < still_lim)

        not_free = (~standing_free).float()
        not_placed_up = (~(out["upright"] & out["base_on_table"])).float()
        reach = (0.05 * torch.exp(-gap / 0.12) + 0.05 * torch.exp(-gap / 0.03)) * not_free

        # Shaft-only vertical lift shaping (zero table-grinding bonus): rewards lifting +z tip & lifting object off table.
        top_z = pos[:, 2] + hz * z_axis[:, 2]
        top_lift = ((top_z - r_rest) / (2.0 * hz - r_rest).clamp(min=0.05)).clamp(0.0, 1.0)
        air_lift = ((pos[:, 2] - r_rest - 0.004) / 0.06).clamp(0.0, 1.0)
        shaft_lift = (
            is_shaft.float()
            * not_free
            * (
                0.25 * top_lift * on_table.float()
                + 0.40 * air_lift * out["touching_object"].float() * (tilt_cos > -0.15).float() * not_placed_up
            )
        )

        lifted = (pos[:, 2] / hz.clamp(min=0.02)).clamp(0.0, 1.0)
        orient = ((0.20 * up + 0.30 * (up**2)) * (0.30 + 0.70 * lifted) - 0.05 * down) * on_table.float()

        base_close = torch.exp(-(pos[:, 2] - hz).abs() / 0.025)
        placed = 0.50 * (up**4) * base_close * on_table.float()

        free_f = standing_free.float()
        vert_precision = 0.30 * torch.exp(-(1.0 - tilt_cos).clamp(min=0.0) / 0.005) * free_f
        obj_rest = torch.exp(-speed / 0.06) * torch.exp(-ang_speed / 0.30)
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
            + shaft_lift
            + orient
            + placed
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
        m["max_up"] = self.max_up.clone()
        return m


def make_train_env(num_envs: int, seed: int) -> TaskEnv:
    task = ShapedRightingTask(**task_env.TASK_KWARGS)
    backend = "mjwarp" if torch.cuda.is_available() else "mujoco"
    dev = torch.device("cpu") if backend == "mujoco" else task_env.device()
    return TaskEnv(task, make_sim(backend, task.scene, num_envs, dev), seed=seed)


@dataclass
class Config:
    num_envs: int = 8192
    rollout_steps: int = 32
    epochs: int = 4
    minibatches: int = 8
    gamma: float = 0.99  # 6 s (300-step) multi-stage horizon
    gae_lambda: float = 0.95
    clip: float = 0.2
    lr: float = 1e-3
    desired_kl: float = 0.015
    lr_bounds: tuple[float, float] = (1e-5, 5e-3)
    ent_coef: float = 0.0002
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    actor_hidden: tuple[int, ...] = (512, 512, 256)
    critic_hidden: tuple[int, ...] = (1024, 512, 256)
    init_log_std: float = -1.0
    aux_coef: float = 0.1
    aux_horizon: int = 10
    # DAPG options (toggle `use_dapg = True` on the dapg lane):
    use_dapg: bool = False
    demo_episodes: int = 128
    bc_steps: int = 1500
    bc_batch_size: int = 2048
    bc_lr: float = 3e-4
    dapg_init_log_std: float = -2.1
    dapg_desired_kl: float = 0.005
    dapg_max_actor_lr: float = 3e-4
    critic_warmup_iters: int = 15
    dapg_bc_coef: float = 2.0
    dapg_fade_fraction: float = 0.60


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
        p_dim = obs_dim + EXTRA_FEAT_DIM
        c_dim = critic_dim + EXTRA_FEAT_DIM
        self.norm = RunningNorm(p_dim)
        self.critic_norm = RunningNorm(c_dim)
        self.actor = mlp(p_dim, config.actor_hidden, act_dim, out_gain=0.01)
        self.critic = mlp(c_dim, config.critic_hidden, NUM_SHAPES, out_gain=1.0)
        self.log_std_head = nn.Linear(config.actor_hidden[-1], act_dim)
        nn.init.orthogonal_(self.log_std_head.weight, gain=0.01)
        nn.init.constant_(self.log_std_head.bias, init_log_std)
        self.aux_head = nn.Sequential(
            nn.Linear(config.actor_hidden[-1], 256), nn.ELU(), nn.Linear(256, 2 * PRIVILEGED_STATE)
        )
        self.state_norm = RunningNorm(PRIVILEGED_STATE)

    def _actor_features(self, obs: Tensor) -> Tensor:
        return self.actor[:-1](self.norm(featurize_policy(obs)))

    def _std(self, features: Tensor) -> Tensor:
        return self.log_std_head(features).clamp(-4.5, -0.8).exp()

    def dist(self, obs: Tensor) -> torch.distributions.Normal:
        features = self._actor_features(obs)
        return torch.distributions.Normal(self.actor[-1](features), self._std(features))

    def dist_and_aux(self, obs: Tensor) -> tuple[torch.distributions.Normal, Tensor]:
        features = self._actor_features(obs)
        return torch.distributions.Normal(self.actor[-1](features), self._std(features)), self.aux_head(features)

    def value(self, critic_obs: Tensor) -> Tensor:
        shape_id = critic_obs[:, -NUM_SHAPES:].argmax(dim=-1, keepdim=True)
        return self.critic(self.critic_norm(featurize_critic(critic_obs))).gather(-1, shape_id).squeeze(-1)

    def deterministic(self, obs: Tensor) -> Tensor:
        return to_env_action(self.actor(self.norm(featurize_policy(obs))))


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


def pretrain_bc(model: ActorCritic, demos: dict[str, Tensor], config: Config, dev: torch.device) -> float:
    p_obs = demos["policy_obs"].to(dev)
    c_obs = demos["critic_obs"].to(dev)
    acts = demos["actions"].to(dev)
    ep_steps = int(demos["steps_per_episode"])
    n_total = p_obs.shape[0]
    n_eps = n_total // ep_steps

    states = c_obs[:, task_env.POLICY_DIM : task_env.POLICY_DIM + PRIVILEGED_STATE]
    model.norm.update(featurize_policy(p_obs))
    model.critic_norm.update(featurize_critic(c_obs))
    model.state_norm.update(states)
    norm_states = model.state_norm(states)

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
    last_mse = 0.0
    for step in range(1, config.bc_steps + 1):
        idx = torch.randint(0, n_total, (config.bc_batch_size,), device=dev)
        dist, aux = model.dist_and_aux(p_obs[idx])
        mse = (dist.loc - acts[idx]).pow(2).mean()
        cur_aux = (aux[:, :PRIVILEGED_STATE] - norm_states[idx]).pow(2).mean()
        fut_err = (aux[:, PRIVILEGED_STATE:] - fut_states_flat[idx]).pow(2).mean(-1)
        fut_aux = (fut_err * fut_valid_flat[idx]).sum() / fut_valid_flat[idx].sum().clamp(min=1.0)
        loss = mse + config.aux_coef * (cur_aux + fut_aux)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(params, config.max_grad_norm)
        opt.step()
        last_mse = float(mse.item())
        if step % 500 == 0 or step == config.bc_steps:
            print(f"[BC] step {step}/{config.bc_steps} action_mse={last_mse:.5f}", flush=True)
    return last_mse


def train(config: Config, *, budget_s: float, seed: int, out_dir: Path, cache_dir: Path) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    dev = task_env.device()
    num_envs = config.num_envs if torch.cuda.is_available() else min(config.num_envs, 64)
    env = make_train_env(num_envs, seed)
    env.task.righting = dataclasses.replace(env.task.righting, shape_weights=shape_weights_for_progress(0.0))

    obs_dict = env.reset(seed=seed)
    obs, critic_obs = obs_dict["policy"], obs_dict["critic"]
    obs_dim, critic_dim = obs.shape[-1], critic_obs.shape[-1]

    init_std = config.dapg_init_log_std if config.use_dapg else config.init_log_std
    model = ActorCritic(obs_dim, critic_dim, ACTION_DIM, config, init_std).to(dev)

    demo_p_obs = demo_acts = None
    if config.use_dapg:
        import expert

        demos = expert.get_or_collect_demos(cache_dir, target_episodes=config.demo_episodes, seed=100 + seed)
        print(f"loaded {demos['episodes']} demo episodes ({demos['actions'].shape[0]:,} transitions)", flush=True)
        pretrain_bc(model, demos, config, dev)
        demo_p_obs = demos["policy_obs"].to(dev)
        demo_acts = demos["actions"].to(dev)

    actor_params = [*model.actor.parameters(), *model.log_std_head.parameters(), *model.aux_head.parameters()]
    critic_params = list(model.critic.parameters())
    actor_lr = min(config.lr, config.dapg_max_actor_lr) if config.use_dapg else config.lr
    actor_opt = torch.optim.Adam(actor_params, lr=actor_lr, eps=1e-5)
    critic_opt = torch.optim.Adam(critic_params, lr=config.lr, eps=1e-5)

    n, steps = num_envs, config.rollout_steps
    observations = torch.zeros(steps, n, obs_dim, device=dev)
    critic_observations = torch.zeros(steps, n, critic_dim, device=dev)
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
    ep_up: list[Tensor] = []
    ep_shape: list[Tensor] = []

    while time.perf_counter() - start < budget_s:
        iteration += 1
        elapsed = time.perf_counter() - start
        progress = min(1.0, elapsed / max(budget_s, 1.0))
        env.task.righting = dataclasses.replace(env.task.righting, shape_weights=shape_weights_for_progress(progress))
        in_critic_warmup = config.use_dapg and (iteration <= config.critic_warmup_iters)
        if config.use_dapg and not in_critic_warmup:
            fade = max(0.0, 1.0 - progress / max(config.dapg_fade_fraction, 1e-6))
            bc_weight = config.dapg_bc_coef * fade
        else:
            bc_weight = 0.0

        with torch.no_grad():
            for t in range(steps):
                if not config.use_dapg:
                    model.norm.update(featurize_policy(obs))
                model.critic_norm.update(featurize_critic(critic_obs))
                raw_state = critic_obs[:, obs_dim : obs_dim + PRIVILEGED_STATE]
                model.state_norm.update(raw_state)
                states[t] = model.state_norm(raw_state)
                observations[t] = obs
                critic_observations[t] = critic_obs
                dist = model.dist(obs)
                action = dist.sample()
                actions[t] = action
                log_probs[t] = dist.log_prob(action).sum(-1)
                values[t] = model.value(critic_obs)

                step_res = env.step(to_env_action(action))
                obs, critic_obs = step_res.obs["policy"], step_res.obs["critic"]
                done_mask = step_res.terminated | step_res.truncated
                timeout = step_res.truncated & ~step_res.terminated
                if "episode" in step_res.info:
                    ep = step_res.info["episode"]
                    if "sim_failed" in ep and timeout.any():
                        done_ids = done_mask.nonzero().squeeze(-1)
                        sf = ep["sim_failed"].reshape(-1) > 0.5
                        if sf.any():
                            timeout[done_ids[sf]] = False
                    if "success" in ep:
                        ep_succ.append(ep["success"].reshape(-1))
                        ep_free.append(ep["standing_free"].reshape(-1))
                        ep_up.append(ep["max_up"].reshape(-1))
                        ep_shape.append(ep["shape"].reshape(-1).long())
                # Zero-overhead timeout bootstrapping keeps stationary value targets at step 300.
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
        flat = (
            states.reshape(batch, -1),
            future_states.reshape(batch, -1),
            future_valid.reshape(batch),
            observations.reshape(batch, -1),
            critic_observations.reshape(batch, -1),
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
                st_b, fut_b, fut_v_b, obs_b, c_obs_b, act_b, old_lp_b, adv_b, ret_b = (x[idx] for x in flat)

                value_loss = (model.value(c_obs_b) - ret_b).pow(2).mean()
                critic_opt.zero_grad()
                (config.vf_coef * value_loss).backward()
                nn.utils.clip_grad_norm_(critic_params, config.max_grad_norm)
                critic_opt.step()

                if in_critic_warmup:
                    continue

                dist, aux = model.dist_and_aux(obs_b)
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
                    demo_dist = model.dist(demo_p_obs[d_idx])
                    bc_loss = (demo_dist.loc - demo_acts[d_idx]).pow(2).mean()

                actor_loss = policy_loss - config.ent_coef * entropy + config.aux_coef * aux_loss + bc_weight * bc_loss
                if not torch.isfinite(actor_loss):
                    raise FloatingPointError("non-finite actor loss")
                actor_opt.zero_grad()
                actor_loss.backward()
                nn.utils.clip_grad_norm_(actor_params, config.max_grad_norm)
                actor_opt.step()

                with torch.no_grad():
                    kl = ((ratio - 1.0) - log_ratio).mean().item()
                if kl > 2.0 * desired_kl:
                    actor_opt.param_groups[0]["lr"] = max(config.lr_bounds[0], actor_opt.param_groups[0]["lr"] / 1.5)
                elif kl < 0.5 * desired_kl:
                    actor_opt.param_groups[0]["lr"] = min(max_actor_lr, actor_opt.param_groups[0]["lr"] * 1.5)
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
                u_all = torch.cat(ep_up)
                sh_all = torch.cat(ep_shape)
                succ_val = s_all.mean().item()
                free_val = f_all.mean().item()
                per_sh = " ".join(
                    f"{name[:3]}:"
                    f"{(s_all[sh_all == idx].mean().item() if (sh_all == idx).any() else float('nan')):.2f}/"
                    f"{(f_all[sh_all == idx].mean().item() if (sh_all == idx).any() else float('nan')):.2f}/"
                    f"{(u_all[sh_all == idx].mean().item() if (sh_all == idx).any() else float('nan')):.2f}"
                    for idx, name in enumerate(task_env.RIGHT_SHAPES)
                )
            else:
                succ_val = free_val = float("nan")
                per_sh = ""
            with torch.no_grad():
                std_sample = model.dist(obs).scale.mean(-1)
                s10, s50, s90 = torch.quantile(std_sample, torch.tensor([0.1, 0.5, 0.9], device=dev)).tolist()
            mean_kl = kl_sum / max(updates, 1)
            print(
                f"iter {iteration:4d} min {elapsed_min:5.1f} steps {iteration * batch:,} "
                f"train_succ {succ_val:.3f} free {free_val:.3f} [{per_sh}] kl {mean_kl:.4f} "
                f"actor_lr {actor_opt.param_groups[0]['lr']:.2e} std {s10:.3f}/{s50:.3f}/{s90:.3f}",
                flush=True,
            )
            ep_succ.clear()
            ep_free.clear()
            ep_up.clear()
            ep_shape.clear()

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
