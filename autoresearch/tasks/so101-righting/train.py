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

import math
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import env as task_env
import torch
from torch import Tensor, nn

PRIVILEGED_STATE = 15  # exact [pos(3), vel(3), 0.1*angvel(3), z_axis(3), x_axis(3)] at critic[:, 54:69]
ACTION_DIM = task_env.ACTION_DIM


@dataclass
class Config:
    num_envs: int = 8192
    rollout_steps: int = 32
    epochs: int = 5
    minibatches: int = 4
    gamma: float = 0.99  # 6 s (300-step) multi-stage horizon
    gae_lambda: float = 0.95
    clip: float = 0.2
    lr: float = 1e-3
    desired_kl: float = 0.01
    lr_bounds: tuple[float, float] = (1e-5, 5e-3)
    ent_coef: float = 0.001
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
        self.norm = RunningNorm(obs_dim)
        self.critic_norm = RunningNorm(critic_dim)
        self.actor = mlp(obs_dim, config.actor_hidden, act_dim, out_gain=0.01)
        self.critic = mlp(critic_dim, config.critic_hidden, 1, out_gain=1.0)
        self.log_std = nn.Parameter(torch.full((act_dim,), init_log_std))
        self.aux_head = nn.Sequential(
            nn.Linear(config.actor_hidden[-1], 256), nn.ELU(), nn.Linear(256, 2 * PRIVILEGED_STATE)
        )
        self.state_norm = RunningNorm(PRIVILEGED_STATE)

    def _actor_features(self, obs: Tensor) -> Tensor:
        return self.actor[:-1](self.norm(obs))

    def dist(self, obs: Tensor) -> torch.distributions.Normal:
        mean = self.actor[-1](self._actor_features(obs))
        return torch.distributions.Normal(mean, self.log_std.clamp(-5.0, 1.0).exp())

    def dist_and_aux(self, obs: Tensor) -> tuple[torch.distributions.Normal, Tensor]:
        features = self._actor_features(obs)
        mean = self.actor[-1](features)
        return torch.distributions.Normal(mean, self.log_std.clamp(-5.0, 1.0).exp()), self.aux_head(features)

    def value(self, critic_obs: Tensor) -> Tensor:
        return self.critic(self.critic_norm(critic_obs)).squeeze(-1)

    def deterministic(self, obs: Tensor) -> Tensor:
        return self.actor(self.norm(obs)).clamp(-1.0, 1.0)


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
    model.norm.update(p_obs)
    model.critic_norm.update(c_obs)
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
    env = task_env.make_env(num_envs, seed)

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

    actor_params = [*model.actor.parameters(), model.log_std, *model.aux_head.parameters()]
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

        ep_succ: list[Tensor] = []
        with torch.no_grad():
            for t in range(steps):
                if not config.use_dapg:
                    model.norm.update(obs)
                model.critic_norm.update(critic_obs)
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

                step_res = env.step(action.clamp(-1.0, 1.0))
                obs, critic_obs = step_res.obs["policy"], step_res.obs["critic"]
                rewards[t] = step_res.reward
                dones[t] = (step_res.terminated | step_res.truncated).float()
                if "episode" in step_res.info and "success" in step_res.info["episode"]:
                    ep_succ.append(step_res.info["episode"]["success"].reshape(-1))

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
            succ_val = torch.cat(ep_succ).mean().item() if ep_succ else float("nan")
            mean_kl = kl_sum / max(updates, 1)
            print(
                f"iter {iteration:4d} min {elapsed_min:5.1f} steps {iteration * batch:,} "
                f"train_succ {succ_val:.3f} kl {mean_kl:.4f} actor_lr {actor_opt.param_groups[0]['lr']:.2e} "
                f"bc_w {bc_weight:.2f} std {model.log_std.exp().mean().item():.3f}",
                flush=True,
            )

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
