import dataclasses
import json
import math

import torch
from elbows_learn.plots import plot_training
from elbows_learn.rl import MLPPolicy, PPOConfig, train_ppo
from elbows_learn.rl.ppo import ActorCritic
from elbows_learn.rl.ppo_training import Rollout, adapt_learning_rate, collect
from elbows_sim.evaluate import evaluate
from elbows_sim.tasks import Reach
from elbows_sim.tasks.so101_catch_roll import So101CatchRoll

from elbows_sim import TaskEnv, make_sim


def test_ppo_learns_reach(tmp_path):
    torch.manual_seed(0)
    task = Reach()
    env = TaskEnv(task, make_sim("mujoco", task.scene, num_envs=32), seed=0)
    rows = []
    policy = train_ppo(env, PPOConfig(total_steps=150_000), rows.append).policy
    returns = [r["ep_return"] for r in rows if "ep_return" in r]  # rows only have it when episodes finished
    first, best = returns[0], max(returns[-3:])
    assert best > first + 20, (first, best)

    path = tmp_path / "policy.pt"
    policy.save(path, task="reach")
    loaded, _ = MLPPolicy.load(path)
    obs = env.reset(seed=1)
    torch.testing.assert_close(loaded.act(obs), policy.act(obs))
    stats, _ = evaluate(env, loaded, episodes=8)
    assert stats["return"] > first


def small_reach():
    task = Reach()
    return TaskEnv(task, make_sim("mujoco", task.scene, num_envs=8), seed=0)


SMALL = PPOConfig(total_steps=8 * 32 * 40, eval_every=2)


def test_stops_on_a_plateau_and_keeps_the_best():
    rows = []
    scores = iter([0.5, 0.9, 0.7, 0.8, 0.6, 1.0])
    saved = []
    result = train_ppo(
        small_reach(),
        dataclasses.replace(SMALL, patience=3),
        rows.append,
        evaluate=lambda policy: {"success": next(scores), "return": 0.0},
        checkpoint=lambda policy, name: saved.append(name),
    )
    assert result.stop_reason == "plateau"
    assert result.best_eval == {"success": 0.9, "return": 0.0}
    # Evaluations every 2 iterations: 0.5 and 0.9 (best) at 2 and 4, then three without improvement.
    assert result.iterations == 10
    assert saved.count("best") == 2
    assert rows[-1]["stop"] == "plateau"
    for key in ("approx_kl", "clip_frac", "explained_var", "entropy", "epochs"):
        assert key in rows[0], key


def test_learning_rate_adapts_to_the_kl():
    optimizer = torch.optim.Adam([torch.nn.Parameter(torch.zeros(1))], lr=1e-3)
    adapt_learning_rate(optimizer, approx_kl=0.001, desired_kl=0.01)  # well under: faster
    assert math.isclose(optimizer.param_groups[0]["lr"], 1.5e-3)
    adapt_learning_rate(optimizer, approx_kl=0.01, desired_kl=0.01)  # on target: unchanged
    assert math.isclose(optimizer.param_groups[0]["lr"], 1.5e-3)
    for _ in range(40):  # far over: slower, down to the floor
        adapt_learning_rate(optimizer, approx_kl=1.0, desired_kl=0.01)
    assert math.isclose(optimizer.param_groups[0]["lr"], 1e-5)


def test_bounded_actor_rate_leaves_critic_fixed():
    cfg = dataclasses.replace(
        SMALL,
        total_steps=256,
        lr=1e-7,
        critic_lr=2e-5,
        actor_lr_bounds=(5e-8, 2e-7),
        desired_kl=0.01,
        critic_max_grad_norm=0.1,
    )
    rows = []
    train_ppo(small_reach(), cfg, rows.append)
    assert rows[-1]["lr"] == 2e-7
    assert rows[-1]["critic_lr"] == 2e-5
    optimizer = torch.optim.Adam([torch.nn.Parameter(torch.zeros(1))], lr=1e-7)
    for _ in range(4):
        adapt_learning_rate(optimizer, 1.0, 0.01, cfg.actor_lr_bounds)
    assert optimizer.param_groups[0]["lr"] == 5e-8


def test_stops_at_the_time_limit():
    rows = []
    result = train_ppo(small_reach(), dataclasses.replace(SMALL, max_minutes=0.0), rows.append)
    assert result.stop_reason == "time limit"
    assert result.iterations == 1 and rows[-1]["stop"] == "time limit"
    assert "lr" in rows[0] and "minutes" in rows[0]


def test_a_non_finite_loss_stops_training():
    env = small_reach()
    step = env.step

    def nan_rewards(action):
        result = step(action)
        return dataclasses.replace(result, reward=torch.full_like(result.reward, float("nan")))

    env.step = nan_rewards
    rows = []
    result = train_ppo(env, SMALL, rows.append)
    assert result.stop_reason == "non-finite loss"
    assert result.iterations == 1
    assert all(torch.isfinite(p).all() for p in result.policy.model.parameters())


def test_plots_a_run(tmp_path):
    log = tmp_path / "train.jsonl"
    rows = [
        {"iter": 1, "steps": 100, "ep_return": 1.0},
        {"iter": 2, "steps": 200, "ep_return": 2.0, "eval_return": 3.0, "eval_success": 0.5, "eval_best": True},
        {"iter": 3, "steps": 300, "ep_return": 2.5, "stop": "plateau"},
    ]
    log.write_text("\n".join(json.dumps(row) for row in rows))
    out = plot_training(log, tmp_path / "reward.png")
    assert out.stat().st_size > 1000


def test_mirror_augmentation_doubles_the_batch_with_mirror_images():
    torch.manual_seed(0)
    task = So101CatchRoll()
    env = TaskEnv(task, make_sim("mujoco", task.scene, num_envs=4), seed=0)
    cfg = PPOConfig(rollout_steps=3, mirror=True)
    obs_dim, act_dim = env.spec.observations["policy"].shape[0], env.spec.action_dim
    model = ActorCritic(obs_dim, act_dim)
    rollout = Rollout.allocate(3, 4, obs_dim, act_dim, torch.device("cpu"), mirror=True)
    collect(env, model, rollout, env.reset(), cfg)
    assert rollout.mirrored_actions is not None and rollout.mirrored_observations is not None
    torch.testing.assert_close(env.mirror_action(rollout.mirrored_actions), rollout.actions)
    # The normaliser saw both images, so a mirrored observation's shared dimensions match the original's.
    shape = slice(obs_dim - 6, obs_dim - 3)
    torch.testing.assert_close(rollout.mirrored_observations[..., shape], rollout.observations[..., shape])

    rows = []
    train_ppo(env, dataclasses.replace(cfg, total_steps=3 * 4 * 2), rows.append)
    assert all(math.isfinite(r["pg_loss"]) for r in rows if "pg_loss" in r)
    env.close()


def test_motion_imitation_then_ppo(tmp_path):
    from elbows_learn.rl.recipes import RECIPES

    torch.manual_seed(0)
    recipe = RECIPES["so101_tracking_ppo"]
    task = dataclasses.replace(recipe, task_kwargs={"family": "door"}).make_task()
    env = TaskEnv(task, make_sim("mujoco", task.scene, 4, "cpu"))
    try:
        cfg = dataclasses.replace(recipe.ppo, total_steps=32, rollout_steps=8, minibatches=2, imitation_updates=4)
        rows = []
        result = train_ppo(env, cfg, rows.append, checkpoint=lambda policy, name: policy.save(tmp_path / name))
        assert rows[0]["imitation_loss"] > 0
        assert result.iterations == 1 and result.stop_reason == "finished"
        initial, _ = MLPPolicy.load(tmp_path / "imitation")
        result.policy.save(tmp_path / "ppo")
        loaded, _ = MLPPolicy.load(tmp_path / "ppo")
        torch.testing.assert_close(loaded.model.norm.count, initial.model.norm.count)
        torch.testing.assert_close(loaded.model.norm.mean, initial.model.norm.mean)
        obs = env.reset()
        # Inference uses only the plan and state history, without access to teacher labels.
        action = loaded.act({"policy": obs["policy"]})
        torch.testing.assert_close(action, result.policy.act(obs))
        assert action.isfinite().all() and not torch.equal(initial.act(obs), action)
    finally:
        env.close()


def test_plan_token_and_imitation_fade(tmp_path):
    from elbows_learn.rl.recipes import RECIPES

    torch.manual_seed(0)
    recipe = RECIPES["so101_tracking_token_ppo"]
    task = dataclasses.replace(recipe, task_kwargs={**recipe.task_kwargs, "family": "general"}).make_task()
    env = TaskEnv(task, make_sim("mujoco", task.scene, 4, "cpu"))
    try:
        assert task.outcome_only
        cfg = dataclasses.replace(
            recipe.ppo,
            total_steps=4 * 4 * 8,
            rollout_steps=8,
            minibatches=2,
            imitation_updates=2,
            imitation_fade_iterations=2,
            eval_every=1,
        )
        rows = []
        scores = iter([1.0, 0.95, 0.8, 0.7])
        result = train_ppo(
            env,
            cfg,
            rows.append,
            evaluate=lambda _: {"success": next(scores)},
            checkpoint=lambda policy, name: policy.save(tmp_path / name),
        )
        assert [r["imitation_coef"] for r in rows] == [10.0, 5.0, 0.0, 0.0]
        assert ["imitation_loss" in r for r in rows] == [True, True, False, False]
        assert [r["eval_best"] for r in rows] == [False, False, True, False]
        assert result.best_eval == {"success": 0.8}
        policy, _ = MLPPolicy.load(tmp_path / "best")
        obs = env.reset()
        motion, history = obs["policy"][:, : cfg.motion_dim], obs["policy"][:, cfg.motion_dim :]
        token = policy.encode_plan(motion)
        assert token.shape == (4, 64)
        torch.testing.assert_close(policy.act_from_token(token, history), policy.act(obs))
        assert not torch.equal(policy.act_from_token(token.roll(1, 0), history), policy.act(obs))
    finally:
        env.close()
