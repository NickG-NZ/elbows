"""Matched starts, PPO parity and isolation of the auxiliary demonstration loss."""

from copy import deepcopy

import torch
from curriculum import CONTEXT, Learner, expert, learn, optimizer_for
from demonstrations import CASES, DATA_SEED, PREFIX, imitation_loss, paired_examples
from elbows_learn.rl.ppo_training import Rollout
from intervention import DEVICE, OBS_DIM, make_worlds
from train import BATCHES, demo_weight, learn_with_demos, ppo_config


def test_paired_expert_data():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    env = make_worlds(16)
    try:
        examples, n = paired_examples(env, expert("tracker"), expert("catcher"), DATA_SEED)
        assert env.task.scenario == "mixed"
        assert len(examples) == len(CASES) * 48 * n
        assert examples.isfinite().all() and not examples.requires_grad
        save, allow, abort, still, settle = examples.reshape(len(CASES), 48, n, -1)
        assert not still[..., OBS_DIM - 1].any() and not settle[..., OBS_DIM - 1].any()
        for keep, release in ((save[0], allow[0]), (save[PREFIX], abort[0])):
            torch.testing.assert_close(keep[:, : OBS_DIM - 1], release[:, : OBS_DIM - 1])
            assert not keep[:, OBS_DIM - 1].any() and release[:, OBS_DIM - 1].all()
            assert (keep[:, OBS_DIM:] - release[:, OBS_DIM:]).abs().mean() > 0.05
    finally:
        env.close()
        torch.set_num_threads(previous)


def test_demonstration_update():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        _check_update()
    finally:
        torch.set_num_threads(previous)


def _check_update():
    torch.manual_seed(5)
    cfg = ppo_config(8)
    cfg.minibatches, cfg.epochs = 2, 1
    base = Learner(expert("tracker"), 0.08).to(DEVICE)
    control, guided = deepcopy(base), deepcopy(base)
    data = Rollout.allocate(8, 8, OBS_DIM + CONTEXT, 6, DEVICE)
    data.rewards.normal_()
    data.dones[-1] = 1
    obs = data.observations.flatten(0, 1)
    with torch.no_grad():
        dist = base.dist(obs)
        actions = dist.sample()
        data.actions[:] = actions.view_as(data.actions)
        data.log_probs[:] = dist.log_prob(actions).sum(-1).view_as(data.log_probs)
        data.values[:] = base.value(obs).view_as(data.values)
    valid = torch.ones_like(data.dones, dtype=torch.bool)
    demos = torch.cat((obs[:, :OBS_DIM], torch.ones_like(actions)), dim=-1)

    def opt(m):
        return optimizer_for(m, cfg, 1e-7)

    torch.manual_seed(17)
    learn(base, opt(base), data, valid, cfg)
    for model, name in [(control, "bc_ppo"), (guided, "dapg")]:
        torch.manual_seed(17)
        rng = torch.Generator(device=DEVICE).manual_seed(8)
        learn_with_demos(model, opt(model), data, cfg, demos, demo_weight(name, 0), rng)
        for actual, expected in zip(model.critic.parameters(), base.critic.parameters(), strict=True):
            torch.testing.assert_close(actual, expected)
    for actual, expected in zip(control.parameters(), base.parameters(), strict=True):
        torch.testing.assert_close(actual, expected)
    assert any(not torch.equal(a, b) for a, b in zip(guided.actor.parameters(), base.actor.parameters(), strict=True))
    guided.zero_grad(set_to_none=True)
    imitation_loss(guided.actor, demos, 32, rng).backward()
    assert guided.log_std.grad is None and all(p.grad is None for p in guided.critic.parameters())
    weights = [demo_weight("dapg", i) for i in range(BATCHES)]
    assert weights == sorted(weights, reverse=True) and weights[27] > 0 and weights[28:] == [0.0] * 12
    assert all(demo_weight("bc_ppo", i) == 0 for i in range(BATCHES))
