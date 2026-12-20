"""CPU checks for actor initialization, paired tasks and the two rollout distributions."""

import pytest
import torch
from curriculum import Learner, Schedule, collect_episode, expert, learn, optimizer_for
from elbows_learn.rl import PPOConfig
from intervention import DEVICE, OBS_DIM, TRACK_DIM, Actor, Inputs, make_worlds
from train import BATCHES, strength_at


@pytest.fixture
def worlds():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    env = make_worlds(8)
    try:
        yield env
    finally:
        env.close()
        torch.set_num_threads(previous)


def test_same_plan_and_state_opposite_intent(worlds):
    tracker = expert("tracker")
    learner = Learner(tracker, 0.08).to(DEVICE)
    pairs = []
    for scenario in ("save", "pass"):
        worlds.task.scenario = scenario
        raw = worlds.reset(seed=31)["policy"]
        plan = Inputs(worlds)
        x = plan.observe(0, raw)
        pairs.append(x)
        torch.testing.assert_close(plan.motion[17, :, :6], worlds.task.reference(17))
        torch.testing.assert_close(learner.actor(x).clamp(-1, 1), tracker.act({"policy": x[:, :TRACK_DIM]}))
    torch.testing.assert_close(pairs[0][:, :-1], pairs[1][:, :-1])
    assert (pairs[1][:, -1] - pairs[0][:, -1] == 1).all()
    # Exported actor alone can reproduce the learner's unassisted command.
    standalone = Actor().to(DEVICE)
    standalone.load_state_dict(learner.actor.state_dict())
    torch.testing.assert_close(standalone(x), learner.actor(x))


def test_curriculum_returns_to_start():
    launch = torch.tensor([40, 50])
    selected = torch.tensor([True, False])
    cuts = [Schedule.make("reverse", a, launch, selected).prefix.tolist() for a in (1, 0.25, 0)]
    assert cuts == [[140, 0], [40, 0], [0, 0]]


@pytest.mark.parametrize("method", ["reverse", "residual"])
@pytest.mark.parametrize("focused", [False, True])
def test_fade_to_autonomous_control(method, focused):
    strengths = [strength_at(method, i, focused) for i in range(BATCHES)]
    assert strengths == sorted(strengths, reverse=True)
    assert strengths[27] > 0 and strengths[28:] == [0.0] * 12
    assert all(strength_at("plain", i, focused) == 0 for i in range(BATCHES))
    if not focused:
        assert strengths[0] == 1 and strengths[14] == 0.5
    elif method == "residual":
        assert strengths[0] == 0.82 and strengths[21] == 0.45
    else:
        launch, selected = torch.tensor([42]), torch.tensor([True])
        cuts = [Schedule.make(method, strengths[i], launch, selected).prefix.item() for i in (0, 21, 28)]
        assert cuts == [87, 42, 0]


@pytest.mark.parametrize("method", ["reverse", "residual"])
def test_probability_ratio_and_teacher_exclusion(worlds, method):
    torch.manual_seed(7)
    tracker, catcher = expert("tracker"), expert("catcher")
    model = Learner(tracker, 0.08).to(DEVICE)
    worlds.task.scenario = "save"
    data, valid, _ = collect_episode(worlds, model, tracker, catcher, method, 0.8, 13)
    x = data.observations[valid]
    with torch.no_grad():
        dist = model.dist(x)
        delta = dist.mean - model.actor(x[:, :OBS_DIM])
        torch.testing.assert_close(delta, x[:, OBS_DIM : OBS_DIM + 6], atol=1e-6, rtol=1e-5)
        ratio = (dist.log_prob(data.actions[valid]).sum(-1) - data.log_probs[valid]).exp()
        torch.testing.assert_close(ratio, torch.ones_like(ratio), atol=1e-4, rtol=1e-4)
    if method == "reverse":
        assert not valid.all() and valid[-1].all() and (valid[1:] >= valid[:-1]).all()
        assert not delta.any()
        # Invalid teacher entries must never reach the actor, critic or GAE of a retained step.
        data.actions[~valid] = float("nan")
        data.log_probs[~valid] = float("nan")
        data.rewards[~valid] = float("nan")
    else:
        assert valid.all() and delta.abs().max() > 0.1
    cfg = PPOConfig(epochs=1, minibatches=2, critic_lr=5e-4, critic_max_grad_norm=1.0)
    stats = learn(model, optimizer_for(model, cfg, 1e-7), data, valid, cfg)
    assert torch.isfinite(torch.tensor(stats["pg_loss"]))
    assert not any(p.grad is not None for policy in (tracker, catcher) for p in policy.model.parameters())
