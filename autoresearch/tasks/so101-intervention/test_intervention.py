"""CPU checks for actor initialization, paired tasks and the two rollout distributions."""

import curriculum
import pytest
import torch
import train
from curriculum import Learner, Schedule, collect_episode, expert, learn, optimizer_for
from elbows_learn.rl.ppo_training import Rollout
from intervention import DEVICE, OBS_DIM, TRACK_DIM, Actor, Inputs, make_worlds
from probe import Handoff, HandoffSimulationError, replay_handoff
from train import BATCHES, ReverseCurriculum, ppo_config, strength_at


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


def test_competence_requires_new_contacts_and_sustained_saves():
    gate = ReverseCurriculum()
    ids = torch.arange(240)
    # 40 already touched, 100 successful first contacts, 20 more touches, 80 passive successes.
    candidate = Handoff(ids >= 200, (ids < 120) | (ids >= 200), (ids < 100) | (ids >= 120))
    tracker = Handoff(ids >= 200, ids < 80, ids < 80)
    check = gate.assess(candidate, tracker)
    assert (check["eligible"], check["new_contacts"], check["saves"]) == (200, 120, 100)
    assert gate.streak == 1 and gate.ticks == 10
    # Exactly 50% alone cannot advance if the tracker is within 10 points.
    near = Handoff(ids >= 200, ids < 81, ids < 81)
    assert gate.assess(candidate, near)["streak"] == 0
    low = Handoff(ids >= 200, ids < 99, ids < 99)
    assert gate.assess(low, Handoff(ids >= 200, ids < 1, ids < 1))["streak"] == 0
    assert gate.assess(candidate, Handoff(ids >= 100, ids < 1, ids < 1))["streak"] == 0
    for ticks in (10, 8, 6, 4, 2, 0):
        launch = torch.tensor([42, 51])
        prefix = Schedule.make("reverse", gate.strength, launch, torch.tensor([True, False])).prefix
        assert prefix.tolist() == [42 + ticks, 0]
        assert gate.assess(candidate, tracker)["next_ticks"] == ticks
        assert gate.assess(candidate, tracker)["streak"] == 2
    assert gate.ticks is None and gate.strength == 0


def test_handoff_replay_matches_tracker_and_restores_mixed_training(worlds):
    tracker, catcher = expert("tracker"), expert("catcher")
    actor = Learner(tracker, 0.08).to(DEVICE).actor
    baseline = replay_handoff(worlds, tracker, catcher, None, 31, 10)
    candidate = replay_handoff(worlds, tracker, catcher, actor, 31, 10)
    assert worlds.task.scenario == "mixed"
    for key in ("prior", "touched", "success"):
        torch.testing.assert_close(getattr(candidate, key), getattr(baseline, key))


def test_only_intent_differs_at_a_paired_handoff(worlds):
    tracker, catcher = expert("tracker"), expert("catcher")
    actor = Learner(tracker, 0.08).to(DEVICE).actor
    handoffs = []

    def record_handoff(module, args):
        ready = worlds.task.tick == worlds.task.launch + 10
        if ready.any():
            handoffs.append(args[0][ready])

    with actor.register_forward_pre_hook(record_handoff):
        for scenario in ("save", "pass"):
            replay_handoff(worlds, tracker, catcher, actor, 405, 10, scenario=scenario)
    keep, allow = torch.cat(handoffs).chunk(2)
    assert keep.shape == (worlds.num_envs, OBS_DIM)
    torch.testing.assert_close(keep[:, :-1], allow[:, :-1])
    assert (allow[:, -1] - keep[:, -1] == 1).all()


def test_failed_check_clears_streak_and_preserves_handoff(worlds, monkeypatch):
    gate = ReverseCurriculum(streak=1)
    tracker, catcher = expert("tracker"), expert("catcher")
    actor = Learner(tracker, 0.08).to(DEVICE).actor

    def failed_check(*args):
        raise HandoffSimulationError("one invalid world")

    monkeypatch.setattr(train, "replay_handoff", failed_check)
    stats = gate.check(worlds, tracker, catcher, actor, 405)
    assert stats["simulation_failure"] == "one invalid world"
    assert gate.streak == 0 and gate.ticks == 10


def test_rollout_retry_reuses_starts_and_rejects_other_errors(monkeypatch):
    calls = []

    def collect(*args):
        calls.append(args[-1])
        if len(calls) == 2:
            return "full", "mask", {}
        raise RuntimeError("Simulation failure during synchronous rollout")

    monkeypatch.setattr(train, "collect_episode", collect)
    args = (None, None, None, None, "reverse", 0.325, 1080)
    assert train.collect_complete_batch(*args) == ("full", "mask", {"rollout_retries": 1})
    assert calls == [1080, 1080]
    with pytest.raises(RuntimeError, match="Simulation failure"):
        train.collect_complete_batch(*args)
    assert len(calls) == 5

    def other(*args):
        calls.append(args[-1])
        raise RuntimeError("unrelated failure")

    monkeypatch.setattr(train, "collect_episode", other)
    with pytest.raises(RuntimeError, match="unrelated failure"):
        train.collect_complete_batch(*args)
    assert len(calls) == 6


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
    cfg = ppo_config(worlds.task.max_episode_steps)
    cfg.epochs, cfg.minibatches = 1, 2
    stats = learn(model, optimizer_for(model, cfg, 1e-7), data, valid, cfg)
    assert torch.isfinite(torch.tensor(stats["pg_loss"]))
    assert not any(p.grad is not None for policy in (tracker, catcher) for p in policy.model.parameters())


def test_terminal_reward_trains_the_whole_learner_suffix(worlds, monkeypatch):
    horizon = worlds.task.max_episode_steps
    cfg = ppo_config(horizon)
    model = Learner(expert("tracker"), 0.08).to(DEVICE)
    data = Rollout.allocate(horizon, 1, OBS_DIM + curriculum.CONTEXT, 6, DEVICE)
    data.dones[-1] = 1
    data.rewards[-1] = 10
    valid = torch.arange(horizon, device=DEVICE)[:, None] >= 60
    data.rewards[~valid] = float("nan")

    def check_update(model, optimizer, batch, advantages, returns, cfg, imitation_weight):
        distance = torch.arange(len(advantages) - 1, -1, -1, device=DEVICE)
        assert len(advantages) == horizon - 60
        expected = 10 * (cfg.gamma * cfg.gae_lambda) ** distance
        torch.testing.assert_close(advantages, expected)
        torch.testing.assert_close(returns, expected)
        return {"checked": True}

    monkeypatch.setattr(curriculum, "update", check_update)
    assert learn(model, optimizer_for(model, cfg, 1e-7), data, valid, cfg)["checked"]
