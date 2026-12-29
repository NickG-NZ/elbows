"""Handoff boundaries, physics telemetry and PPO credit for the shared policy."""

import importlib.util
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from carry import SUBSTEPS, Contacts, ContactSample, world
from carry_ppo import configuration, targets, update
from composition import Pair, scenarios, scene
from composition_policy import STATE_DIM, CompositionActor
from composition_ppo import collect, counts, finish, learner
from composition_warp import contact_labels, decode
from elbows_learn.rl.ppo_training import Rollout
from elbows_sim.tasks.so101_tracking import MOTION_DIM


def test_per_world_credit_starts_at_handoff_and_ends_at_first_drop():
    cfg = replace(configuration(1e-6, 0.003, 0), rollout_steps=5)
    model, optimizer = learner(CompositionActor(), cfg)
    data = Rollout.allocate(5, 4, STATE_DIM, 6, torch.device("cpu"))
    dropped = torch.tensor([SUBSTEPS - 1, 2 * SUBSTEPS + 3, -1, -1])
    goal = torch.ones_like(dropped, dtype=torch.bool)
    finish(
        data,
        {"nominal": goal, "joint": goal, "goal": goal, "unsafe_release": dropped >= 0, "first_unsafe_step": dropped},
    )
    starts = torch.tensor([1, 2, 3, 5])
    keep, adv, returns = targets(model, data, cfg, starts=starts)
    assert keep.nonzero().tolist() == [[2, 1], [3, 2], [4, 2]]
    torch.testing.assert_close(returns, torch.tensor([-2.0, 2.0 * cfg.gae_lambda, 2.0]))
    # No teacher value, action or log probability may enter an update.
    data.values[~keep] = 500
    data.actions[~keep] = float("nan")
    data.log_probs[~keep] = float("nan")
    _, changed, _ = targets(model, data, cfg, starts=starts)
    torch.testing.assert_close(adv, changed)
    none = torch.full_like(starts, 5)
    stats = update(model, optimizer, data, cfg, 0, [], torch.Generator(), starts=none)
    assert stats["samples"] == 0 and not optimizer.state


def test_policy_receives_real_history_and_only_its_samples_enter_ppo():
    torch.manual_seed(43)
    cfg = configuration(1e-6, 0.003, 0)
    model, optimizer = learner(CompositionActor(), cfg)
    pair = Pair("general", "tip", None)
    reference = CompositionActor().eval().requires_grad_(False)
    reference.feedback[-1].bias.fill_(0.01)
    data, metrics = collect(model, pair, 60001, 2, fold=0, handoff=12, reference=reference)
    starts = metrics["policy_start"]
    assert starts.unique().numel() == 2
    expected = scenarios(pair, 2, 60001)[1].tick + 12
    torch.testing.assert_close(starts, expected)
    batch = replace(cfg, rollout_steps=len(data.rewards))
    keep, _, _ = targets(model, data, batch, starts=starts)
    assert torch.equal(keep, torch.arange(len(keep))[:, None] >= starts)
    # The preceding command was the actual frozen actor output, including clipping.
    last = int(starts.argmax())
    handoff = int(starts[last])
    with torch.no_grad():
        previous = reference(data.observations[handoff - 1, last : last + 1]).clamp(-1, 1)
        torch.testing.assert_close(data.observations[handoff, last, MOTION_DIM + 12 : MOTION_DIM + 18], previous[0])
        obs = data.observations[keep]
        logp = model.dist(obs).log_prob(data.actions[keep]).sum(-1)
        torch.testing.assert_close(logp, data.log_probs[keep], atol=0.001, rtol=0)
    data.log_probs[~keep] = float("nan")
    stats = update(model, optimizer, data, batch, 0, [], torch.Generator(), starts=starts)
    assert stats["samples"] == int((len(keep) - starts).sum())
    assert stats["demo_loss"] == 0 and all(p.grad is None for p in reference.parameters())


def test_contact_bitset_matches_cpu_for_each_pair_and_overlapping_support(tmp_path):
    pair = Pair("pick_place", "roll", "box")
    path = tmp_path / "scene.xml"
    scene(pair, scenarios(pair, 1, 1)[2]).write(path)
    sim = world(1, mjcf=path)
    try:
        probe = Contacts(sim)
        labels = contact_labels(probe)
        assert torch.equal(labels, labels.T)
        block, post, table = probe.block, probe.post, probe.table
        left, right = sorted(probe.jaws)
        contacts = [[(source, i)] for source in (block, post) for i in range(len(labels)) if source != i]
        contacts += [[], [(left, block), (block, left)], [(left, block), (right, block), (block, table), (post, left)]]
        data = sim.datas[0]
        flags = []
        expected = []
        for pairs in contacts:
            bits = 0
            for a, b in pairs:
                bits |= int(labels[a, b])
            flags.append(bits)
            sample = SimpleNamespace(
                contact=SimpleNamespace(geom=pairs), ncon=len(pairs), geom_xpos=data.geom_xpos, qvel=data.qvel
            )
            expected.append(probe.read(sample))
        state = np.r_[data.geom_xpos[block], data.qvel[probe.velocity : probe.velocity + 3]]
        actual = decode(torch.tensor(flags), torch.as_tensor(state).expand(len(flags), -1))
        assert set(actual) == set(ContactSample._fields)
        assert torch.equal(torch.stack([actual[k] for k in ContactSample._fields], 1), torch.tensor(expected))
    finally:
        sim.close()


@pytest.mark.skipif(importlib.util.find_spec("mujoco_warp") is None, reason="install the mjwarp extra")
def test_warp_trace_clears_contacts_between_steps():
    sim = world(2, backend="mjwarp", device="cuda" if torch.cuda.is_available() else "cpu")
    try:
        ids = torch.arange(2, device=sim.device)
        trace = sim.trace_substeps(contact_labels(Contacts(sim)), "payload", "block")
        sim.reset(ids)
        sim.set_action(sim.action_of(sim.joint_pos()))
        for i in range(3):
            state = sim.body_state("block")
            state[:, 2] = 0.15
            state[i % 2, 2] = 0.02199
            state[:, 7:] = 0
            sim.set_body_state("block", ids, state)
            sim.step()
            result = decode(trace.events.cpu(), trace.motion.cpu())
            assert result["on_table"].shape == (SUBSTEPS, 2)
            assert result["on_table"][0].tolist() == [i % 2 == 0, i % 2 == 1]
            assert torch.isfinite(trace.motion).all()
            assert trace.motion[-1, 1 - i % 2, 5] < 0
    finally:
        sim.close()


def test_exclude_corrupt_world_from_credit_and_success_counts(monkeypatch):
    pair = Pair("general", "tip", None)
    cfg = configuration(1e-6, 0.003, 0)
    model, _ = learner(CompositionActor(), cfg)

    def run(*args, **kwargs):
        goal = torch.ones(3, dtype=torch.bool)
        return {"joint": goal, "nominal": goal, "goal": goal, "sim_failed": torch.tensor([True, False, False])}

    monkeypatch.setattr("composition_ppo.run_policy", run)
    data, metrics = collect(model, pair, 60001, 1, fold=0)
    assert metrics["policy_start"].tolist() == [len(data.rewards), 0, 0]
    totals = counts(pair, metrics)
    assert totals["push"]["joint"] == 0 and totals["push"]["sim_failed"] == 1
    assert totals["still"]["joint"] == 1


def test_oracle_prefix_meets_composition_deadline_without_changing_the_nominal_plan():
    from composition_handoff import probe, successful_prefix

    actions = successful_prefix()
    result = probe(CompositionActor(), actions, len(actions))
    assert result["joint"].all()
    assert result["clean_touch"].tolist() == [True, False, False, False]
    assert result["upright_delivery"][0] and not result["unsafe_release"].any()
