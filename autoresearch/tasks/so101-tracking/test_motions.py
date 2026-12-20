"""CPU checks for the frozen tracking benchmark."""

import env
import motions
import pytest
import torch
from elbows_sim.core.trajectory import minimum_jerk_feedforward
from elbows_sim.formats.urdf import urdf_joints
from elbows_sim.tasks.so101_tracking import MOTION_DIM, So101Tracking


def test_spline_rest_through_and_pause():
    points = torch.tensor([[[0.0], [0.5], [1.0]]]).repeat(2, 1, 1)
    duration = torch.full((2, 2), 40)
    q, dq, ddq = motions.interpolate(
        points, duration, torch.tensor([[10, 0], [0, 0]]), torch.tensor([[False], [True]]), 0.02
    )
    rest = minimum_jerk_feedforward(
        [0.0], [0.5], duration=0.8, response_frequency=6.7, response_damping=0.4, samples=41
    )
    for values, expected in [(q, rest.position), (dq, rest.velocity), (ddq, rest.acceleration)]:
        torch.testing.assert_close(values[0, :41], torch.tensor(expected).float(), atol=2e-5, rtol=1e-4)
    assert (q[0, 40:51] == 0.5).all() and (dq[0, 40:51] == 0).all()
    assert dq[1, 40].item() > 0 and ddq[1, 40].item() == 0


@pytest.mark.parametrize("family", motions.FAMILIES)
def test_feasible_variable_clips(family):
    scene = So101Tracking().scene
    clips = motions.build_clips(scene, family, 543, torch.device("cpu"), 32)
    joints = urdf_joints(scene.robot.urdf)
    limit = torch.tensor([scene.robot.actuators[j.name].max_speed for j in joints])
    assert clips.stress.sum().item() == 16
    assert clips.length.unique().numel() > 10
    assert clips.length.max() <= motions.MAX_STEPS
    assert clips.length[clips.stress].float().mean() < clips.length[~clips.stress].float().mean()
    assert (clips.command.diff(dim=1).abs() <= scene.control_dt * limit).all()
    assert (clips.reference[:, :, 6:].abs() <= limit).all()
    for values in [clips.reference[:, :, :6], clips.command]:
        assert (values >= torch.tensor([j.lower for j in joints])).all()
        assert (values <= torch.tensor([j.upper for j in joints])).all()
    tail = clips.length[:, None] - torch.arange(motions.SETTLE + 1)
    assert (clips.reference[torch.arange(32)[:, None], tail, 6:] == 0).all()
    assert clips.pose[:, :, 2, 3].min() >= 0.035


def test_replan_preview_and_full_episode_starts():
    worlds = env.make_env(8, 123, "drawer")
    try:
        task = worlds.task
        first = worlds.reset(123)["policy"]
        assert len(task.clip.unique()) == 8 and not task.tick.any()
        torch.testing.assert_close(worlds.reset(123)["policy"], first)
        row = (task.bank.reveal[task.clip] > 0).nonzero()[0, 0]
        switch = task.bank.reveal[task.clip[row]]
        task.tick[row] = switch - 1
        before = task.observe(worlds.sim)["policy"][row, :MOTION_DIM].reshape(-1, 12)
        torch.testing.assert_close(before[1:], before[1].expand_as(before[1:]))
        task.tick[row] += 1
        after = task.observe(worlds.sim)["policy"][row, :MOTION_DIM].reshape(-1, 12)
        torch.testing.assert_close(after[0], before[1])
        assert not torch.equal(after[0], after[1])
        task.tick[:] = task.bank.length[task.clip] - 1
        assert not task.terminated(worlds.sim).any()
        task.tick += 1
        assert task.terminated(worlds.sim).all()
    finally:
        worlds.close()
