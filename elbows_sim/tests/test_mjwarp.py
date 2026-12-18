"""Compare batched Warp control steps with the CPU reference, including partial resets."""

import importlib.util
from dataclasses import replace

import pytest
import torch
from elbows_sim.tasks import Reach, So101Pose

from elbows_sim import make_sim

pytestmark = pytest.mark.skipif(importlib.util.find_spec("mujoco_warp") is None, reason="install the mjwarp extra")


def test_independent_worlds_and_partial_reset():
    scene = Reach.scene
    reference = make_sim("mujoco", scene, 5)
    warp = make_sim("mjwarp", scene, 5)
    ids = torch.tensor([4, 1])
    controls = torch.linspace(-1.2, 1.2, 10).reshape(5, 2)
    for i in range(6):
        for sim in (reference, warp):
            if i == 3:
                sim.reset(ids)
                sim.set_joint_state(ids, controls[ids], torch.zeros(2, 2))
            sim.set_action(controls.roll(i, 0))
            sim.step()
        for read in (lambda s: s.joint_pos(), lambda s: s.joint_vel(), lambda s: s.frame_pos("tip")):
            torch.testing.assert_close(read(warp).cpu(), read(reference), atol=2e-5, rtol=1e-5)


def test_profile_and_per_world_delay():
    scene = So101Pose(actuators="actuators_robotd.toml").scene
    reference = make_sim("mujoco", scene, 3)
    warp = make_sim("mjwarp", scene, 3)
    ids = torch.arange(3)
    q = torch.zeros((3, len(scene.actuated_joints)))
    for sim in (reference, warp):
        sim.reset(ids)
        sim.set_joint_state(ids, q, q)
        sim.set_action_delay(ids, torch.tensor([0, 0.005, 0.04]))
        sim.set_servo_response_scale(ids, torch.full_like(q, 0.8), torch.full_like(q, 1.1))
        torch.testing.assert_close(sim.action_of(sim.target_of(q)), q.to(sim.device), atol=1e-6, rtol=0)
    for i in range(6):
        for sim in (reference, warp):
            if i == 4:
                sim.reset(ids[1:2])
            sim.set_action(torch.full_like(q, 0.5 if i < 3 else -0.5))
            sim.step()
        expected = torch.tensor([d.ctrl.tolist() for d in reference.datas])
        torch.testing.assert_close(warp._ctrl.cpu(), expected, atol=1e-6, rtol=1e-5)
    assert torch.isfinite(warp.joint_pos()).all()
    assert (warp.robot_contacts() >= 0).all()


def test_explicit_constraint_capacity_for_deep_contacts():
    # One high-contact start in a batch. Contacts are pooled, constraint rows are per world.
    scene = replace(So101Pose().scene, max_constraint_rows=320)
    sim = make_sim("mjwarp", scene, 4)
    try:
        q = torch.tensor([[-1.4906, 1.2511, 0.8010, 1.2006, 1.9039, 1.2396]], device=sim.device)
        sim.set_joint_state(torch.tensor([0], device=sim.device), q, torch.zeros_like(q))
        assert sim.robot_contacts()[0].sum() > 0
        rows = sim.data.nefc.numpy()[0]
        assert 64 < rows <= sim.data.njmax
    finally:
        sim.close()
