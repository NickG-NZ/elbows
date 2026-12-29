"""Tests for the Newton backend: MJCF/URDF parity with MuJoCo CPU, free bodies, native USD/SDF, and RTX rendering."""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import pytest
import torch
from elbows_sim.core.spec import SceneSpec
from elbows_sim.tasks import Reach, So101Pose
from elbows_sim.tasks.so101_catch_roll import So101CatchRoll

from elbows_sim import make_sim

pytestmark = pytest.mark.skipif(importlib.util.find_spec("newton") is None, reason="install the newton extra")


def test_independent_worlds_and_partial_reset():
    scene = Reach.scene
    reference = make_sim("mujoco", scene, 5)
    sim = make_sim("newton", scene, 5)
    try:
        ids = torch.tensor([4, 1])
        controls = torch.linspace(-1.2, 1.2, 10).reshape(5, 2)
        for i in range(6):
            for s in (reference, sim):
                if i == 3:
                    s.reset(ids)
                    s.set_joint_state(ids, controls[ids], torch.zeros(2, 2))
                s.set_action(controls.roll(i, 0))
                s.step()
            for read in (lambda s: s.joint_pos(), lambda s: s.joint_vel(), lambda s: s.frame_pos("tip")):
                torch.testing.assert_close(read(sim).cpu(), read(reference), atol=5e-4, rtol=1e-3)
    finally:
        reference.close()
        sim.close()


def test_so101_urdf_profile_delay_and_contacts():
    scene = So101Pose(actuators="actuators_robotd.toml").scene
    reference = make_sim("mujoco", scene, 3)
    sim = make_sim("newton", scene, 3)
    try:
        ids = torch.arange(3)
        q = torch.zeros((3, len(scene.actuated_joints)))
        for s in (reference, sim):
            s.reset(ids)
            s.set_joint_state(ids, q, q)
            s.set_action_delay(ids, torch.tensor([0.0, 0.005, 0.04]))
            s.set_servo_response_scale(ids, torch.full_like(q, 0.8), torch.full_like(q, 1.1))
            torch.testing.assert_close(s.action_of(s.target_of(q)), q.to(s.device), atol=1e-6, rtol=0)
        for i in range(6):
            for s in (reference, sim):
                if i == 4:
                    s.reset(ids[1:2])
                s.set_action(torch.full_like(q, 0.5 if i < 3 else -0.5))
                s.step()
        assert torch.isfinite(sim.joint_pos()).all()
        assert (sim.robot_contacts() >= 0).all()
        assert torch.isfinite(sim.robot_contact_force()).all()
        if scene.cameras:
            img = sim.render(scene.cameras[0], env_ids=torch.tensor([0, 2]), width=64, height=48)
            assert img.shape == (2, 48, 64, 3) and img.dtype == torch.uint8
            assert img.float().std() > 1.0
    finally:
        reference.close()
        sim.close()


def test_free_body_state_and_contact_properties():
    task = So101CatchRoll()
    sim = make_sim("newton", task.scene, 3)
    try:
        ids = torch.arange(3, device=sim.device)
        sim.reset(ids)
        state = torch.tensor(
            [
                [0.20, 0.00, 0.05, 1.0, 0.0, 0.0, 0.0, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0],
                [0.22, 0.05, 0.05, 0.7071068, 0.0, 0.0, 0.7071068, 0.0, -0.1, 0.0, 0.0, 0.0, 1.0],
                [0.18, -0.05, 0.06, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            ],
            device=sim.device,
        )
        sim.set_body_state("object", ids, state)
        got = sim.body_state("object")
        torch.testing.assert_close(got[:, :3], state[:, :3], atol=1e-5, rtol=0)
        dots = (got[:, 3:7] * state[:, 3:7]).sum(dim=-1).abs()
        torch.testing.assert_close(dots, torch.ones_like(dots), atol=1e-5, rtol=0)

        sim.set_body_size_and_mass(
            "object",
            ids,
            torch.tensor([[0.02, 0.05, 0.0], [0.03, 0.04, 0.0], [0.025, 0.06, 0.0]], device=sim.device),
            torch.tensor([0.1, 0.2, 0.15], device=sim.device),
        )
        sim.set_contact_properties(
            "object",
            ids,
            friction=torch.tensor([[0.5, 0.005, 0.0002]] * 3, device=sim.device),
            timeconst=torch.tensor([0.02, 0.03, 0.02], device=sim.device),
            dampratio=torch.tensor([1.0, 0.8, 0.6], device=sim.device),
        )
        sim.set_action(torch.zeros(3, len(task.scene.actuated_joints), device=sim.device))
        sim.step()
        assert torch.isfinite(sim.body_state("object")).all()
    finally:
        sim.close()


def _write_minimal_usd_arm(path: Path) -> None:
    """Author a minimal OpenUSD scene with a single revolute link, SDF collider, floor, and camera."""
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdPhysics.Scene.Define(stage, "/PhysicsScene")

    world = UsdGeom.Xform.Define(stage, "/World")
    UsdPhysics.ArticulationRootAPI.Apply(world.GetPrim())

    link = UsdGeom.Xform.Define(stage, "/World/link1")
    UsdPhysics.RigidBodyAPI.Apply(link.GetPrim())
    mass_api = UsdPhysics.MassAPI.Apply(link.GetPrim())
    mass_api.CreateMassAttr(0.5)
    mass_api.CreateDiagonalInertiaAttr(Gf.Vec3f(0.01, 0.01, 0.01))

    mesh = UsdGeom.Mesh.Define(stage, "/World/link1/geom")
    UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
    mesh.CreatePointsAttr(
        [
            (0.0, -0.02, -0.02),
            (0.2, -0.02, -0.02),
            (0.2, 0.02, -0.02),
            (0.0, 0.02, -0.02),
            (0.0, -0.02, 0.02),
            (0.2, -0.02, 0.02),
            (0.2, 0.02, 0.02),
            (0.0, 0.02, 0.02),
        ]
    )
    mesh.CreateFaceVertexCountsAttr([4] * 6)
    # Outward CCW face winding so top (+Z) and side faces face the camera.
    mesh.CreateFaceVertexIndicesAttr([0, 3, 2, 1, 4, 5, 6, 7, 0, 1, 5, 4, 2, 3, 7, 6, 0, 4, 7, 3, 1, 2, 6, 5])
    mesh.GetPrim().CreateAttribute("newton:sdfMaxResolution", Sdf.ValueTypeNames.Int, custom=True).Set(32)
    mesh.CreateDisplayColorAttr([Gf.Vec3f(0.8, 0.4, 0.2)])

    floor = UsdGeom.Mesh.Define(stage, "/World/floor")
    floor.CreatePointsAttr([(-1.0, -1.0, -0.05), (1.0, -1.0, -0.05), (1.0, 1.0, -0.05), (-1.0, 1.0, -0.05)])
    floor.CreateFaceVertexCountsAttr([4])
    floor.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    floor.CreateDisplayColorAttr([Gf.Vec3f(0.25, 0.28, 0.32)])

    joint = UsdPhysics.RevoluteJoint.Define(stage, "/World/hinge")
    joint.CreateAxisAttr("Z")
    joint.CreateBody1Rel().SetTargets(["/World/link1"])
    joint.CreateLowerLimitAttr(-90.0)
    joint.CreateUpperLimitAttr(90.0)
    drive = UsdPhysics.DriveAPI.Apply(joint.GetPrim(), "angular")
    drive.CreateTypeAttr("force")
    drive.CreateStiffnessAttr(40.0)
    drive.CreateDampingAttr(2.0)

    cam = UsdGeom.Camera.Define(stage, "/World/top_cam")
    cam.CreateFocalLengthAttr(24.0)
    cam.CreateHorizontalApertureAttr(20.0)
    cam.CreateVerticalApertureAttr(15.0)
    cam.CreateClippingRangeAttr(Gf.Vec2f(0.01, 10.0))
    cam.AddTranslateOp().Set(Gf.Vec3d(0.1, 0.0, 0.5))

    stage.Save()


def test_native_usd_scene_with_sdf_and_newton_contacts(tmp_path: Path):
    usd_path = tmp_path / "arm1.usda"
    _write_minimal_usd_arm(usd_path)
    scene = SceneSpec(
        name="usd_arm1",
        assets={"usd": usd_path},
        actuated_joints=("hinge",),
        frames=("link1",),
        cameras=("top_cam",),
        physics_dt=0.005,
        decimation=4,
    )
    from elbows_sim.backends.newton import NewtonSim

    sim = NewtonSim(scene, num_envs=3, use_newton_contacts=True)
    try:
        ids = torch.arange(3, device=sim.device)
        sim.reset(ids)
        q0 = torch.tensor([[0.0], [0.5], [-0.5]], device=sim.device)
        sim.set_joint_state(ids, q0, torch.zeros_like(q0))
        torch.testing.assert_close(sim.joint_pos(), q0, atol=1e-5, rtol=0)
        sim.set_action(torch.ones((3, 1), device=sim.device))
        sim.step()
        assert (sim.joint_vel()[:, 0] > 0).all()
        img = sim.render("top_cam", env_ids=torch.tensor([0, 2]), width=64, height=48)
        assert img.shape == (2, 48, 64, 3) and img.dtype == torch.uint8
        assert img.float().std() > 1.0
    finally:
        sim.close()


@pytest.mark.skipif(
    importlib.util.find_spec("ovrtx") is None or not torch.cuda.is_available(),
    reason="requires ovrtx + CUDA RTX GPU",
)
def test_ovrtx_rendering_on_reach_and_so101():
    from elbows_sim.backends.newton import NewtonSim

    sim = NewtonSim(Reach.scene, num_envs=3, renderer="rtx")
    try:
        ids = torch.arange(3, device=sim.device)
        sim.reset(ids)
        q = torch.tensor([[0.0, 0.0], [math.pi / 2, 0.0], [-0.8, 1.0]], device=sim.device)
        sim.set_joint_state(ids, q, torch.zeros_like(q))
        imgs = sim.render("top", env_ids=torch.tensor([0, 2]), width=64, height=48)
        assert imgs.shape == (2, 48, 64, 3) and imgs.dtype == torch.uint8
        assert imgs.float().std() > 1.0
        assert not torch.equal(imgs[0], imgs[1])
    finally:
        sim.close()

    so_scene = So101Pose().scene
    sim_so101 = NewtonSim(so_scene, num_envs=2, renderer="rtx")
    try:
        ids2 = torch.arange(2, device=sim_so101.device)
        sim_so101.reset(ids2)
        q_so = torch.zeros((2, len(so_scene.actuated_joints)), device=sim_so101.device)
        q_so[1, 0] = 0.6
        sim_so101.set_joint_state(ids2, q_so, torch.zeros_like(q_so))
        wrist = sim_so101.render(so_scene.cameras[0], env_ids=ids2, width=64, height=48)
        assert wrist.shape == (2, 48, 64, 3) and wrist.dtype == torch.uint8
        assert wrist.float().std() > 1.0
        assert not torch.equal(wrist[0], wrist[1])
    finally:
        sim_so101.close()
