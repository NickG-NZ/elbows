"""URDF robots: the stock SO-101 and arbitrary custom URDFs (e.g. an added forearm roll) load and drive."""

from __future__ import annotations

import math
import struct
from dataclasses import replace
from pathlib import Path

import mujoco
import numpy as np
import pytest
import torch
from elbows_sim.backends.mujoco_cpu import MujocoSim
from elbows_sim.core.actuators import DCMotor, PositionServo
from elbows_sim.core.spec import BodyCamera, SceneSpec
from elbows_sim.formats import load_actuators, urdf_joints
from elbows_sim.robots import SO101_STOCK_URDF, so101_robot
from elbows_sim.robots.so101 import STOCK_HARD_STOPS
from elbows_sim.scenes import ARM_TABLETOP, ARM_TABLETOP_PICK
from elbows_sim.tasks import So101Dance, So101Pose

from elbows_sim import TaskEnv, available_backends, make_sim

STOCK_JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
BACKENDS = [b for b in available_backends() if b in ("mujoco", "mjx")]

_CUBE_TRIS = [
    ((0, 0, 0), (1, 0, 0), (1, 1, 0)), ((0, 0, 0), (1, 1, 0), (0, 1, 0)), ((0, 0, 1), (1, 1, 1), (1, 0, 1)),
    ((0, 0, 1), (0, 1, 1), (1, 1, 1)), ((0, 0, 0), (1, 0, 1), (1, 0, 0)), ((0, 0, 0), (0, 0, 1), (1, 0, 1)),
    ((0, 1, 0), (1, 1, 0), (1, 1, 1)), ((0, 1, 0), (1, 1, 1), (0, 1, 1)), ((0, 0, 0), (0, 1, 0), (0, 1, 1)),
    ((0, 0, 0), (0, 1, 1), (0, 0, 1)), ((1, 0, 0), (1, 0, 1), (1, 1, 1)), ((1, 0, 0), (1, 1, 1), (1, 1, 0)),
]  # fmt: skip


def _binary_stl(tris) -> bytes:  # MuJoCo reads binary STL only
    body = b"".join(struct.pack("<12fH", 0, 0, 0, *a, *b, *c, 0) for a, b, c in tris)
    return b"\0" * 80 + struct.pack("<I", len(tris)) + body


def _link(name: str, mesh: str | None = None) -> str:
    shape = f'<mesh filename="{mesh}" scale="0.02 0.02 0.02"/>' if mesh else '<box size="0.02 0.02 0.05"/>'
    return f"""<link name="{name}">
      <inertial><origin xyz="0 0 0.025"/><mass value="0.05"/><inertia ixx="1e-5" iyy="1e-5" izz="1e-5" ixy="0" ixz="0" iyz="0"/></inertial>
      <visual><geometry>{shape}</geometry></visual><collision><geometry>{shape}</geometry></collision>
    </link>"""


def _joint(name: str, parent: str, child: str, axis: str, kind: str = "revolute") -> str:
    return f"""<joint name="{name}" type="{kind}"><parent link="{parent}"/><child link="{child}"/>
      <origin xyz="0 0 0.05"/><axis xyz="{axis}"/><limit lower="-1.5" upper="1.5" effort="3" velocity="5"/></joint>"""


@pytest.fixture
def six_dof_urdf(tmp_path: Path) -> Path:
    """A stand-in for a modified SO-101: stock joint names plus `elbow_rotate` (forearm roll), written
    leaf-first like many exporters, with one mesh referenced through package://."""
    (tmp_path / "meshes").mkdir()
    (tmp_path / "meshes" / "cube.stl").write_bytes(_binary_stl(_CUBE_TRIS))
    chain = [
        ("shoulder_pan", "0 0 1"), ("shoulder_lift", "0 1 0"), ("elbow_flex", "0 1 0"),
        ("elbow_rotate", "0 0 1"), ("wrist_flex", "0 1 0"), ("wrist_roll", "0 0 1"), ("gripper", "1 0 0"),
    ]  # fmt: skip
    links = ["base_link"] + [f"link_{n}" for n, _ in chain]
    parts = [_link(lk, "package://so101_6dof/meshes/cube.stl" if i == 3 else None) for i, lk in enumerate(links)]
    parts += [_joint(n, links[i], links[i + 1], ax) for i, (n, ax) in enumerate(chain)]
    parts.append(
        _link("gripper_frame_link") + _joint("gripper_frame_joint", links[-1], "gripper_frame_link", "1 0 0", "fixed")
    )
    path = tmp_path / "so101_6dof.urdf"
    path.write_text('<robot name="so101_6dof">' + "".join(reversed(parts)) + "</robot>")
    return path


def test_stock_urdf_joint_order():
    assert tuple(j.name for j in urdf_joints(SO101_STOCK_URDF)) == STOCK_JOINTS


def test_custom_urdf_joint_order_follows_the_chain(six_dof_urdf):
    names = [j.name for j in urdf_joints(six_dof_urdf)]
    assert names == [
        "shoulder_pan",
        "shoulder_lift",
        "elbow_flex",
        "elbow_rotate",
        "wrist_flex",
        "wrist_roll",
        "gripper",
    ]


def test_stock_actuators_are_sts3215():
    acts = so101_robot().actuators
    assert set(acts) == set(STOCK_JOINTS) and len(set(acts.values())) == 1
    s = acts["shoulder_pan"]
    assert isinstance(s, PositionServo)
    assert s.stall_torque == pytest.approx(30 * 9.80665 / 100, abs=1e-3)  # 30 kg·cm
    assert s.no_load_speed == pytest.approx(math.radians(60) / 0.222, abs=1e-3)  # 0.222 s/60°


SERVO = 'type = "position_servo"\nkp = 40\nstall_torque = 5\nno_load_speed = 6\n'


def test_actuator_file_per_joint(tmp_path):
    f = tmp_path / "actuators.toml"
    f.write_text(f'[default]\n{SERVO}\n[joints.gripper]\ntype = "dc_motor"\nstall_torque = 1\nno_load_speed = 9\n')
    r = so101_robot(actuators=f)
    assert r.actuators["shoulder_pan"] == PositionServo(kp=40, stall_torque=5, no_load_speed=6)
    assert r.actuators["gripper"] == DCMotor(stall_torque=1, no_load_speed=9)


@pytest.mark.parametrize(
    "body",
    [
        f"[default]\n{SERVO}gain = 2\n",  # unknown field
        '[default]\ntype = "position_servo"\nkp = 1\n',  # missing fields
        '[default]\ntype = "hydraulic"\n',  # unknown kind
        f"[default]\n{SERVO}armature = -1\n",  # negative
        f"[joints.not_a_joint]\n{SERVO}",  # joint the robot lacks
        f"[joints.gripper]\n{SERVO}",  # other joints have no actuator
    ],
)
def test_bad_actuator_files_are_rejected(tmp_path, body):
    f = tmp_path / "bad.toml"
    f.write_text(body)
    with pytest.raises(ValueError):
        load_actuators(f, list(STOCK_JOINTS))


@pytest.mark.parametrize("backend", BACKENDS)
def test_dc_motor_takes_torque_commands(backend, six_dof_urdf, tmp_path):
    """A torque-commanded joint: full action is stall torque, so an unloaded joint accelerates to
    near its no-load speed instead of holding a position."""
    f = tmp_path / "actuators.toml"
    f.write_text(f'[default]\n{SERVO}\n[joints.elbow_rotate]\ntype = "dc_motor"\nstall_torque = 2\nno_load_speed = 4\n')
    task = So101Pose(urdf=six_dof_urdf, actuators=f)
    env = TaskEnv(task, make_sim(backend, task.scene, num_envs=1))
    env.reset(seed=0)
    j = env.task.scene.actuated_joints.index("elbow_rotate")
    q = torch.zeros(1, 7, device=env.device)
    q[0, j] = -1.5
    env.sim.set_joint_state(torch.zeros(1, dtype=torch.long, device=env.device), q, torch.zeros_like(q))
    action = torch.zeros(1, 7, device=env.device)
    action[0, j] = 1.0
    peak = 0.0
    for _ in range(25):
        env.sim.set_action(action)
        env.sim.step()
        peak = max(peak, env.sim.joint_vel()[0, j].item())
    assert 3.8 < peak < 4.01, peak  # no friction here, so it reaches the no-load speed
    env.close()


@pytest.mark.parametrize("backend", BACKENDS)
def test_custom_urdf_loads_and_tracks(backend, six_dof_urdf):
    task = So101Pose(urdf=six_dof_urdf)
    env = TaskEnv(task, make_sim(backend, task.scene, num_envs=2))
    assert env.spec.action_dim == 7 and env.task.scene.actuated_joints[3] == "elbow_rotate"
    env.reset(seed=0)
    ids = torch.arange(2, device=env.device)
    q0 = torch.zeros(2, 7, device=env.device)
    env.sim.set_joint_state(ids, q0, q0)
    action = torch.zeros(2, 7, device=env.device)
    action[:, 3] = 0.5  # elbow_rotate to 0.5 * 1.5 rad; position servo, so the action is a target
    for _ in range(50):
        env.sim.set_action(action)
        env.sim.step()
    q = env.sim.joint_pos()
    torch.testing.assert_close(q[:, 3], torch.full((2,), 0.75, device=env.device), atol=0.05, rtol=0)
    env.close()


def test_stock_so101_tracks_reachable_targets():
    task = So101Pose()
    env = TaskEnv(task, make_sim("mujoco", task.scene, num_envs=8))
    env.reset(seed=0)
    for _ in range(90):  # episodes are 100 steps; stay inside the first one
        env.step(env.sim.action_of(env.task.target))
    err = task.goal_error(env.sim.joint_pos())
    # The goal cone does not check the path or joint tracking accuracy.
    assert (err < 0.1).sum() >= 4, err
    img = env.render(env_ids=torch.tensor([0]), width=64, height=48)
    assert img.shape == (1, 48, 64, 3) and img.float().std() > 1.0
    env.close()


def test_dance_reference_and_reward_ranking():
    """Copying the reference beats doing nothing; adding the analytic wrist correction beats both."""
    task = So101Dance(max_episode_steps=60)
    env = TaskEnv(task, make_sim("mujoco", task.scene, num_envs=8))
    names = list(env.task.scene.actuated_joints)
    assert "wrist_flex" in names and not env.task.danced[names.index("wrist_flex")]

    def run(policy) -> dict:
        env.reset(seed=0)
        for _ in range(60):
            res = env.step(policy())
        return {k: v.float().mean().item() for k, v in res.info["episode"].items()}

    def copy_ref(upright: bool = False):
        ref = env.task.reference(env.task.t + env.sim.control_dt)
        if upright:
            i = names.index
            ref[:, i("wrist_flex")] = -torch.pi / 2 - ref[:, i("shoulder_lift")] - ref[:, i("elbow_flex")]
        return env.task._normalise(ref)

    zero = run(lambda: torch.zeros(8, len(names)))
    copy = run(copy_ref)
    upright = run(lambda: copy_ref(upright=True))
    assert zero["return"] < copy["return"] < upright["return"]
    assert copy["tracking_rms"] < 0.05 and upright["upright_deg"] < 4
    env.close()


def test_dance_on_custom_urdf_dances_the_forearm_roll(six_dof_urdf):
    task = So101Dance(urdf=six_dof_urdf, max_episode_steps=10)
    env = TaskEnv(task, make_sim("mujoco", task.scene, num_envs=2))
    names = list(env.task.scene.actuated_joints)
    assert env.task.danced[names.index("elbow_rotate")]
    obs = env.reset(seed=0)
    assert obs["policy"].shape == (2, env.task.observation_spec()["policy"].shape[0])
    for _ in range(10):
        res = env.step(torch.zeros(2, len(names)))
    assert torch.isfinite(res.reward).all() and "tracking_rms" in res.info["episode"]
    env.close()


# --- realism and safety ------------------------------------------------------------------------
HOME = [0.0, 0.0, -0.8, -0.77, 0.0, 0.3]
SELF_POSE = [-1.28, -1.48, 1.42, 1.46, -0.34, 1.69]  # folded back onto the base
FLOOR_POSE = [-0.03, 1.11, -0.12, 0.35, -0.63, 0.63]  # reaching down into the floor


@pytest.mark.parametrize("backend", BACKENDS)
def test_servo_top_speed_matches_datasheet(backend, six_dof_urdf):
    """A saturated, unloaded joint tops out at (stall - friction) / back-EMF damping, just under the
    datasheet's no-load speed (0.222 s/60 deg = 4.72 rad/s)."""
    task = So101Pose(urdf=six_dof_urdf)
    env = TaskEnv(task, make_sim(backend, task.scene, num_envs=1))
    env.reset(seed=0)
    j = env.task.scene.actuated_joints.index("elbow_rotate")  # vertical axis: no gravity load
    q = torch.zeros(1, 7, device=env.device)
    q[0, j] = -1.5
    env.sim.set_joint_state(torch.zeros(1, dtype=torch.long, device=env.device), q, torch.zeros_like(q))
    action = torch.zeros(1, 7, device=env.device)
    action[0, j] = 1.0
    peak = 0.0
    for _ in range(25):
        env.sim.set_action(action)
        env.sim.step()
        peak = max(peak, env.sim.joint_vel()[0, j].item())
    s = env.task.scene.robot.actuators["elbow_rotate"]
    expected = (s.stall_torque - s.frictionloss) / s.back_emf_damping
    assert expected * 0.95 < peak < s.no_load_speed, (peak, expected)
    env.close()


def test_wrist_roll_hard_stop_and_command_range():
    task = So101Pose()
    env = TaskEnv(task, make_sim("mujoco", task.scene, num_envs=1))
    j = env.task.scene.actuated_joints.index("wrist_roll")
    stop = env.sim.joint_limits()[j]
    torch.testing.assert_close(stop, torch.tensor([-163.4, 170.4]).deg2rad(), atol=1e-4, rtol=0)
    env.reset(seed=0)
    ids = torch.zeros(1, dtype=torch.long)
    q = torch.tensor([HOME])
    env.sim.set_joint_state(ids, q, torch.zeros_like(q))
    action = torch.zeros(1, 6)
    action[0, j] = 1.0  # full command: the URDF limit (+162.8 deg), inside the stop
    for _ in range(50):
        env.sim.set_action(action)
        env.sim.step()
    assert abs(math.degrees(env.sim.joint_pos()[0, j].item()) - 162.8) < 1.0
    # Thrown at the stop, the joint stops there.
    q[0, j], v = math.radians(168), torch.zeros(1, 6)
    v[0, j] = 4.0
    env.sim.set_joint_state(ids, q, v)
    peak = -math.inf
    for _ in range(10):
        env.sim.step()
        peak = max(peak, math.degrees(env.sim.joint_pos()[0, j].item()))
    assert peak < 171.0
    env.close()


def test_narrower_stop_keeps_the_command_range_unless_clipped(tmp_path):
    f = tmp_path / "stops.toml"
    f.write_text("[wrist_roll]\nlower = -100\nupper = 100\n")  # inside the URDF's -157.2..+162.8 deg
    j = STOCK_JOINTS.index("wrist_roll")
    for clip, command in [(False, [-157.2, 162.8]), (True, [-100, 100])]:
        sim = _make_with_stops(f, clip=clip)
        torch.testing.assert_close(sim.joint_limits()[j], torch.tensor([-100.0, 100.0]).deg2rad(), atol=1e-4, rtol=0)
        np.testing.assert_allclose(np.degrees(sim.model.actuator(sim._act_ids[j]).ctrlrange), command, atol=0.05)
    f.write_text("[wrist_roll]\nlower = 170\nupper = 175\n")  # past the whole command range
    with pytest.raises(ValueError, match="leaves none"):
        _make_with_stops(f, clip=True)


def test_stock_elbow_command_range_is_the_urdf_limits():
    sim = _make_with_stops(STOCK_HARD_STOPS)
    j = STOCK_JOINTS.index("elbow_flex")
    np.testing.assert_allclose(np.degrees(sim.model.actuator(sim._act_ids[j]).ctrlrange), [-96.8, 96.8], atol=0.05)
    np.testing.assert_allclose(np.degrees(sim.joint_limits()[j]), [-96.9, 90.4], atol=0.05)  # the physical stops


def _make_with_stops(path, clip=False):
    return _make_with_robot(so101_robot(hard_stops=path, clip_commands_to_stops=clip))


def _make_with_robot(r):
    return MujocoSim(SceneSpec("x", {"mjcf": ARM_TABLETOP}, STOCK_JOINTS, robot=r), num_envs=1)


def test_soft_fin_fingers_mount_on_separate_jaws_and_open():
    sim = _make_with_robot(so101_robot())
    try:
        model, data = sim.model, sim.datas[0]
        fixed = model.geom("fixed_jaw").id
        moving = model.geom("moving_jaw").id
        assert model.geom_bodyid[fixed] == model.body("gripper_link").id
        assert model.geom_bodyid[moving] == model.body("moving_jaw_so101_v1_link").id
        assert model.geom_dataid[fixed] == model.geom_dataid[moving] == model.mesh("finger").id

        address = model.jnt_qposadr[model.joint("gripper").id]
        for angle, expected_gap_mm in [(0.0, 13), (0.7, 38)]:
            data.qpos[address] = angle
            mujoco.mj_forward(model, data)
            gap = mujoco.mj_geomDistance(model, data, fixed, moving, 0.2, None)
            assert gap * 1000 == pytest.approx(expected_gap_mm, abs=1)
    finally:
        sim.close()


def test_robot_contacts_self_floor_and_clear():
    task = So101Pose()
    env = TaskEnv(task, make_sim("mujoco", task.scene, num_envs=3))
    env.reset(seed=0)
    q = torch.tensor([HOME, SELF_POSE, FLOOR_POSE])
    env.sim.set_joint_state(torch.arange(3), q, torch.zeros_like(q))
    c = env.sim.robot_contacts() > 0  # [self, scene]
    assert c.tolist() == [[False, False], [True, False], [False, True]]
    env.close()


def test_dance_ends_episode_on_collision():
    task = So101Dance()
    env = TaskEnv(task, make_sim("mujoco", task.scene, num_envs=2))
    env.reset(seed=0)
    q = torch.tensor([SELF_POSE, HOME])
    env.sim.set_joint_state(torch.arange(2), q, torch.zeros_like(q))
    res = env.step(env.task._normalise(q))
    assert res.terminated.tolist() == [True, False]
    assert res.reward[0] < -5 and res.info["episode"]["contact"].tolist() == [1.0]
    env.close()


@pytest.mark.parametrize("bpm", [(60, 120), (100, 200), (120, 100), [0, 0]])
def test_dance_rejects_unsafe_bpm(bpm):
    with pytest.raises(ValueError):
        So101Dance(bpm=bpm)


def test_dance_accepts_bpm_list():
    task = So101Dance(bpm=[100, 120])
    env = TaskEnv(task, make_sim("mujoco", task.scene, num_envs=1))
    assert env.task.bpm == (100.0, 120.0)
    env.close()


def test_so101_actions_map_onto_the_urdf_limits_as_before():
    # Policies trained on the SO-101 depend on this mapping: a = 0 is the middle of each URDF range.
    sim = _make_with_stops(STOCK_HARD_STOPS)
    for a, elbow, wrist_roll, gripper in [
        (0.0, 0.0, 2.8, 45.0),
        (1.0, 96.8, 162.8, 100.0),
        (-1.0, -96.8, -157.2, -10.0),
    ]:
        sim.set_action(torch.full((1, 6), a))
        ctrl = np.degrees(sim.datas[0].ctrl[sim._act_ids])
        got = [ctrl[STOCK_JOINTS.index(n)] for n in ("elbow_flex", "wrist_roll", "gripper")]
        np.testing.assert_allclose(got, [elbow, wrist_roll, gripper], atol=0.05)


def test_action_origin_zero_is_opt_in(tmp_path):
    f = tmp_path / "a.toml"
    f.write_text(f'[default]\n{SERVO}\n[joints.wrist_roll]\naction_origin = "zero"\n')
    r = so101_robot(actuators=f)
    sim = _make_with_robot(r)
    j = STOCK_JOINTS.index("wrist_roll")
    for a, q in [(0.0, 0.0), (1.0, 162.8), (-1.0, -157.2), (0.5, 81.4)]:
        sim.set_action(torch.full((1, 6), a))
        assert np.degrees(sim.datas[0].ctrl[sim._act_ids][j]) == pytest.approx(q, abs=0.05)


def test_joint_table_without_type_inherits_default(tmp_path):
    f = tmp_path / "a.toml"
    f.write_text(f'[default]\n{SERVO}action_origin = "zero"\n[joints.gripper]\naction_origin = "middle"\nkp = 3\n')
    acts = load_actuators(f, list(STOCK_JOINTS))
    assert acts["elbow_flex"].action_origin == "zero" and acts["gripper"].action_origin == "middle"
    assert acts["gripper"].kp == 3 and acts["gripper"].stall_torque == acts["elbow_flex"].stall_torque
    f.write_text(f'[default]\n{SERVO}action_origin = "sideways"\n')
    with pytest.raises(ValueError, match="action_origin"):
        load_actuators(f, list(STOCK_JOINTS))


def test_action_of_inverts_set_action():
    sim = _make_with_stops(STOCK_HARD_STOPS)
    a = torch.tensor([[-1.0, -0.4, 0.0, 0.3, 0.9, -0.5]])
    sim.set_action(a)
    q = torch.as_tensor(sim.datas[0].ctrl[sim._act_ids], dtype=torch.float32)[None]
    torch.testing.assert_close(sim.action_of(q), a, atol=1e-5, rtol=0)
    torch.testing.assert_close(sim.target_of(a), q, atol=1e-5, rtol=0)


def test_wrist_view_frames_the_soft_fin_tips_without_their_carriers():
    sim = _make_with_robot(so101_robot(wrist_camera=True))
    try:
        model, data = sim.model, sim.datas[0]
        mujoco.mj_forward(model, data)
        # Keep even very close surfaces visible so clipping cannot hide a misframed carrier.
        model.vis.map.znear = 0.002 / model.stat.extent
        with mujoco.Renderer(model, height=240, width=320) as renderer:
            renderer.update_scene(data, camera="wrist")
            renderer.enable_segmentation_rendering()
            seg = renderer.render()
        visible = seg[:, :, 1] == int(mujoco.mjtObj.mjOBJ_GEOM)
        geom_ids = seg[:, :, 0]
        carrier_meshes = [model.mesh(name).id for name in ("fixed_carrier", "moving_carrier")]
        assert not np.isin(model.geom_dataid[geom_ids[visible]], carrier_meshes).any()
        for name in ("fixed_jaw", "moving_jaw"):
            rows = np.where(visible & (geom_ids == model.geom(name).id))[0]
            assert 150 <= rows.min() <= 167  # Physical tips near rows 157 and 162 at half resolution.
    finally:
        sim.close()


def test_wrist_camera_rides_on_the_gripper():
    robot = so101_robot(wrist_camera=True)
    scene = SceneSpec(
        name="pick", assets={"mjcf": ARM_TABLETOP_PICK}, actuated_joints=STOCK_JOINTS, cameras=("front", "wrist"),
        frames=("cube",), robot=robot,
    )  # fmt: skip
    sim = make_sim("mujoco", scene, num_envs=1)
    env = torch.tensor([0])
    sim.reset(env)
    first = sim.render("wrist", env, width=64, height=48)
    front = sim.render("front", env, width=64, height=48)
    assert first.shape == (1, 48, 64, 3) and first.dtype == torch.uint8
    sim.set_joint_state(env, torch.tensor([[0.8, 0.0, 0.0, 0.0, 0.0, 0.0]]), torch.zeros(1, 6))
    assert not torch.equal(sim.render("wrist", env, width=64, height=48), first)  # moves with the arm
    assert torch.equal(sim.render("front", env, width=64, height=48), front) is False  # the arm moved in view
    assert sim.frame_pos("cube")[0, 2] > 0  # the cube rests on the table
    with pytest.raises(KeyError, match="no link"):
        bad = replace(robot, cameras=(BodyCamera("c", "no_such_link", (0, 0, 0)),))
        make_sim("mujoco", replace(scene, robot=bad, cameras=("front",)), num_envs=1)
