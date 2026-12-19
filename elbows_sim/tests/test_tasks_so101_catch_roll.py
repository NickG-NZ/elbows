"""so101_catch_roll and the free-body and contact support it needs, in the MuJoCo CPU and Warp backends."""

import importlib.util
import math

import mujoco
import numpy as np
import pytest
import torch
from elbows_sim.backends.mujoco_bodies import FreeBody
from elbows_sim.scenes import ARM_TABLETOP_ROLL
from elbows_sim.tasks.so101_catch_roll import (
    OBJECT,
    RandomisationConfig,
    RewardConfig,
    So101CatchRoll,
    SpawnConfig,
    body_z_axis,
    horizontal_axis_quaternion,
)

from elbows_sim import TaskEnv, make_sim

N = 8
# Backends for the tests of what the task needs from a simulator; the rest run on the CPU reference.
BACKENDS = ["mujoco", *(["mjwarp"] if importlib.util.find_spec("mujoco_warp") else [])]


def make_env(backend: str = "mujoco", **task_kwargs) -> TaskEnv:
    task = So101CatchRoll(**task_kwargs)
    return TaskEnv(task, make_sim(backend, task.scene, num_envs=N, device="cpu"), seed=0)


def test_horizontal_axis_quaternion_turns_z_onto_the_axis():
    heading = torch.linspace(-math.pi, math.pi, 9)
    axis = torch.stack([heading.cos(), heading.sin(), torch.zeros(9)], dim=-1)
    torch.testing.assert_close(body_z_axis(horizontal_axis_quaternion(axis)), axis, atol=1e-6, rtol=0)


@pytest.mark.parametrize("backend", BACKENDS)
def test_body_state_roundtrip(backend: str):
    env = make_env(backend)
    env.reset(seed=0)
    ids = torch.arange(N)
    axis = torch.tensor([[0.0, 1.0, 0.0]]).repeat(N, 1)
    state = torch.cat(
        [
            torch.tensor([0.2, 0.05, 0.03]).repeat(N, 1),
            horizontal_axis_quaternion(axis),
            torch.tensor([0.1, -0.2, 0.0]).repeat(N, 1),
            torch.tensor([1.0, 2.0, -3.0]).repeat(N, 1),
        ],
        dim=-1,
    )
    env.sim.set_body_state(OBJECT, ids, state)
    torch.testing.assert_close(env.sim.body_state(OBJECT), state, atol=1e-5, rtol=0)
    env.close()


@pytest.mark.parametrize("backend", BACKENDS)
def test_size_and_mass_differ_per_env_and_change_the_physics(backend: str):
    """Two envs with the same roll but different radii: the larger cylinder rests higher."""
    env = make_env(backend)
    env.reset(seed=0)
    ids = torch.tensor([0, 1])
    size = torch.tensor([[0.02, 0.05, 0.0], [0.04, 0.05, 0.0]])
    env.sim.set_body_size_and_mass(OBJECT, ids, size, torch.tensor([0.05, 0.3]))
    axis = torch.tensor([[0.0, 1.0, 0.0]]).repeat(2, 1)
    state = torch.cat([torch.tensor([[0.3, 0.2, 0.06]] * 2), horizontal_axis_quaternion(axis), torch.zeros(2, 6)], -1)
    env.sim.set_body_state(OBJECT, ids, state)
    for _ in range(50):
        env.sim.step()
    height = env.sim.body_state(OBJECT)[:2, 2]
    torch.testing.assert_close(height, size[:, 0], atol=2e-3, rtol=0)
    env.close()


def test_resets_roll_the_object_towards_the_edge_and_untouched_rolls_can_fall():
    env = make_env(spawn=SpawnConfig(start_noise=0.0))
    obs = env.reset(seed=0)
    assert obs["policy"].shape == (N, env.spec.observations["policy"].shape[0])
    state = env.sim.body_state(OBJECT)
    assert torch.all(state[:, 7:10].norm(dim=-1) > 0.02)
    radius = env.task.object_shape[:, 0]
    torch.testing.assert_close(state[:, 2], radius, atol=1e-5, rtol=0)
    # Rolling without slipping: the contact point is at rest.
    contact_velocity = state[:, 7:10] + torch.linalg.cross(
        state[:, 10:13], torch.tensor([0.0, 0.0, -1.0]) * radius[:, None]
    )
    torch.testing.assert_close(contact_velocity, torch.zeros(N, 3), atol=1e-5, rtol=0)

    hold = env.sim.action_of(env.sim.joint_pos())
    fell = 0.0
    for _ in range(env.spec.max_episode_steps):
        result = env.step(hold)
        if "episode" in result.info:
            fell += result.info["episode"]["fell"].sum().item()
        assert torch.isfinite(result.reward).all()
    assert fell > 0
    env.close()


def test_resized_body_matches_a_model_compiled_at_that_size():
    """Every numeric model array a resize touches matches what MuJoCo's compiler gives for that size and mass."""

    xml = ARM_TABLETOP_ROLL.read_text()
    resized = mujoco.MjModel.from_xml_string(xml)
    body = FreeBody(resized, OBJECT, num_envs=1)
    body.set_size_and_mass(0, np.array([0.04, 0.06, 0.0]), 0.25)
    body.apply(resized, 0)
    compiled = mujoco.MjModel.from_xml_string(
        xml.replace('size="0.03 0.05" mass="0.1"', 'size="0.04 0.06" mass="0.25"')
    )
    for name in dir(resized):
        ours, theirs = getattr(resized, name), getattr(compiled, name)
        if isinstance(ours, np.ndarray) and ours.dtype.kind in "fi" and ours.shape == theirs.shape:
            np.testing.assert_allclose(ours, theirs, rtol=1e-6, err_msg=name)


def test_approach_shaping_vanishes_at_rest_and_near_the_object():
    env = make_env(reward=RewardConfig(approach_reward=1.0, approach_radius=0.05))
    env.reset(seed=0)
    task, sim, ids = env.task, env.sim, torch.arange(N)
    gripper = sim.frame_pos(task.scene.frames[0])
    quaternion = horizontal_axis_quaternion(torch.tensor([[0.0, 1.0, 0.0]]).repeat(N, 1))

    def place(position, velocity):
        sim.set_body_state(OBJECT, ids, torch.cat([position, quaternion, velocity, torch.zeros(N, 3)], dim=-1))

    far = torch.tensor([0.3, 0.2, 0.03]).repeat(N, 1)
    rolling = torch.tensor([0.3, 0.0, 0.0]).repeat(N, 1)
    place(far, torch.zeros(N, 3))
    assert torch.all(task._approach_potential(sim) == 0), "an object at rest needs no approach"
    place(far, rolling)
    assert torch.all(task._approach_potential(sim) < -0.05), "a moving object far from the gripper pulls"
    place(gripper - task.reward_config.approach_lead * rolling, rolling)  # its lead point on the gripper
    assert torch.all(task._approach_potential(sim) == 0), "no guidance inside the radius"
    env.close()


def test_approach_shaping_sums_to_the_change_in_potential():
    """Potential-based: over steps without a reset, the shaping adds up to the last potential minus the first."""
    shaped, plain = make_env(reward=RewardConfig(approach_reward=1.0)), make_env()
    for env in (shaped, plain):
        env.reset(seed=1)
    hold = shaped.sim.action_of(shaped.sim.joint_pos())
    potentials, difference = [], torch.zeros(N)
    for _ in range(20):  # 0.4 s: no roll reaches the edge this soon
        difference += shaped.step(hold).reward - plain.step(hold).reward
        potentials.append(shaped.task.approach_potential.clone())
    assert torch.all(potentials[-1] != potentials[0]), "the objects should be moving"
    torch.testing.assert_close(difference, potentials[-1] - potentials[0], atol=1e-4, rtol=0)
    for env in (shaped, plain):
        env.close()


def test_mirror_image_of_a_state_evolves_as_the_mirror_image():
    """Start one env in the mirror image of another's state, drive it with mirrored actions: its observations stay
    the mirror image of the other's (to within contact chaos)."""
    original, mirrored = make_env(), make_env()
    for env in (original, mirrored):
        env.reset(seed=3)
    ids = torch.arange(N)
    sign = torch.tensor(So101CatchRoll.mirror_joint_signs)
    mirrored.sim.set_joint_state(ids, sign * original.sim.joint_pos(), sign * original.sim.joint_vel())
    state = original.sim.body_state(OBJECT).clone()
    # Reflection through the x-z plane: y, the quaternion's x and z, vy, and the angular velocity's x and z flip.
    state[:, [1, 4, 6, 8, 10, 12]] *= -1
    mirrored.sim.set_body_state(OBJECT, ids, state)
    shape = original.task.object_shape
    size = torch.stack([shape[:, 0], shape[:, 1], torch.zeros(N)], dim=-1)
    mirrored.sim.set_body_size_and_mass(OBJECT, ids, size, shape[:, 2])
    mirrored.task.object_shape[:] = shape
    mirrored.task.previous_action[:] = original.mirror_action(original.task.previous_action)

    def gap(a, b):
        return (original.mirror_observation(a)["policy"] - b["policy"]).abs().max().item()

    # The gripper frame sits a few hundredths of a millimetre off the symmetry plane.
    assert gap(original.task.observe(original.sim), mirrored.task.observe(mirrored.sim)) < 1e-4
    generator = torch.Generator().manual_seed(0)
    for _ in range(5):
        action = torch.rand(N, 6, generator=generator) * 1.6 - 0.8
        a, b = original.step(action), mirrored.step(original.mirror_action(action))
    assert gap(a.obs, b.obs) < 0.01
    torch.testing.assert_close(a.reward, b.reward, atol=1e-3, rtol=0)
    # Mirroring twice is the identity.
    observation = a.obs
    twice = original.mirror_observation(original.mirror_observation(observation))
    torch.testing.assert_close(twice["policy"], observation["policy"], atol=1e-5, rtol=0)
    for env in (original, mirrored):
        env.close()


@pytest.mark.parametrize("backend", BACKENDS)
def test_contact_force_counts_the_table_but_not_the_allowed_object(backend: str):
    env = make_env(backend)
    env.reset(seed=0)
    sim, ids = env.sim, torch.arange(N)
    assert torch.all(sim.robot_contact_force((OBJECT,)) == 0), "the ready pose touches nothing"

    # The object inside the gripper: a robot contact, but with the allowed body.
    gripper = sim.frame_pos(env.task.scene.frames[0])
    quaternion = horizontal_axis_quaternion(torch.tensor([[0.0, 1.0, 0.0]]).repeat(N, 1))
    sim.set_body_state(OBJECT, ids, torch.cat([gripper, quaternion, torch.zeros(N, 6)], dim=-1))
    assert torch.all(sim.robot_contact_force(()) > 0)
    assert torch.all(sim.robot_contact_force((OBJECT,)) == 0)

    # Object out of the way, arm driven down into the table.
    far = torch.tensor([0.35, 0.3, 0.03]).repeat(N, 1)
    sim.set_body_state(OBJECT, ids, torch.cat([far, quaternion, torch.zeros(N, 6)], dim=-1))
    for _ in range(60):
        env.step(torch.tensor([[0.0, 1.0, 1.0, 1.0, 0.0, 0.0]]).repeat(N, 1))
    assert torch.all(sim.robot_contact_force((OBJECT,)) > 1.0)
    env.close()


def test_settle_penalty_charges_arm_motion_only_once_the_object_rests():
    shaped, plain = (
        make_env(reward=RewardConfig(settle_penalty=1.0, smooth_rest_speed=0.05)),
        make_env(reward=RewardConfig(smooth_rest_speed=0.05)),
    )
    ids = torch.arange(N)
    quaternion = horizontal_axis_quaternion(torch.tensor([[0.0, 1.0, 0.0]]).repeat(N, 1))
    resting = torch.cat([torch.tensor([0.3, 0.2, 0.0]).repeat(N, 1), quaternion, torch.zeros(N, 6)], dim=-1)
    costs = {}
    for name, velocity in [("still", 0.0), ("rolling", 0.3)]:
        for env in (shaped, plain):
            env.reset(seed=0)
            state = resting.clone()
            state[:, 2] = env.task.object_shape[:, 0]  # on its side on the table
            state[:, 7] = velocity
            state[:, 11] = velocity / env.task.object_shape[:, 0]  # rolling without slipping about y
            env.sim.set_body_state(OBJECT, ids, state)
        swing = torch.tensor([[1.0, 0.0, 0.0, 0.0, 0.0, 0.0]]).repeat(N, 1)  # pan away from the object
        costs[name] = sum(plain.step(swing).reward - shaped.step(swing).reward for _ in range(8))  # 0.16 s
    assert torch.all(costs["still"] > 0.5), "moving the arm next to a resting object costs"
    assert torch.all(costs["rolling"] < 0.01 * costs["still"]), "while the object rolls, arm motion is free"
    for env in (shaped, plain):
        env.close()


@pytest.mark.parametrize("backend", BACKENDS)
def test_still_objective_pays_for_rest_only_while_the_arm_is_still(backend: str):
    env = make_env(backend, reward=RewardConfig(still_arm_speed=0.2, smooth_rest_speed=0.05))
    ids = torch.arange(N)
    quaternion = horizontal_axis_quaternion(torch.tensor([[0.0, 1.0, 0.0]]).repeat(N, 1))
    resting = torch.cat([torch.tensor([0.3, 0.2, 0.0]).repeat(N, 1), quaternion, torch.zeros(N, 6)], dim=-1)
    outcomes = {}
    for name in ("hold", "swing"):
        env.reset(seed=0)
        state = resting.clone()
        state[:, 2] = env.task.object_shape[:, 0]  # on its side on the table
        env.sim.set_body_state(OBJECT, ids, state)
        hold = env.sim.action_of(env.sim.joint_pos())
        swing = torch.tensor([[1.0, 0.0, 0.0, 0.0, 0.0, 0.0]]).repeat(N, 1)  # pan away from the object
        rewards = [env.step(hold if name == "hold" else swing).reward for _ in range(15)]  # 0.3 s
        outcomes[name] = (rewards[-1], env.task.metrics(env.sim))
    hold_reward, hold_metrics = outcomes["hold"]
    swing_reward, swing_metrics = outcomes["swing"]
    assert torch.all(hold_metrics["object_rest"] == 1) and torch.all(swing_metrics["object_rest"] == 1)
    assert torch.all(hold_metrics["success"] == 1), "a still arm and a resting object succeed"
    assert torch.all(swing_metrics["success"] == 0), "a moving arm does not, though the object rests"
    assert torch.all(hold_reward - swing_reward > 0.5), "the rest reward pays only while the arm is still"
    env.close()


def test_a_simulator_failure_ends_the_episode_without_reward():
    env = make_env()
    env.reset(seed=0)
    task_reward = env.task.reward

    def reward_with_a_failure(sim, action):
        reward = task_reward(sim, action)
        reward[1] = float("nan")  # as a world whose physics went non-finite would give
        return reward

    env.task.reward = reward_with_a_failure
    result = env.step(torch.zeros(N, 6))
    assert result.reward[1] == 0 and result.reward.isfinite().all()
    assert result.truncated[1] and not result.terminated[1] and not result.truncated[0]
    episode = result.info["episode"]
    assert episode["sim_failed"].tolist() == [1.0] and episode["length"].tolist() == [1]
    env.close()


@pytest.mark.parametrize("backend", BACKENDS)
def test_hollow_cylinders_roll_out_slower(backend: str):
    """Pushed into a slide without spin, friction spins a cylinder up until it rolls at v0 / (1 + I / (m r^2)):
    2/3 of v0 for a solid one, 1/2 for a thin-walled tube."""
    env = make_env(backend)
    env.reset(seed=0)
    ids = torch.tensor([0, 1])
    size = torch.tensor([[0.03, 0.05, 0.0]] * 2)
    env.sim.set_body_size_and_mass(OBJECT, ids, size, torch.tensor([0.1, 0.1]), torch.tensor([0.0, 1.0]))
    axis = torch.tensor([[0.0, 1.0, 0.0]] * 2)  # across the push along x
    state = torch.cat(
        [torch.tensor([[0.25, 0.15, 0.03]] * 2), horizontal_axis_quaternion(axis), torch.tensor([[0.4, 0, 0]] * 2)], -1
    )
    env.sim.set_body_state(OBJECT, ids, torch.cat([state, torch.zeros(2, 3)], -1))
    for _ in range(25):  # 0.5 s: long enough to stop slipping
        env.sim.step()
    speed = env.sim.body_state(OBJECT)[:2, 7].cpu()
    torch.testing.assert_close(speed, torch.tensor([0.4 * 2 / 3, 0.4 / 2]), atol=0.03, rtol=0)
    env.close()


@pytest.mark.parametrize("backend", BACKENDS)
def test_low_contact_damping_bounces(backend: str):
    env = make_env(backend)
    env.reset(seed=0)
    ids = torch.tensor([0, 1])
    for name in (OBJECT, "table"):
        env.sim.set_contact_properties(name, ids, dampratio=torch.tensor([1.0, 0.3]))
    axis = torch.tensor([[0.0, 1.0, 0.0]] * 2)
    drop = torch.cat([torch.tensor([[0.3, 0.2, 0.10]] * 2), horizontal_axis_quaternion(axis), torch.zeros(2, 6)], -1)
    env.sim.set_body_state(OBJECT, ids, drop)
    landed = torch.zeros(2, dtype=torch.bool)
    rebound = torch.zeros(2)
    radius = env.task.object_shape[:2, 0].cpu()
    for _ in range(40):
        env.sim.step()
        height = env.sim.body_state(OBJECT)[:2, 2].cpu() - radius
        landed |= height < 0.002
        rebound = torch.where(landed, torch.maximum(rebound, height), rebound)
    drop = 0.10 - radius
    assert rebound[0] < 0.01 * drop[0], "critically damped contact barely bounces"
    assert rebound[1] > 0.05 * drop[1], "a damping ratio of 0.3 rebounds"
    env.close()


def test_spawn_options_aim_at_the_arm_and_keep_clear_of_its_base():
    spawn = SpawnConfig(
        radius_range=(0.015, 0.05), half_length_range=(0.02, 0.15), toward_arm_fraction=0.5, base_clearance=0.08
    )
    task = So101CatchRoll(spawn=spawn)
    env = TaskEnv(task, make_sim("mujoco", task.scene, 256, "cpu"), seed=0)
    env.reset(seed=0)
    state = env.sim.body_state(OBJECT)
    position, velocity = state[:, :2], state[:, 7:9]
    heading = torch.atan2(velocity[:, 1], velocity[:, 0])
    gap = So101CatchRoll._base_gap(position, heading, task.object_shape[:, 0], task.object_shape[:, 1])
    assert (gap >= 0.08 - 1e-4).all()
    to_base = torch.nn.functional.cosine_similarity(-position, velocity, dim=-1)
    far = position.norm(dim=-1) > 0.31  # beyond the usual spawn distance: only aimed starts
    assert far.sum() > 30 and (to_base[far] > math.cos(math.radians(16))).all()
    assert (env.sim.robot_contact_force(()) == 0).all(), "no start overlaps the robot"
    env.close()


def test_observed_size_is_noisy_and_mass_can_be_hidden():
    env = make_env(randomisation=RandomisationConfig(size_noise=0.1, observe_mass=False))
    env.reset(seed=0)
    true, observed = env.task.object_shape, env.task.observed_shape
    ratio = observed[:, :2] / true[:, :2]
    assert ((ratio - 1).abs() <= 0.1 + 1e-6).all() and ((ratio - 1).abs() > 1e-4).any()
    assert (observed[:, 2] == 0).all() and (true[:, 2] > 0).all()
    env.close()


def test_action_delay_holds_back_the_command():
    """One control step of delay: for that step the arm moves exactly as if it had been told to hold (env 2), then
    it follows the command."""
    env = make_env(spawn=SpawnConfig(start_noise=0.0))
    env.reset(seed=0)
    ids = torch.arange(N)
    delay = torch.zeros(N)
    delay[1] = env.sim.control_dt
    env.sim.set_action_delay(ids, delay)
    hold = env.sim.action_of(env.sim.joint_pos())
    command = hold + 0.3
    command[2] = hold[2]
    trajectory = []
    for _ in range(3):
        env.sim.set_action(command)
        env.sim.step()
        trajectory.append(env.sim.joint_pos())
    off_hold = [(q - q[2]).abs().sum(-1) for q in trajectory]  # each env's distance from the holding env
    assert off_hold[0][1] < 1e-6 < off_hold[0][0]
    assert off_hold[2][1] > 1e-4
    env.close()


def test_servo_response_scale_slows_the_response():
    env = make_env(spawn=SpawnConfig(start_noise=0.0))
    env.reset(seed=0)
    ids = torch.arange(N)
    scale = torch.ones(N, 6)
    scale[1] = 0.5
    env.sim.set_servo_response_scale(ids, scale, torch.ones(N, 6))
    start = env.sim.joint_pos()
    for _ in range(5):
        env.sim.set_action(env.sim.action_of(start) + 0.3)
        env.sim.step()
    moved = (env.sim.joint_pos() - start).abs().sum(-1)
    assert moved[1] < 0.6 * moved[0]
    env.close()


@pytest.mark.parametrize("backend", BACKENDS)
def test_sliding_friction_differs_per_env(backend: str):
    """A cylinder pushed along its own axis slides rather than rolls; it stops sooner on higher friction."""
    env = make_env(backend)
    env.reset(seed=0)
    ids = torch.arange(N)
    env.sim.set_body_size_and_mass(OBJECT, ids, torch.tensor([0.03, 0.05, 0.0]).repeat(N, 1), torch.full((N,), 0.1))
    env.sim.set_contact_properties("table", ids, friction=torch.tensor([0.1, 0.0, 0.0]).repeat(N, 1))
    friction = torch.tensor([0.2, 0.005, 3e-4]).repeat(N, 1)
    friction[1, 0] = 0.5
    env.sim.set_contact_properties(OBJECT, ids, friction=friction)
    axis = torch.tensor([[1.0, 0.0, 0.0]]).repeat(N, 1)
    state = torch.cat(
        [
            torch.tensor([0.0, 0.25, 0.03]).repeat(N, 1),
            horizontal_axis_quaternion(axis),
            torch.tensor([0.6, 0.0, 0.0]).repeat(N, 1),
            torch.zeros(N, 3),
        ],
        dim=-1,
    )
    env.sim.set_body_state(OBJECT, ids, state)
    env.sim.step()
    before = env.sim.body_state(OBJECT)[:, 7]
    for _ in range(5):  # 0.1 s: sliding decelerates at friction * g (noisy step to step, so averaged)
        env.sim.step()
    friction_seen = (before - env.sim.body_state(OBJECT)[:, 7]) / (9.81 * 0.1)
    torch.testing.assert_close(friction_seen[:2], torch.tensor([0.2, 0.5]), atol=0.05, rtol=0)
    env.close()


def test_object_delay_shows_an_older_state():
    """With the object observed two control steps late, the observed position is where it was two steps ago."""
    env = make_env(randomisation=RandomisationConfig(object_delay=(0.04, 0.04)))
    task = env.task
    j = task.num_joints
    positions = [env.reset(seed=0)["policy"][:, 3 * j + 3 : 3 * j + 6]]
    true = [env.sim.body_state(OBJECT)[:, :3]]
    hold = env.sim.action_of(env.sim.joint_pos())
    for _ in range(4):
        positions.append(env.step(hold).obs["policy"][:, 3 * j + 3 : 3 * j + 6])
        true.append(env.sim.body_state(OBJECT)[:, :3])
    torch.testing.assert_close(positions[4], true[2], atol=1e-6, rtol=0)
    torch.testing.assert_close(positions[1], true[0], atol=1e-6, rtol=0)  # no older state yet: the reset one
    assert (positions[4] - true[4]).norm(dim=-1).max() > 1e-3
    env.close()


def test_randomisation_off_draws_the_same_episodes():
    """Randomisation draws nothing when off, so fixed-seed evaluations keep their episodes."""
    plain = make_env()
    explicit = make_env(
        randomisation=RandomisationConfig(action_delay=(0.0, 0.0), servo_response_scale=0.0, joint_offset=0.0)
    )
    torch.testing.assert_close(plain.reset(seed=3)["policy"], explicit.reset(seed=3)["policy"])
    plain.close()
    explicit.close()
