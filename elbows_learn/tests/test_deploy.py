"""Deploy controllers: the robot's joints give the sim's observation; goals and steps are checked."""

import dataclasses

import numpy as np
import pytest
import torch
from elbows_learn.deploy.joints import JointObservation, limit_step
from elbows_learn.deploy.so101_pose import So101PoseController, load_so101_pose
from elbows_learn.recipes import RECIPES
from elbows_learn.rl import MLPPolicy
from elbows_learn.rl.ppo import ActorCritic
from elbows_sim.tasks import So101Pose

from elbows_sim import TASKS, TaskEnv, make_sim


def save_checkpoint(tmp_path, recipe_name="so101_pose_ppo_smoke"):
    recipe = RECIPES[recipe_name]
    task = TASKS[recipe.task](**recipe.task_kwargs)
    env = TaskEnv(task, make_sim("mujoco", task.scene, num_envs=1))
    obs_dim = env.spec.observations["policy"].shape[0]
    action_dim = env.spec.action_dim
    env.close()
    torch.manual_seed(0)
    path = tmp_path / "policy.pt"
    MLPPolicy(ActorCritic(obs_dim, action_dim, (16,))).save(path, recipe=recipe.to_dict())
    return path


def test_loads_legacy_pose_checkpoint(tmp_path):
    assert isinstance(load_so101_pose(save_checkpoint(tmp_path)), So101PoseController)
    with pytest.raises(ValueError, match="deployment contract"):
        load_so101_pose(save_checkpoint(tmp_path, "so101_dance_ppo_smoke"))


def test_observation_matches_the_sims(tmp_path):
    controller = load_so101_pose(save_checkpoint(tmp_path))
    task = So101Pose(**controller.sim_kwargs)
    env = TaskEnv(task, make_sim("mujoco", task.scene, num_envs=1))
    env.reset(seed=3)
    controller.task.target.copy_(env.task.target)
    positions = env.sim.joint_pos()
    env.sim.set_joint_state(torch.tensor([0]), positions, torch.zeros_like(positions))
    joints = JointObservation(positions[0].numpy(), np.zeros(len(controller.joints), dtype=np.float32))
    torch.testing.assert_close(controller.observe(joints)["policy"], env.task.observe(env.sim)["policy"])


def test_goals_are_checked(tmp_path):
    controller = load_so101_pose(save_checkpoint(tmp_path))
    controller.set_goal([0, -45, 20, 40, 0, 10], seed=0)
    np.testing.assert_allclose(np.degrees(controller.goal_pose()), [0, -45, 20, 40, 0, 10], atol=1e-4)
    with pytest.raises(ValueError, match="needs 6 angles"):
        controller.set_goal([0, 0, 0], seed=0)
    with pytest.raises(ValueError, match="outside"):
        controller.set_goal([400, 0, 0, 0, 0, 0], seed=0)
    with pytest.raises(ValueError, match="goal cone"):
        controller.set_goal([0, -30, 30, 60, 0, 10], seed=0)  # gripper too low
    controller.set_goal(None, seed=1)
    assert np.all(controller.goal_pose() >= controller.lower)


def test_targets_stay_in_range_and_steps_are_limited(tmp_path):
    controller = load_so101_pose(save_checkpoint(tmp_path))
    controller.set_goal(None, seed=0)
    commanded = np.zeros(len(controller.joints), dtype=np.float32)
    for _ in range(5):
        joints = JointObservation(commanded, np.zeros_like(commanded))
        targets = controller.compute_action(joints)
        assert np.all(targets >= controller.lower)
        assert np.all(targets <= controller.upper)
        limited = limit_step(targets, commanded, 0.02)
        assert np.all(np.abs(limited - commanded) <= 0.02 + 1e-6)
        commanded = limited


def test_deadband_holds_each_joint_with_hysteresis(tmp_path):
    controller = load_so101_pose(save_checkpoint(tmp_path), deadband=np.radians(2.0))
    controller.set_goal([0, -45, 20, 40, 0, 10], seed=0)
    goal = controller.goal_pose()
    still = np.zeros_like(goal)
    offsets = np.radians([1.5, 1.5, 1.5, 1.5, 1.5, 30.0])  # the gripper is still far away
    targets = controller.compute_action(JointObservation(goal + offsets, still))
    np.testing.assert_allclose(targets[:5], goal[:5])
    assert list(controller.holding_goal) == [True] * 5 + [False]
    offsets[0] = np.radians(3.0)  # drifted, but within twice the deadband: still held
    controller.compute_action(JointObservation(goal + offsets, still))
    assert controller.holding_goal[0]
    offsets[0] = np.radians(5.0)
    controller.compute_action(JointObservation(goal + offsets, still))
    assert not controller.holding_goal[0]


def test_previous_action_observation_matches_the_sims(tmp_path):
    recipe = RECIPES["so101_pose_ppo_smoke"]
    task_kwargs = {**recipe.task_kwargs, "observe_previous_action": True}
    task = TASKS[recipe.task](**task_kwargs)
    env = TaskEnv(task, make_sim("mujoco", task.scene, num_envs=1))
    obs_dim = env.spec.observations["policy"].shape[0]
    assert obs_dim == 4 * env.spec.action_dim
    torch.manual_seed(0)
    path = tmp_path / "policy.pt"
    saved = dataclasses.replace(recipe, task_kwargs=task_kwargs)
    MLPPolicy(ActorCritic(obs_dim, env.spec.action_dim, (16,))).save(path, recipe=saved.to_dict())
    env.close()

    controller = load_so101_pose(path)
    task = So101Pose(**controller.sim_kwargs)
    env = TaskEnv(task, make_sim("mujoco", task.scene, num_envs=1))
    env.reset(seed=3)
    controller.task.target.copy_(env.task.target)
    positions = env.sim.joint_pos()
    controller.begin(positions[0].numpy())
    # After a reset the sim's previous action holds the start pose, as `begin` does.
    torch.testing.assert_close(controller.previous_action, env.task.previous_action)
    joints = JointObservation(positions[0].numpy(), env.sim.joint_vel()[0].numpy())
    torch.testing.assert_close(controller.observe(joints)["policy"], env.task.observe(env.sim)["policy"])
    controller.compute_action(joints)
    assert not torch.equal(controller.previous_action, env.task.previous_action)  # now the policy's own action


def test_hardware_controller_never_imports_a_simulator(tmp_path):
    """Exercise loading, goal sampling and inference in a fresh simulator-free process."""
    import subprocess
    import sys

    checkpoint = save_checkpoint(tmp_path)
    script = """
import sys
import importlib.abc
class NoSimulator(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'mujoco', 'mujoco_warp', 'warp', 'isaaclab', 'isaacsim'}:
            raise AssertionError(f"hardware deployment imported {fullname}")
sys.meta_path.insert(0, NoSimulator())
import numpy as np
from elbows_learn.deploy.joints import JointObservation
from elbows_learn.deploy.so101_pose import load_so101_pose
controller = load_so101_pose(sys.argv[1])
controller.set_goal(None, seed=5)
positions = controller.goal_pose()
controller.begin(positions)
targets = controller.compute_action(JointObservation(positions, np.zeros_like(positions)))
assert np.isfinite(targets).all()
"""
    subprocess.run([sys.executable, "-c", script, str(checkpoint)], check=True)


@pytest.mark.parametrize("actuators", [None, "actuators_robotd.toml"])
def test_deployment_action_mapping_matches_sim(tmp_path, actuators):
    recipe = dataclasses.replace(RECIPES["so101_pose_ppo_smoke"], task_kwargs={"actuators": actuators})
    task = TASKS[recipe.task](**recipe.task_kwargs)
    env = TaskEnv(task, make_sim("mujoco", task.scene, num_envs=1))
    path = tmp_path / "policy.pt"
    MLPPolicy(ActorCritic(env.spec.observations["policy"].shape[0], env.spec.action_dim, (16,))).save(
        path, recipe=recipe.to_dict()
    )
    controller = load_so101_pose(path)
    actions = torch.rand((64, env.spec.action_dim), generator=torch.Generator().manual_seed(1)) * 3 - 1.5
    targets = controller.mapping.target_of(actions)
    torch.testing.assert_close(targets, env.sim.target_of(actions))
    torch.testing.assert_close(controller.mapping.action_of(targets), env.sim.action_of(targets))
    env.close()


def test_deployment_sim_validation(tmp_path):
    from elbows_learn.deploy.so101_pose.sim import validate_in_sim

    controller = load_so101_pose(save_checkpoint(tmp_path))
    result = validate_in_sim(controller, episodes=1, seed=0, max_step=0.02)
    assert 0 <= result["success"] <= 1


def test_deployment_contract_does_not_select_by_training_task(tmp_path):
    path = save_checkpoint(tmp_path)
    policy, _ = MLPPolicy.load(path)
    metadata = RECIPES["so101_pose_ppo_smoke"].checkpoint_metadata()
    metadata["recipe"]["task"] = "a_mixture_of_scenes_and_goals"
    policy.save(path, **metadata)
    controller = load_so101_pose(path)
    controller.set_goal(None, seed=1)
    assert len(controller.joints) == 6
    # Inference also works with no training recipe at all.
    policy.save(path, deployment=metadata["deployment"])
    assert isinstance(load_so101_pose(path), So101PoseController)


def test_pose_adapter_rejects_incompatible_contract(tmp_path):
    path = save_checkpoint(tmp_path)
    policy, _ = MLPPolicy.load(path)
    policy.save(path, deployment={"adapter": "cartesian_velocity", "config": {}})
    with pytest.raises(ValueError, match="adapter"):
        load_so101_pose(path)
    policy.save(path, deployment={"adapter": "so101_pose", "config": {"observe_previous_action": True}})
    with pytest.raises(ValueError, match="dimensions"):
        load_so101_pose(path)
