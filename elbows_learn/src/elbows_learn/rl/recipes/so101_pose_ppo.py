"""PPO on elbows_sim's `so101_pose`: drive every joint of the SO-101 to a random target pose, from state.

The first policy meant for the real arm: its observation (joint positions, velocities and the target)
is all robotd reports, so `elbows-so101-pose` can run it on the robot (see `elbows_learn.deploy`).

    uv run elbows-learn train so101_pose_ppo
"""

from ..ppo import PPOConfig
from .base import Recipe

SO101_POSE_PPO = Recipe(
    name="so101_pose_ppo",
    deployment_adapter="so101_pose",
    task="so101_pose",
    description="SO-101 to a random joint pose, from state, with the servos as robotd drives them.",
    num_envs=64,
    # The servos' fitted response (~1 Hz, underdamped) and robotd's 1 rad/s cap: policies trained on the stock
    # servo model oscillate on the robot. Episodes are 4 s, since the real servos take longer to arrive.
    # The policy observes its previous action, so an action-rate penalty (task arg) is learnable.
    task_kwargs={"actuators": "actuators_robotd.toml", "max_episode_steps": 200, "observe_previous_action": True},
    ppo=PPOConfig(
        total_steps=5_000_000,
        rollout_steps=32,
        epochs=5,
        minibatches=4,
        lr=3e-4,
        gamma=0.99,
        hidden=(128, 128),
        init_log_std=-1.0,  # actions are target positions; start with modest exploration
        eval_every=120,  # ~20 evaluations over the run
        patience=8,  # stop after ~1M steps without a better evaluation
    ),
)

SO101_POSE_PPO_SMOKE = Recipe(
    name="so101_pose_ppo_smoke",
    deployment_adapter="so101_pose",
    task="so101_pose",
    description="Pipeline smoke test: 50k steps, short episodes. Does not solve the task.",
    num_envs=16,
    task_kwargs={"max_episode_steps": 50},
    eval_episodes=4,
    ppo=PPOConfig(total_steps=50_000, hidden=(64, 64), init_log_std=-1.0),
)
