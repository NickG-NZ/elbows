"""PPO on elbows_sim's `so101_catch_roll`: stop a rolling cylinder of random size and mass before it falls off the
table, from privileged state (exact object pose, velocity, size and mass). A state teacher for later vision
students; the arm moves as robotd drives it (the task's default actuators). Plan and results:
.notes/research/rl-policies.md.

    uv run elbows-learn train so101_catch_roll_ppo
"""

import dataclasses

from elbows_sim.tasks.so101_catch_roll import RandomisationConfig, RewardConfig, SpawnConfig

from ...perception.tracker import TrackerConfig
from ..ppo import PPOConfig
from ..wrappers import TrackingNoise
from .base import Recipe

SO101_CATCH_ROLL_PPO = Recipe(
    name="so101_catch_roll_ppo",
    task="so101_catch_roll",
    description="SO-101 stops a rolling cylinder (random size, mass, speed) from privileged state.",
    num_envs=128,
    eval_episodes=128,
    ppo=PPOConfig(
        total_steps=30_000_000,
        rollout_steps=32,
        epochs=5,
        minibatches=4,
        lr=3e-4,
        gamma=0.99,
        hidden=(256, 256),
        init_log_std=-1.0,  # actions are target positions; start with modest exploration
        eval_every=50,  # ~200k steps
        patience=15,  # stop after ~3M steps without a better evaluation
    ),
)

# v1 saved objects but often left them moving just above the rest threshold (0.03 m/s) when its 3 s episodes ended.
# v2 rewards slowing them smoothly and gives them 4 s to settle.
_V2_REWARD = RewardConfig(smooth_rest_speed=0.05)
SO101_CATCH_ROLL_PPO_V2 = Recipe(
    name="so101_catch_roll_ppo_v2",
    task="so101_catch_roll",
    description="so101_catch_roll_ppo with a smooth rest reward and 4 s episodes.",
    num_envs=128,
    eval_episodes=128,
    task_kwargs={"max_episode_steps": 200, "reward": _V2_REWARD},
    ppo=SO101_CATCH_ROLL_PPO.ppo,
)

# v1 never touched the object in half its falls, and its action noise had collapsed (std 0.37 -> 0.17) with no
# entropy bonus. v3 is v2 plus potential-based approach shaping toward where the object is about to be (off near the
# object and once it rests) and an entropy bonus.
_V3_REWARD = dataclasses.replace(_V2_REWARD, approach_reward=10.0)
SO101_CATCH_ROLL_PPO_V3 = Recipe(
    name="so101_catch_roll_ppo_v3",
    task="so101_catch_roll",
    description="so101_catch_roll_ppo_v2 with approach shaping toward the object's lead point and an entropy bonus.",
    num_envs=128,
    eval_episodes=128,
    task_kwargs={"max_episode_steps": 200, "reward": _V3_REWARD},
    ppo=dataclasses.replace(SO101_CATCH_ROLL_PPO.ppo, ent_coef=0.005),
)

# v3 fixed the left side but the right became its weak side, its action std grew from 0.37 to 0.78 under the entropy
# bonus, and the arm touched the table in 36% of steps (median 10 N, up to 190 N). v4 trains on mirror images too,
# cuts the entropy bonus to 0.001, and charges for the robot's contact force with anything but the object.
_V4_REWARD = dataclasses.replace(_V3_REWARD, contact_penalty=0.2)
SO101_CATCH_ROLL_PPO_V4 = Recipe(
    name="so101_catch_roll_ppo_v4",
    task="so101_catch_roll",
    description="so101_catch_roll_ppo_v3 with mirror augmentation, a smaller entropy bonus and a contact penalty.",
    num_envs=128,
    eval_episodes=128,
    task_kwargs={"max_episode_steps": 200, "reward": _V4_REWARD},
    ppo=dataclasses.replace(SO101_CATCH_ROLL_PPO_V3.ppo, ent_coef=0.001, mirror=True),
)

# v4 stops 89% of objects but keeps swinging the arm once they rest (1.9 rad/s on average, faster than 1 rad/s in 65%
# of those steps) and sets 17% of rested objects moving again. v5 charges for joint speed as the object settles.
_V5_REWARD = dataclasses.replace(_V4_REWARD, settle_penalty=0.1)
SO101_CATCH_ROLL_PPO_V5 = Recipe(
    name="so101_catch_roll_ppo_v5",
    task="so101_catch_roll",
    description="so101_catch_roll_ppo_v4 with a penalty for arm motion once the object is at rest.",
    num_envs=128,
    eval_episodes=128,
    task_kwargs={"max_episode_steps": 200, "reward": _V5_REWARD},
    ppo=SO101_CATCH_ROLL_PPO_V4.ppo,
)

# Domain randomisation for the SO-101 rig: measured values plus a small margin. Sources in
# .notes/research/rl-policies.md (v6).
SO101_RIG_RANDOMISATION = RandomisationConfig(
    # State age (robotd publishes at 100 Hz) + plan applied at robotd's next 100 Hz cycle + USB: ~2-22 ms measured.
    action_delay=(0.005, 0.03),
    # A 30 FPS camera tracker: frame age up to 33 ms + ~5 ms delivery measured; exposure and USB not yet measured.
    object_delay=(0.02, 0.08),
    # Per-joint fitted responses span 6.7-9.7 rad/s and damping 0.40-0.80, from one 10 s recording.
    servo_response_scale=0.2,
    # Backlash and calibration: readings shift by about a degree with load direction.
    joint_offset=0.025,
    # A smooth cylinder (plastic, glass, aluminium) on the desk, and printed PLA against it.
    object_friction=(0.2, 0.5),
    object_rolling_friction=(1e-4, 4e-4),
    robot_friction=(0.25, 0.5),
    # The printed gripper's designed-in compliance: softer jaw contacts, uncharacterised.
    gripper_timeconst=(0.02, 0.05),
)

# v5 holds the arm much stiller once the object rests (0.7 rad/s against 1.9) but leans the gripper on the table to do
# it (non-object contact in 52% of steps, against 1%). v6 raises the contact penalty so leaning stops paying, and
# trains under the rig's randomisation, toward a first test on the arm.
SO101_CATCH_ROLL_PPO_V6 = Recipe(
    name="so101_catch_roll_ppo_v6",
    task="so101_catch_roll",
    description="so101_catch_roll_ppo_v5 with a larger contact penalty, under the SO-101 rig's domain randomisation.",
    num_envs=128,
    eval_episodes=128,
    task_kwargs={
        "max_episode_steps": 200,
        "reward": dataclasses.replace(_V5_REWARD, contact_penalty=0.5),
        "randomisation": SO101_RIG_RANDOMISATION,
    },
    ppo=SO101_CATCH_ROLL_PPO_V5.ppo,
)

# v6 reached 69-75% at rest under the randomisation across three seeds, below v4's 83% there without training under it,
# and 51-64% at nominal friction, which lies outside v6's object friction range. v7 tests whether v4's reward keeps its
# success under the randomisation: no settle penalty, the contact penalty back to 0.2, and object sliding friction
# widened to include the nominal 0.8.
SO101_CATCH_ROLL_PPO_V7 = Recipe(
    name="so101_catch_roll_ppo_v7",
    task="so101_catch_roll",
    description="so101_catch_roll_ppo_v4 under the SO-101 rig's domain randomisation, object friction widened to 0.2-1.0.",
    num_envs=128,
    eval_episodes=128,
    task_kwargs={
        "max_episode_steps": 200,
        "reward": _V4_REWARD,
        "randomisation": dataclasses.replace(SO101_RIG_RANDOMISATION, object_friction=(0.2, 1.0)),
    },
    ppo=SO101_CATCH_ROLL_PPO_V4.ppo,
)

# v7 stopped no better than v6 (55-75% at rest under the randomisation) and kept swinging its arm once the object
# rested (2.2-4.3 rad/s). Every randomised run had been cut off by the plateau rule while still improving. v8 makes
# stillness the objective: the rest reward and success need the arm still (0.2 rad/s scale) and touching nothing but
# the object, wherever it ends. It runs the full 20M steps, choosing its best evaluation, with no plateau stop.
SO101_CATCH_ROLL_PPO_V8 = Recipe(
    name="so101_catch_roll_ppo_v8",
    task="so101_catch_roll",
    description="so101_catch_roll_ppo_v7 with stillness as the objective: object at rest and arm still, 20M steps.",
    num_envs=128,
    eval_episodes=128,
    task_kwargs={**SO101_CATCH_ROLL_PPO_V7.task_kwargs, "reward": dataclasses.replace(_V4_REWARD, still_arm_speed=0.2)},
    ppo=dataclasses.replace(SO101_CATCH_ROLL_PPO_V7.ppo, total_steps=20_000_000, patience=None),
)

# v8 stops 87-89% of rolls on Warp, but of one size range (radius 2-4 cm, half-length 3-7 cm, 30-300 g), while the
# real test objects (a water bottle, a tape roll) fall outside it. Goal (Nick): stop any rolling cylinder. v9 widens
# the shapes (radius 1.5-5 cm, half-length 2-15 cm, 20-800 g log-uniform, solid to thin-walled), sends 30% of rolls
# at the arm from the far side, makes contacts bouncy (restitution up to ~0.3), and gives the policy only what a
# real robot would know: size with 10% error, no mass. Trained on Warp: 16k worlds, no mirror augmentation,
# learning rate adapted to a KL target of 0.01, 40 minutes (`.notes/research/rl-policies.md`, Warp grid).
SO101_CATCH_ROLL_PPO_V9 = Recipe(
    name="so101_catch_roll_ppo_v9",
    task="so101_catch_roll",
    description="so101_catch_roll_ppo_v8 over any rolling cylinder, rolls at the arm, bounces; on Warp.",
    num_envs=16384,
    backend="mjwarp",
    eval_episodes=128,
    task_kwargs={
        **SO101_CATCH_ROLL_PPO_V8.task_kwargs,
        "spawn": SpawnConfig(
            radius_range=(0.015, 0.05),
            half_length_range=(0.02, 0.15),
            mass_range=(0.02, 0.8),
            log_mass=True,
            hollowness=(0.0, 1.0),
            toward_arm_fraction=0.3,
            base_clearance=0.08,
        ),
        "randomisation": dataclasses.replace(
            SO101_CATCH_ROLL_PPO_V8.task_kwargs["randomisation"],
            contact_dampratio=(0.3, 1.0),
            size_noise=0.1,
            observe_mass=False,
        ),
    },
    ppo=dataclasses.replace(
        SO101_CATCH_ROLL_PPO_V8.ppo,
        total_steps=20_000_000_000,
        lr=1e-3,
        desired_kl=0.01,
        target_kl=None,
        mirror=False,
        max_minutes=40,
        eval_every=20,
    ),
)

SO101_CATCH_ROLL_PPO_SMOKE = Recipe(
    name="so101_catch_roll_ppo_smoke",
    task="so101_catch_roll",
    description="Pipeline smoke test: 50k steps. Does not solve the task.",
    num_envs=16,
    eval_episodes=8,
    ppo=PPOConfig(total_steps=50_000, hidden=(64, 64), init_log_std=-1.0, eval_every=40),
)

# v9 succeeded in 53% of simulated episodes through the real controller (rendered frames, segmenter v1, the camera
# tracker), against 73% with a perfect segmenter and ~88% with exact state: detection jitter reads as object velocity
# and the policy never settles. v10 observes what the robot's tracker reports, fed by simulated detections
# (`rl/wrappers/tracked_object.py`): 30 FPS frames, per-frame and per-episode position error, outliers, missed frames,
# detections shifted and missed near the gripper. The object delay becomes the detection latency alone (20-60 ms),
# since the wrapper adds each frame's age.
SO101_CATCH_ROLL_PPO_V10 = dataclasses.replace(
    SO101_CATCH_ROLL_PPO_V9,
    name="so101_catch_roll_ppo_v10",
    description="so101_catch_roll_ppo_v9 observing the object through the camera tracker, with detection noise.",
    task_kwargs={
        **SO101_CATCH_ROLL_PPO_V9.task_kwargs,
        "randomisation": dataclasses.replace(
            SO101_CATCH_ROLL_PPO_V9.task_kwargs["randomisation"], object_delay=(0.02, 0.06)
        ),
    },
    wrapper="tracked_object",
    wrapper_kwargs={"noise": TrackingNoise(), "tracker": TrackerConfig()},
)

# v10 stops 79% of rolls through the simulated tracker (v9: 48%), but only 30% on exact state, and end to end with
# rendered frames 57% with segmenter v1 (v9: 53%) and just 33% with a perfect segmenter (v9: 73%): it fits the
# trained noise, not the object. v11 varies the observation as classifier-free guidance drops its conditioning
# (Nick): a quarter of episodes see the exact delayed state, the rest the tracker with every detection error scaled by
# 0-1.5 per episode, so one policy must work from clean to worse-than-trained detections, not told which it has.
SO101_CATCH_ROLL_PPO_V11 = dataclasses.replace(
    SO101_CATCH_ROLL_PPO_V10,
    name="so101_catch_roll_ppo_v11",
    description="so101_catch_roll_ppo_v10 with exact-state episodes and detection noise scaled 0-1.5 per episode.",
    wrapper_kwargs={
        "noise": TrackingNoise(exact_fraction=0.25, scale=(0.0, 1.5)),
        "tracker": TrackerConfig(),
    },
)
