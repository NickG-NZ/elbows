# RL policies from vision

Can we train a manipulation policy with RL on top of a pretrained vision backbone, starting from behavior cloning (BC) where that helps? This tests hypothesis 2 in the [overview](overview.md): RL in a good simulator lets robots discover better strategies. It also practises RL post-training of a pretrained policy.

The core strategy is to **bootstrap RL from human videos**: a video of a person doing a task sets up the sim
environment and gives RL its starting motion, and RL does the rest (see [Strategy](#strategy-bootstrap-rl-from-human-videos)).
Everything else in this note, from privileged teachers to vision students, is the RL half of that pipeline.

Status (2026-12-18): privileged-state PPO teachers for `so101_catch_roll` trained (run 1, v2-v7; results below).
v4 is the best: 89% at rest, 7% fell, almost no table contact; 83% under the rig's domain randomisation. v5's
settle penalty calmed the arm but cost success; v6 (v5 under randomisation, 3 seeds) reached 69-75% under it, v7 (v4's
reward under randomisation) 55-75%. Every randomised run was stopped early by the plateau rule while still improving.
v8 (stillness as the objective) is ready. Catch-roll now runs on MuJoCo Warp, 16-30x the laptop's CPU throughput on
one L4 (see [Training throughput](#training-throughput-cpu-modal-and-mujoco-warp-2026-12-1718)); a grid of world
counts and KL targets is next. No vision student yet.

Code:
- Task and scene: `elbows_sim/src/elbows_sim/tasks/so101_catch_roll.py`, `scenes/arm_tabletop_roll.xml`; per-env
  object size and mass in `backends/mujoco_bodies.py`.
- Training: generic PPO in `elbows_learn/src/elbows_learn/rl/`; recipes `so101_catch_roll_ppo`, `_v2` to `_v8` and `_smoke` in
  `elbows_learn/src/elbows_learn/rl/recipes/so101_catch_roll_ppo.py`. `elbows-learn train --ppo FIELD=VALUE` overrides
  PPO settings (e.g. `desired_kl`, `max_minutes`).
- Simulators: MuJoCo CPU (`backends/mujoco_cpu.py`, threaded) and MuJoCo Warp (`backends/mjwarp.py`,
  `mjwarp_fields.py`, `mjwarp_servos.py`). Modal launchers: `elbows_learn/scripts/rl_modal_train.py` (CPU containers,
  one per seed) and `elbows_learn/scripts/mjwarp_modal.py` (an L4 per run, benchmark or train).
- Runs (local): `runs/catch_roll/` (`cpu_v1-v7/`: the CPU runs and their evaluations; `warp_v8_grid/`: the v8 Warp
  grid and no-mirror run; `warp_v9/`). Evaluation and example videos:
  `elbows_learn/scripts/so101_catch_roll/`.
- Vision students and generalist object-conditioned policies will go in `elbows_learn/src/elbows_learn/reactive/`
  alongside the other reactive models. RL recipes live in `rl/recipes/`; where non-RL recipes go is open.

Overlaps the [System 1](system-1.md) stabilization goal: catching a rolling cylinder is one of its examples. Next tasks (falling pole, coffee carrying, moving targets, strikes) are in [reactive-tasks.md](reactive-tasks.md).

## Strategy: bootstrap RL from human videos

Set by Nick on 2026-12-16. This is a core part of the plan, not a side direction:

1. **Video to sim.** A video of a person doing the task defines the sim environment: the scene, the objects and how
   they move.
2. **Video to a starting policy.** RL starts by imitating the person's motion, retargeted to the robot.
3. **RL does most of the learning.** Imitation only provides the starting point. RL in sim then finds the strategy the
   robot can actually execute, which may differ from the human's.

This joins hypothesis 3 in the [overview](overview.md) (people demonstrating with their own hands, without
teleoperation, especially for fast maneuvers) with hypothesis 6 (most learning comes from RL, not BC). The work so far
builds the RL half on hand-written tasks: privileged teachers (`so101_catch_roll`), then vision students and
sim-to-real. Judge each piece by whether it will work when the task, scene and starting motion come from a video.

## How vision RL post-training is usually done

This survey is from memory, current to about mid-2026. Verify papers and numbers before relying on them.

**On the physical robot.** This is where most real-world gains for vision manipulation policies have come from.

- **HIL-SERL** (Luo et al., 2024): off-policy RL (RLPD) on a pretrained ImageNet ResNet encoder, warm-started from about 20–30 demos. A human intervenes with a SpaceMouse during rollouts, and an image classifier gives the reward. It reached near-100% success on assembly and cable routing in about 1–2.5 h of robot time per task.
- **π\*0.6 / Recap** (Physical Intelligence, late 2025): a learned value function scores real deployments and human corrections. The VLA is trained on that data, conditioned on how good each action was. This is closer to offline RL than online exploration.
- **Steering a frozen base policy:** DSRL learns the input noise of a diffusion or flow policy such as π0. Residual RL (ResiP, Policy Decorator) learns small corrections added to the base policy's actions. Both are sample-efficient enough for real hardware.
- **What makes it hard:** resets between episodes, rewards from images, safety and wall-clock time. Every method above starts from demos or BC.

**In sim, then sim-to-real.**

- **Privileged teacher, vision student.** This is the dominant pattern when the policy needs vision. RL trains a teacher from full sim state at physics speed. The teacher is then distilled into an image-based student by supervised learning and DAgger, with rendering, lighting and textures randomized. Examples include NVIDIA's dexterity work (DextrAH-RGB).
- **RL directly from pixels.** It works in sim. Transfer depends on domain randomization or real-to-sim reconstruction of the actual workspace (RialTo, SplatSim). Photoreal rendering helps, but it hasn't been enough on its own.
- **RL fine-tuning of VLAs in sim.** SimpleVLA-RL, RL4VLA, VLA-RL and RLinf run PPO or GRPO on OpenVLA or π0 in LIBERO or ManiSkill. They report large in-sim gains. Real-world transfer is thinly shown so far.

**Inside learned world models.** A video world model stands in for the simulator. So far this is used mostly for evaluation, and RL inside it is early research. It is closest to the [latent video-action project](latent-video-action.md).

## Rendering is the bottleneck

On 2026-12-09, CPU MuJoCo on the M-series Mac ran 32 envs on one core:

| Task | Physics only | Physics + render, 64–128 px |
|---|---|---|
| `reach` (2-link arm, `top` camera) | ~50k steps/s | ~350 frames/s |
| `so101_pose` | ~10k steps/s | ~55 frames/s |

Resolution barely mattered: per-call overhead dominates. `MujocoSim.render` draws one env at a time, and the MJX backend falls back to it. End-to-end pixel PPO usually needs 5–20M frames. That is about 4–16 h on `reach` and days on the SO-101. Fixes are one renderer per process on a Linux GPU, or a GPU batch renderer behind `Sim.render` (Madrona-MJX, MuJoCo Warp, or Isaac tiled cameras).

A privileged teacher avoids most of this. It trains on physics alone, and distilling it into a vision student needs about 10⁵–10⁶ rendered frames.

## Backbone options

Parameter counts are approximate. Check them against the model cards.

| Backbone | Params | Output at 128 px | Pretraining | End-to-end RL? |
|---|---|---|---|---|
| ResNet-18 | 11.7M | 4×4×512 map | ImageNet labels | Yes, with GroupNorm in place of BatchNorm. Cheapest. |
| DINOv3 ConvNeXt-T | ~29M | 4×4×768 map | Distilled from DINOv3 7B | Yes. A conv net, so the cleanest comparison with ResNet-18. |
| DINOv3 ViT-S/16 (S+ ~29M) | ~21M | 64 patch tokens + CLS | Self-supervised | Probably. ViTs are touchy under PPO, so start frozen or at a low learning rate. |
| DINOv3 ViT-B/16 | ~86M | 64 tokens | Self-supervised | Frozen only, realistically. |
| DINOv3 ViT-L / H+ / 7B | ~300M / ~840M / 6.7B | | Self-supervised | No. Too slow per control step. |
| Wan2.1 VAE encoder | ~127M for the whole VAE | 4× temporal, 8×8 spatial, 16 channels | Pixel reconstruction | Frozen only. Heavy compute per pixel. |
| Wan2.2 VAE encoder | similar | 4× temporal, 16×16 spatial, 48 channels | Pixel reconstruction | Frozen only. Mirror's latent space. |
| Wan DiT 2.1 / 2.2 | 1.3B / 5B / 14B (A14B MoE) | | Video diffusion | No. A planner, not a policy encoder. |

Notes:

- **DINO vs ImageNet features.** In manipulation work, DINO-style features usually beat ImageNet labels when frozen. The gap shrinks once fine-tuned. ConvNeXt-T tests this with almost no architecture change.
- **DINOv3 resolution.** DINOv3 was trained at high resolution with 16 px patches. Use 128–160 px input. At 64–96 px it sees only 16–36 tokens, which is out of distribution.
- **DINOv3 licence.** The weights are gated on Hugging Face under Meta's own licence. Accept it once and keep the token in Doppler.
- **Wan VAE.** Its latents keep pixel detail but aren't semantic. It encodes frames in groups of four, so the policy acts on clips. Its value here is the link to the latent video-action project: an RL policy on frozen Wan latents takes its inputs directly in a Wan planner's latent space.

## Plan

Start on `reach` from pixels. It trains from state in about a minute, so it isolates the vision question. Move to the SO-101 once rendering is fast enough.

1. **State teacher.** PPO from state, as in the existing `reach_ppo` recipe.
2. **Vision student.** Encoder plus a small head (spatial softmax or MLP), with joint state as an extra input. Use a random-shift augmentation each step (from DrQ). Distill from the teacher with BC, then DAgger.
3. **End-to-end comparison arm.** Start from BC on teacher demos, then PPO through the encoder with an asymmetric critic: the actor sees pixels, the critic sees privileged state. A decaying BC loss keeps early RL from erasing the warm start. A fine-tuned backbone trains at about 10× lower learning rate than the head.
4. **Bootstrap from human video.** Replace the hand-written task and the teacher's from-scratch start with a sim
   environment and an imitated starting motion taken from a video ([Strategy](#strategy-bootstrap-rl-from-human-videos)).
5. **Hardware stage, later.** HIL-SERL-style or residual RL on top of the sim-trained or BC policy, with an image-classifier reward. Every real rollout needs Nick present.

Code would go in `elbows_learn/rl/` (encoder-agnostic actor-critic, image rollout buffer, BC and DAgger losses), with a pixel observation option on `Reach` and new recipes.

## Ablations

Run all of them on pixel `reach`, scored by eval success rate and frames to reach it.

| Question | Comparison |
|---|---|
| Does RL through the encoder add anything beyond distillation? | DAgger student vs BC → PPO end to end |
| Which pretrained features help? | ResNet-18 vs DINOv3 ConvNeXt-T vs DINOv3 ViT-S/16 vs frozen Wan2.2 VAE |
| Freeze or fine-tune? | Scratch / frozen / fine-tuned for ResNet-18. Frozen / fine-tuned for each DINOv3 backbone. |
| Does the BC warm start matter? | PPO from scratch vs BC → PPO |

## Results: privileged-state teacher on `so101_catch_roll`

The arm must leave a rolling cylinder (radius 2–4 cm, half-length 3–7 cm, 30–300 g) on the table and at rest. It
moves as robotd drives it (`actuators_robotd.toml`). Recipe `so101_catch_roll_ppo`; local CPU, about 6k steps/s.

Run 1 (2026-12-09) plateaued at 11.5M steps. Best checkpoint (8.4M), 256 episodes on fixed initial conditions:

| Policy | At rest | Fell off | On the table, still moving |
|---|---|---|---|
| Arm held still | 15% | 80% | 5% |
| PPO run 1 | 30% | 34% | 36% (median 0.06 m/s) |

- It learned to swing round, reach down and pin the cylinder against the table with the gripper.
- Roll speed dominates: 38% success and 22% falls when an untouched roll takes over 1.4 s to reach the edge; 16% and
  59% under 1 s, which may be near what the servo model allows. Mass barely matters.
- Evaluations over 128 episodes swing about ±5 points; compare checkpoints on fixed initial conditions.
- One gap: saved objects left moving just above the 0.03 m/s rest threshold. Recipe `so101_catch_roll_ppo_v2`
  (smooth rest reward, 4 s episodes) targets it.
- The other is exploration. Replaying 256 episodes against a held-still arm, in 48 of 94 falls the arm never
  touched the object. These misses concentrate on rolls toward the base (27% fall untouched vs 11% rolling away)
  and on the arm's left (26% vs 15% on the right, though the task is symmetric). Action std had collapsed from 0.37
  to 0.17 with no entropy bonus, and the proximity term (`0.1·exp(-gap/0.1)`) gives almost no signal beyond ~15 cm.
  The motion is also violent: big sweeps that sometimes knock slow, easy rolls off the table.
- Example videos (local, `runs/` is not committed): [grid of 9 episodes](../../runs/catch_roll/cpu_v1-v7/so101_catch_roll_ppo-s0/examples/grid.mp4), [stills](../../runs/catch_roll/cpu_v1-v7/so101_catch_roll_ppo-s0/examples/contact_sheet.png), one clip per episode in `runs/catch_roll/cpu_v1-v7/so101_catch_roll_ppo-s0/examples/`.

v3 (`so101_catch_roll_ppo_v3`) is v2 plus an entropy bonus (0.005) and potential-based approach shaping: each step
pays the change in `-w·max(d - 5 cm, 0)`, where `d` is the gripper's distance from a lead point 0.25 s ahead of the
object and `w` fades from 1 to 0 as the object comes to rest. It telescopes, so it can't be farmed and leaves the
best policy unchanged; it switches off near the object and once the object rests. It is a teacher-only scaffold; a
generalist distilled from teachers never sees it. Run in parallel with v2 to separate the two changes. Later
candidates: mirror augmentation (the task is left-right symmetric), a curriculum from slow rolls, and penalties for
hitting the table or for impact speed.

### v2 and v3 (2026-12-10)

Both plateau-stopped (v2 at 11.7M steps, v3 at 13.7M; v3's best checkpoint at 10.6M). Same 256 starts (seed 11)
for every policy; "untouched" means the object's path matched the held-still arm's to within 2 mm.

| 3 s episodes | At rest | Still moving | Fell | Fell, never touched | Fell: toward base / away | Fell: left / right |
|---|---|---|---|---|---|---|
| Arm held still | 12% | 5% | 82% | 82% | 63% / 100% | 84% / 80% |
| Run 1 | 29% | 34% | 37% | 19% | 34% / 39% | 53% / 32% |
| v2 (smooth rest reward, 4 s) | 42% | 27% | 30% | 18% | 34% / 28% | 47% / 28% |
| v3 (v2 + approach shaping + entropy) | **54%** | 27% | **19%** | **12%** | 20% / 18% | 12% / 30% |

In 4 s episodes the ranking is the same (v3 58% at rest, 23% fell).

- v2's smooth rest reward did what it was for: more saved objects fully stop. It did not touch exploration
  (untouched falls unchanged at 18%). Its noise-free evaluations dropped every object until ~5M steps while its noisy
  training episodes already saved ~20%; it caught up later.
- v3's approach shaping cut untouched falls by a third and fixed the left side (53% -> 12% fell); the right side is
  now its weakest (30%), so the asymmetry flipped rather than vanished. Mirror augmentation remains a candidate.
- v3's successes stop the object almost dead (0.001-0.010 m/s in the examples) rather than just under threshold.
- The entropy bonus (0.005) was too strong: action std rose steadily from 0.37 to 0.78 and evaluations declined
  after ~11M steps. Next: 0.001-0.002, or a std floor instead of a bonus.
- Remaining failures in the examples: fast rolls reached too late and pushed off the edge, an arm that rears up and
  never goes for a fast roll, and a slow roll knocked off by the arm.
- Example videos (local, `runs/` is not committed): [grid of 9 episodes](../../runs/catch_roll/cpu_v1-v7/so101_catch_roll_ppo_v3-s0/examples/grid.mp4), [stills](../../runs/catch_roll/cpu_v1-v7/so101_catch_roll_ppo_v3-s0/examples/contact_sheet.png), one clip per episode in `runs/catch_roll/cpu_v1-v7/so101_catch_roll_ppo_v3-s0/examples/`.

### v4 (2026-12-10)

v3 plus mirror augmentation (PPO trains on each sample's left-right mirror image too; `PPOConfig.mirror`), the
entropy bonus cut to 0.001, and a contact penalty (0.2 per step per 10 N of the robot's contact force with anything
but the object, capped at 50 N; `Sim.robot_contact_force`). Plateau-stopped at 16.4M steps; best checkpoint 13.3M.
Same 256 starts as above:

| 3 s episodes | At rest | Still moving | Fell | Fell, never touched | Fell: toward / away | Fell: left / right | Non-object contact (steps; median, max force) |
|---|---|---|---|---|---|---|---|
| Run 1 | 29% | 34% | 37% | 19% | 34% / 39% | 53% / 32% | 22%; 9 N, 187 N |
| v2 | 42% | 27% | 30% | 18% | 34% / 28% | 47% / 28% | 49%; 12 N, 153 N |
| v3 | 54% | 27% | 19% | 12% | 20% / 18% | 12% / 30% | 43%; 11 N, 168 N |
| **v4** | **89%** | 4% | **7%** | 3% | 11% / 4% | 7% / 10% | **1%; 9 N, 67 N** |

4 s episodes: v4 91% at rest, 9% fell.

- The jump from v3 is much larger than any earlier change, and learning was ~3x faster (v3's best evaluation by 4M
  steps). Mirroring doubles the data per update and removes the left/right imbalance; three changes landed at once,
  so their shares are not separated.
- Table contact nearly gone: 1% of steps, against 22-49% before, and the worst hit fell from ~190 N to 67 N.
- Strategy changed: the arm reaches out level, gripper just above the table, and lays itself across the object's
  path as a barrier, then holds; objects stop almost dead (0.003-0.011 m/s). Holding the arm out horizontally loads
  the shoulder; check servo torque before trying it on hardware.
- Remaining "still moving" episodes end just over the 0.03 m/s threshold (0.031-0.044); remaining falls are fast
  rolls (0.7-0.9 s to the edge at up to 0.5 m/s) that reach the edge as or before the arm arrives.
- Example videos (local, `runs/` is not committed): [grid of 9 episodes](../../runs/catch_roll/cpu_v1-v7/so101_catch_roll_ppo_v4-s0/examples/grid.mp4), [stills](../../runs/catch_roll/cpu_v1-v7/so101_catch_roll_ppo_v4-s0/examples/contact_sheet.png), one clip per episode in `runs/catch_roll/cpu_v1-v7/so101_catch_roll_ppo_v4-s0/examples/`.

### v5 (2026-12-10): settle penalty

v4 kept moving after stopping the object: with the object at rest its joints averaged 1.93 rad/s (65% of those steps
over 1 rad/s), and it set a resting object moving again in 17% of episodes. v5 is v4 plus a settle penalty,
`0.1 * rest * sum(joint_vel**2)`, where `rest` is the existing rest term (~0 while the object moves, ~1 once still).
Plateau-stopped at 8M steps; best checkpoint 4.9M. Same 256 starts:

| 3 s episodes | At rest | Still moving | Fell | Fell, never touched | Fell: toward / away | Fell: left / right | Non-object contact (steps; median, max force) |
|---|---|---|---|---|---|---|---|
| v4 | 89% | 4% | 7% | 3% | 11% / 4% | 7% / 10% | 1%; 9 N, 67 N |
| v5 | 80% | 9% | 11% | 8% | 11% / 10% | 13% / 12% | 52%; 10 N, 107 N |

4 s episodes: v5 82% at rest, 12% fell. Arm with the object at rest: mean 0.72 rad/s (v4 1.93), 18% of steps over
1 rad/s (v4 65%); while the object moves, 2.28 rad/s (v4 4.23).

- The penalty did what it says: the arm is much calmer once the object stops, and also slower while catching.
- But v5 is worse overall, and the strategy changed: instead of v4's level barrier just above the table, the arm
  reaches down and presses the gripper onto the table next to or onto the object. Leaning on the table is a cheap
  way to be still (contact costs ~0.2 per step at 10 N), so table contact is back to 52% of steps.
- "Objects rested then set moving again" rose to 55% of episodes (v4 17%). This counts any rise above 0.05 m/s after
  first dropping below 0.03 m/s; the pinned objects jitter under the gripper (the "still moving" episodes end at
  0.07-0.14 m/s with the gripper on them), so it mostly measures that, not kicks.
- It plateaued early (best at 4.9M, against v4 at 13.3M). One seed each, so part of the gap may be seed noise.
- v4 remains the best policy. Likely next: a much smaller settle penalty (~0.02), or penalize action changes rather
  than joint speed, and/or a larger contact penalty so leaning on the table stops paying.
- Example videos (local): [grid of 9 episodes](../../runs/catch_roll/cpu_v1-v7/so101_catch_roll_ppo_v5-s0/examples/grid.mp4), [stills](../../runs/catch_roll/cpu_v1-v7/so101_catch_roll_ppo_v5-s0/examples/contact_sheet.png), one clip per episode in `runs/catch_roll/cpu_v1-v7/so101_catch_roll_ppo_v5-s0/examples/`.

### v6 (2026-12-15): rig randomisation, three seeds

v5 plus a larger contact penalty (0.5 instead of 0.2, so leaning on the table stops paying) and domain randomisation
for the SO-101 rig (`SO101_RIG_RANDOMISATION` in the recipe module), drawn per episode. Kept selective: only what we
have measured or can bound, with a small margin.

| Parameter | Range | Source |
|---|---|---|
| Command delay (`action_delay`) | 5-30 ms | Joint state up to 10 ms old (robotd publishes at 100 Hz; elbows-deploy is event-driven, ~1 ms), the plan applied at robotd's next 100 Hz cycle (0-10 ms), USB ~1 ms: ~2-22 ms (`.notes/lessons.md`, 2026-12-01). The 40 Hz velocity filter's ~10 ms lag is not modelled separately. |
| Object observation delay (`object_delay`) | 20-80 ms | A 30 FPS camera tracker: frame age 0-33 ms plus ~5 ms delivery to a subscriber (rig notes, 2026-12-03/04). Exposure and USB latency are **not measured**; webcams often add 30-60 ms. Measure before the hardware test. |
| Servo response (`servo_response_scale`) | frequency and damping each x0.8-1.2, per joint | Per-joint fits (`actuators_robotd.toml`) span 6.7-9.7 rad/s and damping 0.40-0.80, from one 10 s free-motion recording (RMSE 0.35-1.3 deg). |
| Joint angle bias (`joint_offset`) | +-0.025 rad (1.4 deg) per joint | Backlash and printed-part flex shift readings by about a degree with load direction (rig notes, 2026-11-30). The gripper position in the observation stays exact. |
| Object sliding friction | 0.2-0.5 | Smooth cylinders (plastic cup, glass, aluminium rod) on a desk: textbook dry values, not measured. |
| Object rolling friction | 1e-4 to 4e-4 m | Around the scene's 3e-4 (a free roll slows ~0.1 m/s per second at 3 cm radius). Not measured; timing a free roll on the desk would pin it down. |
| Robot friction | 0.25-0.5 | Printed PLA against smooth plastic, metal or wood. Not measured. |
| Gripper contact softness (`gripper_timeconst`) | 20-50 ms | The printed gripper's designed-in compliance; MuJoCo's default is 20 ms. A placeholder until characterised. |

With friction randomised, the table's own friction is set to 0.1 sliding and 0 rolling, because MuJoCo takes the
larger of two geoms' values. The object's values then govern its contact with the table, and the robot's govern its
contact with both. Mass (30-300 g) and size were already randomised.

Not randomised: noise on the object's observed state (a tracker's would depend on the tracker), joint velocity noise,
table tilt, servo torque limits and kp. Code: `Sim.set_action_delay`, `set_servo_response_scale` and
`set_contact_properties` (MuJoCo CPU backend: `backends/mujoco_geoms.py`, `core/setpoint.py`); the task's
`_randomise`. Evaluation scripts: `elbows_learn/scripts/so101_catch_roll/` (`evaluate.py`, `examples.py`; `--rig`
evaluates under the same randomisation).

Under this randomisation, with the arm held still, 30% of rolls end at rest (12% nominal). The cause is lower sliding
friction alone (0.2-0.5: 33%; 0.8 with the table lowered: 13%; rolling friction alone: 13%). In MuJoCo the
rolling resistance couples to the sliding coefficient: an untouched roll keeps 87% of its speed after 0.5 s at
sliding 0.2, against 95% at 0.8, and slips ~3%. Real rolling resistance barely depends on sliding friction, so the
object-friction draw in effect also widens the roll's deceleration, and on average makes episodes easier. Fix once
a free roll on the desk is timed: draw the measured deceleration and set the rolling coefficient to match it at each
sliding draw (or test whether elliptic friction cones decouple them).

v4 and v5 under the same randomisation (`evaluate.py --rig`, 256 starts, 3 s; nominal in brackets): v4 83% at rest
(89%), 12% fell (7%); v5 47% (80%), 39% fell (11%). v4's barrier is robust; v5's pinning depends on the exact
friction and contact softness it trained with. With the object at rest, v4's arm moves at 2.25 rad/s (1.95 nominal).

Results (2026-12-15). Each seed plateau-stopped at 7-11M steps. 256 starts, 3 s episodes:

| Policy | Rig: at rest | Rig: fell (untouched) | Nominal: at rest | Nominal: fell (untouched) | Non-object contact (rig) | Arm with object at rest (rig, 4 s) |
|---|---|---|---|---|---|---|
| v4 | **83%** | 12% (4%) | **89%** | 7% (3%) | 1% of steps | 2.25 rad/s; 29% set moving again |
| v6 seed 0 | 71% | 14% (8%) | 53% | 19% (14%) | 8% | 1.36 rad/s; 30% |
| v6 seed 1 | 75% | 11% (6%) | 64% | 14% (10%) | 5% | 0.77 rad/s; 36% |
| v6 seed 2 | 69% | 16% (6%) | 51% | 26% (7%) | 4% | 0.94 rad/s; 23% |

- v6 is worse than v4 under the randomisation it trained on, and much worse in nominal sim. v4, trained without
  randomisation, remains the best policy in both.
- v6 does worse in nominal sim than under the randomisation. Nominal friction (object 0.8, table 1.0) lies outside
  v6's training range, and there rolls slow down less (the coupling above), so v6 meets faster, longer rolls than it
  trained on. Most of its extra nominal falls are misses (untouched).
- The larger contact penalty kept table contact low (4-8% of steps, against v5's 56%), and the settle penalty still
  calms the arm (0.8-1.4 rad/s against v4's 2.25), but a resting object is set moving again about as often as v4.
- Seed spread is large: 69-75% under the randomisation, 51-64% nominal. Single-seed differences of ~10 points
  (v4 against v5) need more seeds before they count.
- Confounded: v6 changed three things from v4 (settle penalty, contact penalty 0.5, randomisation). v5 already
  showed the settle penalty costing ~9 points nominally.
- Example videos (seed 1, under the randomisation): [grid](../../runs/catch_roll/cpu_v1-v7/so101_catch_roll_ppo_v6-s1/examples/grid.mp4), [stills](../../runs/catch_roll/cpu_v1-v7/so101_catch_roll_ppo_v6-s1/examples/contact_sheet.png).

### v7 (2026-12-17): v4's reward under the randomisation, three seeds

v4's reward (no settle penalty, contact penalty 0.2) under v6's randomisation, with object sliding friction widened to
0.2-1.0 so the nominal 0.8 is inside it. Tests whether v6's losses came from its reward or from the randomisation.
Trained on Modal (`elbows_learn/scripts/rl_modal_train.py`, one CPU container per seed); each seed plateau-stopped at
7.8-9.4M steps. Evaluated as v6 (`--rig` keeps v6's 0.2-0.5 friction range). 256 starts, 3 s episodes:

| Policy | Rig: at rest | Rig: fell (untouched) | Nominal: at rest | Nominal: still moving | Non-object contact (rig) | Arm with object at rest (rig, 4 s) |
|---|---|---|---|---|---|---|
| v4 | **83%** | 12% (4%) | **89%** | 4% | 1% of steps | 2.25 rad/s; 29% set moving again |
| v6 seed 1 | 75% | 11% (6%) | 64% | 22% | 5% | 0.77 rad/s; 36% |
| v7 seed 0 | 60% | 20% (8%) | 46% | 34% | 2% | 4.25 rad/s; 52% |
| v7 seed 1 | 75% | 12% (5%) | 57% | 31% | 4% | 3.45 rad/s; 33% |
| v7 seed 2 | 55% | 30% (9%) | 41% | 26% | 18% | 2.15 rad/s; 30% |

- v7 is no better than v6, and worse than v4 in both conditions. Going back to v4's reward did not recover v4's
  success, so v6's losses were not mainly its reward.
- Widening the friction range did not help nominally: v7 does worse there than v6. Many nominal episodes end with the
  object still moving (26-34%), because the arm keeps knocking it; without the settle penalty v7's arm is restless
  once the object rests (2.2-4.3 rad/s).
- Likely main confound: early stopping. v4 ran 4,000 iterations (16M steps) and was still improving at 2,000 (training
  success 65%, then 80% by 4,000). Every randomised run stopped at 1,800-2,650 iterations with training success still
  rising (v7: 0.54, 0.60, 0.45 at the stop). Evaluation under randomisation is noisier (128 episodes, random draws),
  so one lucky early evaluation can hold the best score for the 15-evaluation patience.
- Next: train under the randomisation without the plateau stop (or with a much longer patience and more evaluation
  episodes), and fine-tune v4 under the randomisation instead of starting from scratch.

### v8 (2026-12-17): stillness as the objective (not yet trained)

v7 kept swinging its arm once the object rested (2.2-4.3 rad/s), and v5's settle penalty, which only charged for
motion, taught the arm to lean on the table instead. We considered rewarding a return to a raised home pose (as
legged-robot work does with a default pose when there is no command; the alternatives are ending the episode on
success and scripting the rest, or making stillness part of success as ManiSkill and in-hand manipulation work do).
Decision (Nick): make stillness the objective, with no target pose, so the policy is not trained to move to an
arbitrary state after the task. With `still_arm_speed=0.2` the per-step rest reward pays only as much as the arm is
also still (exp(-(joint speed / 0.2 rad/s)^2)) and touching nothing but the object, and success needs the object at
rest, the arm under 0.2 rad/s and no other contact. Leaning on the table earns nothing; holding the object is
allowed. `object_rest` keeps the old success measure for comparison. v8 is v7 plus this, run to its full budget
with no plateau stop.

Caveat for comparisons: another session switched the simulated SO-101 to the desk's soft-fin jaws (`5bd09f6`,
2026-12-17). v4-v7 were trained and evaluated with the old jaws; re-evaluate them before comparing with v8.

## Training throughput: CPU, Modal and MuJoCo Warp (2026-12-17/18)

Each v6/v7 seed took 40-60 min on the laptop. To run more seeds, longer runs and later vision students, we looked for
speed.

**CPU.** The MuJoCo CPU backend stepped envs one at a time in Python. MuJoCo releases the GIL while stepping, so
envs now step in groups on threads, each with its own model copy (`ELBOWS_SIM_THREADS`, default 4), bit for bit
the same results. At 128 envs: 7.3k env steps/s on one thread, 11.6k on four (M-series laptop). Most of the rest is
Python bookkeeping in the task and backend.

**Modal CPU containers** (`rl_modal_train.py`, one seed per container) were slower, not faster: Modal's cores step
MuJoCo at about half the laptop's speed (3.4k env steps/s single-threaded), and threading made it worse there (2.6k
on four threads). v7 trained this way at ~2.2k steps/s per seed against ~3.2k for three seeds sharing the laptop.
Useful only for running many seeds without the laptop.

**MuJoCo Warp port.** Catch-roll needed five things the Warp backend lacked: free-body state, per-world object size
and mass, per-world friction and contact softness, and the robot's contact force. MuJoCo Warp reads a model field
whose leading dimension is "*" from row `world % rows`, so giving such a field a row per world makes it vary per
env; every field we randomise is of that kind (except `dof_length`, unused here). Validation: the backend-facing
task tests run on both backends (Warp's per-env friction reads 0.2 and 0.5 off a sliding deceleration), and over 256
randomised starts v4 stops 82% on Warp against 83% on the CPU, hold-still 30% on both. Single episodes diverge by
millimetres to centimetres within a second (float32 against float64), so compare statistics, not trajectories.
Two problems found on the way (details in `.notes/lessons.md`, 2026-12-17):
- The default 64 constraint rows per world dropped contacts; the CPU backend needs up to 76, so catch-roll asks for
  128 (`SceneSpec.max_constraint_rows`).
- Warp's convex collision occasionally turns a world non-finite from an ordinary state (about once per 1-2.5M
  world-steps, after an "EPA_HORIZON" overflow; the horizon is a compile-time constant). `TaskEnv` now ends such
  episodes as truncated with no reward and counts them as `sim_failed`, so one NaN cannot reach a PPO update.

**GPU throughput (one L4, 22 GB, ~300 GB/s).** Catch-roll v8 settings, random actions:

| Worlds | Env steps/s | ms per step | Physics alone | GPU memory |
|---|---|---|---|---|
| 4,096 | 190k | 22 | 7.5 ms (540k steps/s) | 2.0 GB |
| 8,192 | 283k | 29 | 12 ms (680k) | 3.8 GB |
| 16,384 | 364k | 45 | 22 ms (740k) | 7.5 GB |
| 32,768 | 354k (before the last overhead cut) | 93 | 46 ms (710k) | 14.8 GB |
| 65,536 | out of memory | | | |

- Physics saturates the L4 at ~700k steps/s from ~16k worlds (`nvidia-smi dmon`: SM busy 100%, bandwidth ~2/3 in
  physics-only timing). Below that, a fixed ~15-20 ms per step of CPU work dominates and the GPU idles.
- Memory is ~0.45 GB per 1,000 worlds, far above a back-of-envelope estimate: measure, don't estimate.
- `nvidia-smi` utilisation only says a kernel was running; time per step against world count is the simpler
  saturation test. Warp's kernel compile takes ~4 min per fresh container unless its cache persists.
- Overhead cuts so far, keeping task code plain PyTorch: forward passes and resets replay as CUDA graphs like the
  step (16k to 45k env steps/s at 1,024 worlds), per-world model writes are queued and applied once before physics,
  and per-step constant tensors are gone (4,096 worlds: 146k to 190k). The rest is mostly the task's reset path
  (Python per-env randomisation). We chose not to graph-capture or `torch.compile` task code, to keep it easy to
  change.

**Batch size and PPO settings.** Our budgets were in env steps (`total_steps`); PPO's iterations follow as
steps / (envs x 32). One iteration is up to 5 epochs x 4 minibatches = 20 Adam steps (fewer if the KL early-stop
fires), on a batch doubled by mirror augmentation. At 128 envs a minibatch was 2,048 samples; at 4,096 envs the same
settings give 65,536 and only ~150 iterations in 20M steps, so on GPUs budgets should be set by updates, not steps
(v4 had ~4,000). Literature, from memory, to check: McCandlish et al., "An Empirical Model of Large-Batch Training"
(2018), where gains from bigger batches stop past the gradient noise scale, which is large in RL and grows during
training; Rudin et al., "Learning to Walk in Minutes Using Massively Parallel Deep RL" (2021): 4,096 envs x 24
steps, 4 minibatches, 5 epochs, learning rate adapted to a KL target of 0.01, with short per-env rollouts hurting
and gains flattening past ~100k-sample batches; Stooke and Abbeel (2018) and Andrychowicz et al. (2020) on large-batch
and on-policy settings. PPO now has that KL-adaptive learning rate (`desired_kl`) and a wall-clock limit
(`max_minutes`).

Plan (Nick: don't trust the paper blindly): 4k, 8k and 16k worlds, 32-step rollouts, 4 minibatches, KL-adaptive
learning rate from 1e-3 at desired KL 0.001, 0.01 and 0.1 (an order of magnitude either side), each run on its own
L4 for the same wall-clock time, compared by v8 success against time.

### Grid results and the plateau (2026-12-18)

All nine runs used catch-roll v8 on Warp, seed 0, one L4 each (runs in `runs/catch_roll/warp_v8_grid/`, on the `elbows-rl-runs`
volume). Training throughput including PPO updates: 101k, 136k and 160k env steps/s at 4k, 8k and 16k worlds.

- **KL target 0.1 collapsed** at every world count: the learning rate rose to its 1e-2 cap, the policy jumped (KL
  ~100), and success fell to ~0 after peaks of 23-84%. Stopped at ~20 min.
- **KL target 0.001 never learned** (2-8%): see the mirror-augmentation floor below. Stopped at ~20 min.
- **KL target 0.01 learned at every world count** and was cut at 40 min (Nick: enough). Success on v8's stillness
  measure, 1,024 starts under v8's conditions (`failures.py`): 86% at 4k, 87% at 8k, 89% at 16k worlds. All three
  passed ~75% within 5-10 min and changed little after ~20.

Why it plateaus (diagnosed on the three KL 0.01 policies):
- **In-training evaluation read ~10 points low.** `evaluate()` averaged whichever episodes finished first; envs whose
  object fell early could finish a second short episode before others' 200-step successes, so failures were
  over-counted (76-80% during training against 86-89% on fixed starts). Fixed: each env's episodes now count in
  order. This also skewed best-checkpoint choice and plateau stopping in v1-v7.
- **Learning stops by ~20 min: exploration noise collapses and the adaptive learning rate pins at its floor.** The
  policy's action std falls from ~0.25 to ~0.02-0.03 (normalised actions). Mirror augmentation reuses each sample's
  old log-probability for its mirror image, so any asymmetry in the policy counts as KL, and that grows as 1/std^2:
  at the trained std the mirrored half alone adds ~0.046 approximate KL, against 0.0005 at std 0.25, though the
  policy is nearly symmetric (mean actions differ by 0.002 from their mirror). The logged KL then stays above twice
  the 0.01 target even at lr 1e-5 (0.015-0.022, with 8-11% of ratios clipped), so the learning rate sits at 1e-5 from
  ~20 min on. The same floor (~0.004 at mid-training std) is why target 0.001 never learned.
- **What still fails is mostly hard geometry, not the randomisation.** At 16k worlds: 89% success, 6.0% fell
  untouched (the arm never changed the roll's path), 2.3% fell after a touch, 1.4% still moving, 1.1% at rest with
  the arm moving. A held arm would also have lost ~100% of the rolls that fell, and the policy fails only ~1% of starts
  a held arm stops. Failures concentrate in fast rolls (shortest quartile of time to the edge, < 1.06 s: 21-27% fail
  against 4-8% in the slowest) and rolls heading sideways or back toward the base (heading > 92 deg off straight away:
  15-21% fail against 4-9%), at large bearings. Distance, size, mass, friction and both delays barely matter (within a
  few points across their ranges). Whether those rolls are physically reachable in time is not yet measured.

Next: measure the KL for the learning-rate schedule on the original samples only (or compare the mirror against its
own collection-time log-probability), keep a floor on exploration, and bound what is reachable: for the missed
rolls, how close the gripper could get to the roll's path before the edge at the servos' speed limits.

Follow-ups (2026-12-18):
- **No mirror augmentation** (Nick: not needed, and no symmetry loss either). 16k worlds, KL target 0.01, 40 min:
  the learning rate stayed around 1e-3 to 4e-3 instead of pinning at its floor. On the same 1,024 starts: 87.3%
  success against 89.3% with mirroring, but fewer falls (7.4% against 8.3%; untouched falls 3.8% against 6.0%, and
  slow rolls caught more often), with more episodes ending with the arm still moving or the object creeping (5.2%
  against 2.5%). One seed each. Runs: `runs/catch_roll/warp_v8_grid/grid-v8-16k-kl0.01/` (mirror), `runs/catch_roll/warp_v8_grid/v8-16k-kl0.01-nomirror/`.
- **Hardcoded blocking expert** (`elbows_learn/scripts/so101_catch_roll/expert.py`): a feasibility probe, not a
  controller. It reads the object's initial state, solves IK for a gripper pointing down just ahead of the roll's
  path, and holds that pose; a start counts as stoppable if any of 8 variants (intercept time, wrist roll) stops it.
  On 512 starts the mirror policy failed 66 (54 fell). The expert stopped 19 of the 66 with the servos as modelled
  and 27 with a 4.7 rad/s speed cap (Nick: 4.7 is the servo's real cap; the ~1 Hz response is real). The block poses
  are reachable; the gripper just arrives too late (0.6-1.9 s against the roll's 0.3-0.65 s), so most remaining
  falls of fast or sideways rolls look out of reach for this arm.
- **Rig limits raised (2026-12-18, Nick):** robotd's commanded speed limit 3.0 to 4.0 rad/s (servo Goal_Speed cap
  2000 to 2700 steps/s, just above it) and Torque_Limit 600 to 800 (not 1000, to spare the gearboxes), in
  `hardware/setups/so101/setup.toml` and `actuators_robotd.toml` together. All catch-roll policies so far were
  trained under 600 / 3.0 rad/s. The fitted ~1 Hz servo response was measured at the old settings; re-fit it later.
- **v9: any rolling cylinder (2026-12-18).** Radius 1.5-5 cm, half-length 2-15 cm, 20-800 g log-uniform, solid to
  thin-walled, 30% of rolls aimed at the arm from the far side, bouncy contacts (damping ratio 0.3-1, restitution up
  to ~0.3), size observed with 10% error, no mass; Warp, 16k worlds, no mirror, KL target 0.01, 40 min (~183k env
  steps/s with updates; run `runs/catch_roll/warp_v9/v9-16k-s0/`). Best in-training evaluation 94.5% (128 episodes). On 2,048
  starts under v9's conditions (`failures.py --recipe so101_catch_roll_ppo_v9`): 87.6% success, 5.9% fell (2.3%
  untouched, 3.6% after a touch), 5.4% object still moving at the end, 1.0% arm not still. Size, length, mass and
  hollowness barely matter (failure 10-14% in every quartile): the policy generalises across the class. Bounce does:
  22% failure in the bounciest quartile (damping ratio < 0.47) against 6-7% in the two least bouncy, mostly objects
  still moving. Rolls aimed at the arm fail less (7% against 16%); a held arm alone stops 47% of v9's starts, and the
  policy fails 3.2% of those. Fast rolls (< 1.05 s to the edge) still fail most (21%). Exploration noise fell to
  std 0.01 by 30 min, with the learning rate still active (~4e-4).
- **One failure mode is the policy's, not the arm's**: rolls passing within ~20 cm of the base, heading back past
  it. The policy pans to follow with the arm outstretched, gripper 11-15 cm outside the roll's line, and never folds
  in. The roll is reachable all along its path, and an expert that first hovers 10 cm above the intercept point and
  then drops stops it, while one that goes straight there sweeps into the roll from behind and pushes it off.

## Results: one reactive teacher across scenarios, `so101_reactive` (2026-12-18)

Plan: [overview, reactive policy plan](overview.md#reactive-policy-plan). One task draws a scenario per episode for
the scene's cylinder: `roll` (catch-roll v9's rolls), `pole` (a 25-60 cm pole tipping past its tipping angle),
`wobble` (the same pole below it, which settles on its own) and `still` (an object at rest, lying or standing). No
task label or goal is observed: catch-roll v9's observation plus 8 zeros (the goal slot). Reward is v9's (stillness
objective, rig randomisation, no mirroring) with `proximity_reward` off (it paid for being near any object) and a
0.02-per-step penalty for touching the object, so leaving a safe object alone pays. Touching a wobble or a still
object counts as a false intervention. Code: `elbows_sim/src/elbows_sim/tasks/so101_reactive.py`, recipes
`so101_reactive_*` in `elbows_learn/src/elbows_learn/rl/recipes/so101_reactive_ppo.py`, evaluation
`elbows_learn/scripts/so101_reactive/evaluate.py`.

**Pole feasibility first** (`pole_feasibility.py`, 256 starts). An untouched pole's top drops below half its length
in 0.5-1.0 s (median 0.60 s for 25-31 cm, 0.76 s for 48-60 cm, with starting tilt 0.2-3 deg past tipping and up to
0.2 rad/s); fall time grows only with the square root of length and the log of the starting tilt. A scripted catch
(IK to the point where the pole will be at 25-55 deg tilt, held) saves 7%: the arm reaches the point in ~0.4-0.6 s,
but it knocks the pole on the way or the thin pole slides off a single contact. Only a weak lower bound.

**v1** (`so101_reactive_{pole,roll}_ppo_v1`, `so101_reactive_ppo_v1`): v9's PPO settings, 16k worlds on one L4 each,
40 min, seed 0. Poles start 15-28 cm from the base, 22-55 deg off straight ahead (a standing pole straight ahead
passes through the arm's ready pose). 512 starts per scenario, the same for every policy (seed 31, CPU MuJoCo):

| Scenario | Held arm | Pole teacher | Roll teacher | Multi-task (40/40/10/10) |
|---|---|---|---|---|
| roll: success / fell | 47.5% / 46.5% | 0.8% / 41.4% | **83.2% / 10.2%** | 76.2% / 12.7% |
| pole: success / fell | 4.7% / 94.7% | 5.5% / 94.3% | 2.9% / 96.5% | 1.6% / 97.9% |
| wobble: success / touched | 92.8% / 0.4% | 92.6% / 1.0% | 90.8% / 0.4% | 86.7% / 2.3% |
| still: success / touched | 97.9% / 0.8% | 53.3% / 24.6% | 98.0% / 0.6% | 97.9% / 0.4% |

- **Leaving safe objects alone works** without any goal input: false interventions on wobbles and objects at rest
  stay at or under 2.3% for the policies that saw them. The pole teacher never saw lying objects and disturbs a
  quarter of them.
- **Multi-tasking costs 7 points on rolls** (83% to 76%) with half the roll episodes.
- **No policy catches a falling pole** (all at the held arm's ~5%). The pole teacher touches half of them but saves
  none. Its gripper gets within 4 cm of the pole before the pole passes 60 deg in only 12% of episodes (median pole
  passes 30 deg at 0.52 s, 60 deg at 0.66 s), with joints at the 4 rad/s limit. Poles this far from the gripper are
  out of reach in time for this arm, as the roadmap's speed ceiling predicted.
- Action noise collapsed to std ~0.01 in every run (as in v8 and v9). MuJoCo Warp printed occasional "nefc overflow"
  warnings at 128 solver rows per world (CPU and Warp peaks under random actions were 86); `so101_reactive` now
  asks for 192.

**v2** (running): poles start 7-12 cm from the gripper's ready position (a held arm still lets 93% fall; 2% start
touching the arm), to separate "out of reach" from "not learnable". Pole teacher, the same with entropy bonus 0.005,
and the multi-task policy.

### Scripted tipping expert (2026-12-18)

Can the arm catch a tipping object at all if it predicts the fall and goes to where the object will be?
`elbows_learn/scripts/so101_reactive/tip_expert.py`: a privileged expert on v3's `tip` scenario (cylinders and boxes,
12-60 cm tall, 2-8 cm wide, base edge 8-14 cm from the ready gripper, rig randomisation), 384 starts, seed 7, CPU
MuJoCo. Report text, film strips and videos: `runs/reactive/tip_expert/` (local).

- **Fall prediction is exact enough.** A rigid body pivoting about its base edge (I_pivot theta'' = m g R
  sin(theta - theta_tip), inertia from the sim) predicts the untouched fall within 15 ms: 30/45/60 deg at
  0.46/0.54/0.60 s median in simulation, model 7 ms early (10-90%: -15 to +2 ms).
- **Jaw geometry** (from the collision meshes): the gripper frame sits at the fixed jaw's tip; the jaws open along
  its x axis (moving jaw on -x), the fingers point along +z, the palm is at z ~ -5.5 cm. At the ready opening (0.6
  rad) the gap is 3.5-6 cm; at 1.0 rad 4.5-8 cm but the moving jaw's tip retreats to z = -1.8 cm; past ~1.4 rad the
  moving jaw lies beside the palm. -0.2 rad is closed.
- **The 5-joint arm can't hold the jaw gap in the fall plane** except for falls straight toward or away from the base:
  the fingers always point within the arm's vertical plane, so "jaw axis across the object and its motion" leaves
  only fingers pointing straight down for any other heading. Two grips were tried: `mouth` (gap in the fall plane,
  fingers back along the motion as far as reachable; median facing error 110-140 deg) and `paddle` (moving jaw wide
  open, the fixed jaw's inner face across the path, so the object stops against it; reachable for any heading).
- **Variants**: grip x intercept tilt (20/30/40/50 deg) x height (0.4/0.6/0.8 of the object) x approach (straight
  there, `pre`: wait 6 cm further down the fall path and move in 0.2 s before the intercept, `stream`: targets that
  follow the predicted object 0.3 s ahead) x close (`near`: object axis in the jaws, `touch`: first gripper contact,
  `cradle`: never close); and `plan`, which picks per start among 96 intercepts (2 grips, 20-55 deg, 0.4-0.9 h) using
  a servo model (4 rad/s setpoint limit, fitted second-order response, 20 ms delay; arrival 0.08 s late-corrected)
  to predict arrival and whether the arm's path sweeps through the falling object. 123 variants in all. "Caught" is
  task success with the object standing or leaning (final tilt < 70 deg); a squat box lying on its side can also
  pass the task's "top above half its height" test (<= 1% of starts).

| Caught (384 starts) | Held arm | `plan`/cradle | Best single variant | Any of 123 variants |
|---|---|---|---|---|
| Rig servos | 3.1% | 4.4% | 8.9% (paddle, 50 deg, 0.8 h, cradle) | 27.1% |
| Servo response 3x faster (same 4 rad/s limit) | 3.1% | **13.5%** | 13.5% (`plan`/cradle) | 37.2% |

| Fall direction (rig servos / 3x) | Starts | Held arm | `plan`/cradle | Any variant |
|---|---|---|---|---|
| toward the base | 96 | 9% | 14% / 33% | 53% / 68% |
| sideways | 198 | 2% | 2% / 10% | 26% / 37% |
| away | 90 | 0% | 0% / 1% | 2% / 4% |

- **Taller and thinner objects are the catchable ones** (any variant, rig servos: 14% for 12-24 cm, 34% for 36-61
  cm; 33% for 2-4 cm wide against 23% for 6-8 cm): they fall slower and their upper part passes the gripper. Boxes
  31%, cylinders 24%.
- **Failure modes** (`plan`/cradle, rig servos): knocked on the way 51%, arrived late 24%, touched but not held 7%,
  slipped out of the jaws 4%. For fixed intercepts, 33-62% are IK-unreachable (mouth worse than paddle), then knocks
  (18-39%) and late arrivals (10-17%). Measured arrival at a fixed mouth intercept: median 0.58-0.62 s against the
  object reaching 20/30/40/50 deg at 0.36/0.46/0.52/0.56 s; the gripper arrives first in only 3-8% of starts.
- **The binding constraint is getting there without hitting the object.** The servo model finds a reachable,
  in-time intercept whose path stays clear of the falling object for only 13% of starts (26% with 3x servos): the
  gripper starts next to the object, so the direct joint-space move sweeps through it. When `plan` has such an
  intercept it catches 20% of them (45% with 3x servos); otherwise 0-6%.
- **Closing the gripper hurts.** Cradle (open, a prop) beats close-on-proximity, which beats close-on-contact, in
  almost every variant (any variant: 24.5% / 23.7% / 19.5%). Closing pushes the object or flicks it out; a caught
  object mostly ends leaning on the paddle or the open jaws near its top (0.8 h).
- **Pre-positioning and streaming did not help** (any `pre` 10-11%, any `stream` 8%, against direct 15-19%): the
  extra waypoint costs time the servos don't have, and following the object puts the gripper in its path early.
- **Faster servos help only with planning**: 3x response triples `plan`'s catches (4.4% to 13.5%) and lifts in-time
  intercepts (e.g. paddle 50 deg 0.6 h: 8% to 23% reachable and in time), but fixed intercepts barely change: the 4
  rad/s setpoint limit and the sweep through the object remain.

What a learned policy needs: not a jaw-straddling grasp (rarely reachable in time, and closing costs catches) but a
prop: get the fixed jaw or the open gripper onto the fall side of the object's upper part, at 40-50 deg, by a path
that goes around the object rather than through it. Falls away from the arm (23% of tip starts) are uncatchable on
this rig and should leave the task distribution or be scored apart; even toward and sideways, the any-variant ceiling
(53% and 26% with rig servos) is an optimistic union over 123 privileged experts.

### Tip ceiling: faster servos (2026-12-19)

Is it the SO-101's servo speed or its configuration space (reach, joint layout, 5 DoF) that stops it catching tipping
objects? The same tip starts at three actuator levels: a scripted privileged expert and tip-only RL at each. Code:
`elbows_learn/scripts/so101_reactive/ceiling/` (`levels.py`, the actuator files, `check_actuators.py`,
`modal_tip.py` with `rl/`), and `tip_expert.py --level`. Results and logs: `runs/reactive/tip_ceiling/` (local).

**Actuator levels** (all joints, gripper included; `elbows_sim.core.actuators.PositionServo`):

| | stock (`actuators_robotd.toml`) | fast3 (`actuators_fast3.toml`) | ideal (`actuators_ideal.toml`) |
|---|---|---|---|
| setpoint speed limit | 4.0 rad/s | 12.0 rad/s | none |
| response stage (ω rad/s, ζ) | fitted: 6.73/0.43 shared; per joint 6.65/0.40, 8.28/0.80, 6.78/0.43, 6.69/0.41, 9.74/0.65 | each ω x3 (20.19, 19.95, 24.84, 20.34, 20.07, 29.22), same ζ | none |
| stall torque, torque_limit | 2.942 N m, 0.8 (2.35 N m) | 8.826 N m, 0.8 (7.06 N m) | 23.54 N m, 1.0 (10x stock's 2.35) |
| no-load speed (saturated joint tops out at torque_limit x it) | 4.717 rad/s (3.8) | 14.151 rad/s (11.3) | 20.0 rad/s (20) |
| kp, kv | 17.8, 0 | 160.2 (x9), 1.248 | 500, 6.0 |
| armature, frictionloss, damping | 0.028, 0.052, 0 | same | same |

fast3's kv keeps the stock loop's damping ratio (total damping x3 at bandwidth x3; back-EMF damping stall/no-load is
unchanged at 0.624). ideal also needs the URDF's joint effort limit (10 N m, which MuJoCo turns into a joint force
cap) raised to 100: `levels.urdf_for` writes a copy; and it has no response stage, so the rig randomisation's
`servo_response_scale` is 0 for it. Checked on CPU at the 5 ms timestep (`check_actuators.py`): a 0.3 rad step
reaches 90% in 0.36 / 0.12 / 0.04 s, a 1 rad step peaks at 3.6 / 10.3 / 17.9 rad/s, overshoot 20-25% / 22-25% /
<= 2%; 64 worlds x 10 s of random targets every 0.2 s stay finite (peak joint speeds 4-5 / 14-24 / 22-29 rad/s).

**Scripted expert** (`tip_expert.py --level`, 384 starts, seed 7, `so101_reactive_ppo_v3`'s settings, task v2 so no
falls straight away; all 123 strategies, `plan`'s intercepts now also at 10 and 15 deg). Its servo model gets each
level's speed limit and response (none for ideal); arrival bias 0.08 / 0.04 / 0.02 s, from quick trials.
**Tip-only RL**: the critic lane's best train.py (12f34e2f: asymmetric critic, actor auxiliary state loss,
512-512-256) on the frozen task's settings with only the tip scenario, 80 min on one L4, 2 seeds, evaluated on 4,096
fresh tip starts (eval.py's seed; 1,381 toward, 2,695 sideways, 20 away). Three variants per level: as is; initial
action std 0.09 (log -2.4, with 512 solver rows: fast arms overflowed 256 on Warp); the actor's output bias at the
ready pose's action (`--ready-bias`, std as is); for ideal also ready with std 0.09 and 0.018. The best per level is shown, success / fell (%):

| Level | Held arm | Expert: best single | Expert: any of 123 | RL tip-only (best variant) | RL: other variants |
|---|---|---|---|---|---|
| stock | 4.9 (RL eval 5.5 / 94.3) | 12.8 (paddle 50 deg 0.8 h, cradle) | 34.6 | **31.4 / 67.8** (as is; seeds 31.4, 31.4) | ready 28.3, std 0.09 18.1 |
| fast3 | 5.7 | 29.9 (`plan`/cradle) | 58.6 | **34.8 / 60.7** (ready; 38.4, 31.1) | as is 26.8, std 0.09 33.2 |
| ideal | 6.0 | 32.0 (`plan`/cradle) | 69.8 | 8.1 / 91.1 (ready + std 0.018; 9.0, 7.3): not learnt, see below | as is 0.0, std 0.09 0.3, ready 0.0, ready + std 0.09 6.5 |

| Breakdown (% caught) | stock: expert best / any / RL | fast3: expert best / any / RL | ideal: expert best / any |
|---|---|---|---|
| falls toward the base | 17 / 51 / 44 | 51 / 82 / 55 | 55 / 90 |
| falls sideways | 11 / 27 / 25 | 20 / 47 / 25 | 21 / 60 |
| 12-24 cm tall | 7 / 25 / 9 | 18 / 48 / 22 | 17 / 65 |
| 24-36 cm | 13 / 32 / 31 | 30 / 57 / 36 | 31 / 67 |
| 36-48 cm | 21 / 38 / 42 | 24 / 58 / 42 | 30 / 73 |
| 48-61 cm | 11 / 44 / 43 | 46 / 70 / 38 | 49 / 73 |

- **Speed is the binding limit at stock, up to about 3x.** 3x servos more than double the expert's best single
  strategy (12.8% to 29.9%) and lift its any-of ceiling from 35% to 59%. At stock, 46% of starts have no intercept
  that the servo model reaches in time; at 3x 2%, at ideal none.
- **Past 3x it is configuration space.** ideal adds only 2 points to the best single strategy (32.0%) and 11 to the
  any-of ceiling (70%), with 7x the speed, ~10x the torque and a near-perfect loop. What is left (below).
- **Sideways falls are the configuration-limited ones.** Toward the base, the expert at ideal catches 90% with some
  strategy (55% with one); sideways 60% (21%). Tip-only RL catches 25% of sideways falls at both stock and fast3,
  while its toward catches rise from 44% to 55%.
- **The stock arm allows much more than the multi-task policy gets.** Tip-only RL at stock reaches 31% (both seeds),
  near the expert's any-of ceiling (35%) and 3x the multi-task best (10.7%, critic lane), still rising slowly at 80
  min. fast3 adds only 3 points to RL in 80 min (35%; 27-38% across variants and seeds); RL does not yet show the
  expert's 2x from speed, and training noise matters more for faster arms (next point).
- **RL could not train the ideal arm** with this setup: 0-9% in six variants, with 0 training success throughout (the
  held arm gets 5%). Two causes, both measured. (1) The action is an absolute target with 0 at each joint's
  mid-range, 1.4 rad from the ready wrist: an untrained policy swings an ideal arm through the object on the first
  step (touched 97%; `--ready-bias` fixes this: the initial policy then touches as often as a held arm). (2) Gaussian
  action noise drives a stiff arm with no response stage hard: around the ready pose, noise of std 0.018 / 0.09 /
  0.37 moves the joints at a median 0.3 / 0.7 / 1.5 rad/s at stock, 0.9 / 3.7 / 8.6 at fast3 and 4.2 / 12 / 18 at
  ideal, while success and the rest reward need the arm under 0.2 rad/s. So no exploring episode earns the
  objective. An ideal arm needs filtered, correlated or velocity-space exploration, not more of this PPO. Its
  ceiling here is the expert's.

**What still fails at ideal** (expert, 384 starts; `tip_expert.py`'s last section). No start lacks a reachable
intercept (within 1.5 cm and 15 deg of jaw axis, over 120 grips x tilts x heights), and none lacks one in time.
- 30% of starts no strategy catches: 26% where every in-time intercept's straight joint-space path sweeps through
  the falling object (90 of 260 sideways falls, 9 of 124 toward), and 4% that have a clear, in-time intercept but
  still fail. Even at ideal, only 47% of starts have a clear straight path; the arm starts next to the object, and
  a 5-DoF arm with its fingers in its own vertical plane has to swing its wrist across the fall to face it. Paths
  around the object (not tried by the expert; RL could find them) are the open question.
- `plan`/cradle's outcomes: caught 32%, knocked on the way 24%, in the jaws but slipped out 19%, touched but not
  held 13%, missed 5%, late 5%. Of starts with a clear intercept that still fail: knocked 41%, slipped out 29%,
  touched not held 12%, late 12%. Slipping out and not holding are the gripper's geometry: an open gripper props
  the upper part of an object, and the fixed jaw is a short paddle.

Judgement: the stock servos cost about half the catchable tips (expert ceiling 35% to 59-70%), and a 3x faster arm
gets almost all of that. Beyond it, the SO-101's configuration space bounds the task: sideways falls (two thirds
of the starts) stay at ~60% for any strategy and ~21% for one, because the straight path sweeps through the object
and the wrist can't face the jaw gap to a sideways fall. A 6-DoF arm (the YAM test) is the next check of that.
Meanwhile the stock arm is far from exhausted: a tip-only teacher gets 31%, three times the multi-task policy's tip
score. Spend: 24 L4 runs of ~1.5 h, about $30-35.

### Tip ceiling: YAM (2026-12-19)

The same tip test on a 6-DoF arm, the I2RT YAM, with (a) its real motors and (b) near-ideal actuators, to set beside
the SO-101's levels above. Code: `elbows_learn/scripts/so101_reactive/ceiling/yam/` (`yam_tip/` the robot and task,
`run/` the Modal train and eval, `launch.py`, `analyze.py`, `reachability.py`, `ready_pose.py`,
`check_actuators.py`). Results and logs: `runs/ceiling/yam/` (local).

**Model**: mujoco_menagerie `i2rt_yam/yam.xml` (MIT, I2RT Robotics; derived from I2RT's URDF), with the linear_3507
parallel gripper, stripped to its collision primitives (no meshes, 9 KB) with its own actuators removed and a
`gripper_frame_link` site at its grasp point. Joints 1-3 DM-J4340 (40:1, 27 N m peak, 52 rpm = 5.45 rad/s at 24 V),
joints 4-6 DM-J4310 (10:1, 7 N m, 200 rpm = 20.9 rad/s); links 0.264 and 0.245 m, ~0.25 m from wrist to fingertips,
4 kg; fingers are triangular plates that open 0-7.5 cm along the arm's vertical plane and reach 4.4 cm to one side
of the grasp point. Bodies are gravity-compensated (as I2RT's driver does).

**Matching the scenario**: `YamReactive` is `So101Reactive` with only the robot swapped (and the robot reads its
links from the MJCF): same table, objects, tip starts (base edge 8-14 cm from the ready gripper, never within 45 deg
of falling straight away from the base at the origin), reward, success (axis within 70 deg of vertical, at rest, arm
under 0.2 rad/s), 200-step episodes, rig randomisation (but `servo_response_scale` = 0: no response stage). Ready
pose: the gripper frame at the SO-101's ready gripper position (0.226, 0, 0.125), tilted 26 deg forward of down like
the SO-101's, fingers ~4.5 cm apart. Start noise halved on the three big joints (links twice as long). A held YAM
saves 8.6% (toward 16%, sideways 5%), close to the held SO-101's 5-6%.

**Actuators** (`yam_tip/actuators_*.toml`; DC-motor model with the back-EMF line, no setpoint limit or response
stage in either): real = the DM torque and speed limits, kp 300 / kv 5 (big joints) and 50 / 0.5 (wrist), within the
driver's MIT range (I2RT's own kp 80 would lag ~0.12 s with the back-EMF damping); ideal = the SO-101 ideal's
definition scaled to the YAM: stall 10x each joint's real peak (270 / 70 N m), no-load 20 rad/s, kp 3000 / 500. No
joint force caps (checked). 0.4 rad steps reach 90% in 100-120 ms (real, big joints; wrist 40-80 ms) and 40 ms
(ideal). The real YAM is already in the SO-101 fast3-to-ideal regime: stiff and unfiltered.

**Tip-only RL** (the critic lane's train.py, 12f34e2f, 80 min on one L4, 2 seeds, 4,096 starts: 33% toward, 67%
sideways). As is, it learns nothing on either YAM, for the reasons the SO-101 ideal run found: action 0 targets
mid-range, and white action noise moves a stiff arm far above the 0.2 rad/s that the rest reward needs. Variants
(training only; evaluation unchanged): `nogate` trains without the stillness gate on the rest reward, `ready`
starts the actor's mean at the ready pose, `std 0.03` starts the action noise at exp(-3.5). Success / fell (%):

| YAM | Held arm | as is | nogate | nogate + ready | nogate + ready + std 0.03 |
|---|---|---|---|---|---|
| real | 8.7 / 90.8 | 0.0 / 100 | 0.0 / 97.3 (saved 2.0) | 0.0 / 98.0 | **23.1 / 75.6** (seeds 23.3, 22.9) |
| ideal | 8.6 / 91.1 | 0.0 / 100 | 0.0 / 100 | 0.0 / 100 | 1.6 / 97.5 (0.5, 2.8) |

| Best RL, success % | toward | sideways | 12-24 cm | 24-36 | 36-48 | 48-61 |
|---|---|---|---|---|---|---|
| YAM real (nogate + ready + std 0.03) | 44.6 | 12.4 | 19.4 | 19.0 | 25.9 | 28.2 |
| SO-101 stock (above, as is) | 44 | 25 | 9 | 31 | 42 | 43 |
| SO-101 fast3 (above, ready) | 55 | 25 | 22 | 36 | 42 | 38 |

- **The real YAM's RL teacher reaches 23%, below the SO-101's 31-35%, and its sideways catches are half the
  SO-101's (12% against 25%)**; toward the base it matches stock SO-101 (45%). Training success was still rising at
  80 min (to 6-9% under noise), so this is not its ceiling; the comparison is across different exploration
  settings, chosen per arm to make RL work at all.
- **RL cannot train the ideal YAM** in any of four variants (best 1.6%), as for the ideal SO-101: exploration noise of
  std 0.03 still shakes a 270 N m arm. It says nothing about the ideal YAM's ceiling.
- **Failures** (real, best variant; first contact by the fingers or by another link, from per-episode records): no
  contact 43%, a non-finger link first 25%, fingers first 32% (of failures; 98% of failures fell). Successes are
  often arm-first (50% of arm-first episodes succeed against 13% of finger-first): the YAM props objects on its
  forearm or wrist rather than in its fingers.
- **Reachability** (`reachability.py`, 512 starts, optimistic: rigid-pivot fall prediction, local IK from the ready
  pose with 5 restarts, no path collision): a point 0.5-0.9 up the object's fall-side face at 20-50 deg tilt that the
  gripper reaches facing the object (within 60 deg), clear of the table, exists for only 48% of starts (72% without
  the facing condition), and in time for 43% (real speeds) / 46% (ideal). Speed hardly matters to it; distance from
  the base does (first 192 starts): 24% of starts whose object is 15-20 cm from the base, 16-39% at 20-30 cm, 74%
  beyond 30 cm; the YAM's fingers and wrist can't get low and close to its own base without touching the table.
  But it is a weak bound: the RL teacher catches 31% of the starts with an in-time intercept and 17% of the rest
  (propping on the forearm or wrist, which the check doesn't consider). It is cruder than the SO-101 expert's and
  not comparable to that one's "no start lacks an intercept".

Judgement: this does not cleanly separate configuration space from speed. The YAM is faster than the stock SO-101
(and its real motors put it near the SO-101's fast3-ideal levels) and has 6 DoF, yet its tip-only teacher catches
fewer tips (23% against 31-35%), sideways falls especially. Under this task's geometry, set by the SO-101, the
bigger arm's configuration space looks worse, not better: the objects start 15-35 cm from its base, where its long
links and wide fingers reach low and turn to face a fall less easily (the reachability check, by distance). Part of
the gap may be the RL setup (smaller exploration noise, still improving at 80 min) rather than the arm. So 6 DoF alone doesn't buy sideways catches; the reach envelope
around where objects start matters as much. A fair 6-DoF test needs either a YAM placement scaled to its size (base
further back) or a smaller 6-DoF arm (the SO-101 6-DoF variant), and an expert (`tip_expert.py` ported to the YAM)
rather than RL for the ideal level, since RL's exploration fails on stiff unfiltered arms. Spend: 4 rounds of 4 L4
runs (~1.6 h each, one preempted and rerun) and a smoke run, ~27 L4 hours, about $25-30.

**Rerun with room to move (2026-12-19)**: the YAM's ready gripper further out, placed for its size, 160 min of
training. `YAM_READY_X` puts the ready gripper frame at x = 0.30-0.50 m (same height and tilt) and moves the
table's far edge out by the same amount, so the table around the objects is the SO-101's. The base stays at the
origin, and the 8-14 cm rule, away-cone, objects, success rule and episode length are unchanged. Reachability
(`reachability.py`, 192 starts each), share of starts with an intercept the gripper reaches facing the object / in
time at real speeds:

| Ready gripper x (m) | 0.226 (SO-101's) | 0.30 | 0.35 | 0.40 | 0.45 | 0.50 |
|---|---|---|---|---|---|---|
| reachable facing (any time) | 49.0 | 68.2 | 76.6 | 77.6 | 79.2 | 82.8 |
| in time, real (toward / sideways) | 45.8 (57 / 39) | 60.4 (71 / 54) | 68.2 (79 / 62) | 75.0 (87 / 68) | 76.0 (79 / 74) | 77.6 (85 / 73) |

It plateaus from 0.40 (differences beyond it are within the sampling noise of 192 starts); 0.45 is used, the middle
of the plateau with margin from full reach (0.50 is near-outstretched). Held arm there: 8.7% (toward 10.9,
sideways 7.6).

Tip-only RL, real motors, the best variant above (nogate + ready + std 0.03), 160 min, 2 seeds, a checkpoint every
20 min, each evaluated on the same 4,096 tip starts (33% toward). Nothing in train.py is scheduled by the budget
(KL-adaptive learning rate, learnt noise), so the checkpoints are what a shorter run would have given. Success %
(seeds):

| Minutes | 20 | 40 | 60 | 80 | 100 | 120 | 140 | 160 |
|---|---|---|---|---|---|---|---|---|
| success | 6.5 | 11.2 | 18.0 | 24.3 (22.9, 25.7) | 29.7 | 33.2 | 37.0 | **40.1** (38.3, 41.8) |
| toward | 10.2 | 18.7 | 28.4 | 34.7 | 40.4 | 43.3 | 45.7 | 48.2 |
| sideways | 4.7 | 7.5 | 12.8 | 19.2 | 24.4 | 28.1 | 32.6 | 36.0 |

| Tip-only RL, success % | all | toward | sideways | 12-24 cm | 24-36 | 36-48 | 48-61 |
|---|---|---|---|---|---|---|---|
| YAM real, x 0.45, 160 min | **40.1** (fell 56.5) | 48.2 | 36.0 | 31.2 | 33.7 | 46.8 | 48.9 |
| YAM real, x 0.45, 80 min checkpoint | 24.3 | 34.7 | 19.2 | | | | |
| YAM real, x 0.226 (SO-101 placement), 80 min | 23.1 | 44.6 | 12.4 | 19.4 | 19.0 | 25.9 | 28.2 |
| SO-101 stock, 80 min | 31.4 | 44 | 25 | 9 | 31 | 42 | 43 |
| SO-101 fast3, 80 min | 34.8 | 55 | 25 | 22 | 36 | 42 | 38 |

- **With room to move the YAM catches 40% at 160 min, and sideways falls 36%**, against the SO-101's 25% at either
  speed. It is still rising (+3 points in the last 20 min), so this is not its ceiling.
- **At equal training (80 min) it is behind the SO-101** (24% against 31-35%): the YAM learns slower with this
  recipe (its small exploration noise, a heavier stiffer arm), so the fair comparison at a budget favours the
  SO-101, and at 160 min the YAM. The SO-101 runs were not run to 160 min.
- Moving out changed little at 80 min overall (23.1 to 24.3) but shifted catches from toward (44.6 to 34.7) to
  sideways (12.4 to 19.2): close to the base, falls toward it land on the arm; further out the arm can get around
  the object to face a sideways fall.
- Failures (160 min): no contact 22%, a non-finger link first 44%, fingers first 34%; 55% of episodes where a
  non-finger link touches first succeed (forearm and wrist props), 27% of finger-first ones.
- Spend: 2 L4 runs of ~3.5 h (training and 9 evaluations) plus the CPU sweep, about $6.

Revised judgement: given room, a 6-DoF arm with fast real motors gets well past the SO-101's tip catches, and the
gain is in sideways falls (36% against 25%), which is where the SO-101's configuration space was the limit. That
supports configuration space over speed for sideways falls, with the caveat that the two arms aren't compared at
equal training, and that the YAM's run hasn't plateaued.

## Perception for the real-robot test (2026-12-18)

Pipeline (`elbows_learn/src/elbows_learn/perception/`): a calibrated `CameraModel` (calibration file format in
`.notes/handoff-camera-calibration.md`, or a MuJoCo camera), `locate_cylinder` (a detection's centroid cast onto the
plane z = radius; its footprint gives axis and size), and `RollTracker` (a Kalman filter on the table with impact
handling and rest detection, returning the 13-value body state). `So101CatchRoll.observation(sim, state)` builds the
policy's observation from it. Detector: permissively licensed (YOLOX or MIT YOLOv9; Nick), first trained on synthetic
renders, real footage after calibration.

`elbows_learn/scripts/so101_catch_roll/perception_sim.py` runs v9 with perception in the loop in simulation: frames
at 30 FPS from the `front` camera (until the calibrated one is in the scene), a perfect detector from MuJoCo's
segmentation, latency, pixel noise and dropped frames. Findings:
- Tracker and observation conversion are right: fed true positions with 40 ms latency, v9 does as well as with exact
  state (81% against 75% on 32 starts). Latency up to ~40 ms is within what v9 trained with.
- v9 is very sensitive to velocity noise, because 0.03 m/s counts as at rest: 1 px of centroid noise took it from 75%
  to 16% with a tracker expecting 2 m/s^2 accelerations. Expecting 0.2 m/s^2, catching impacts by their large
  innovation, and snapping velocity to zero when recent measurements stay within 6 mm brought it to ~60% (32 starts).
- Detection error: 3.6 mm median (18 mm p95) with the arm clear; 10 mm median (24 mm p95) with the gripper within
  6 cm, from occlusion.
- On 96 starts (1 px noise, 5% dropped frames, 40 ms): 79% with perception against 88.5% with exact state.
  Discounting or skipping detections the arm partly hides made it worse (65%): the arm hides the object exactly when
  it is stopping it, so coasting on the old velocity shows a stopped object as still rolling. Kept, off by default.
- Next: train with an observation-noise model matched to these errors (a wrapper in `elbows_learn`; `elbows_sim` is
  frozen for the reactive autoresearch lanes), and synthetic data for the detector.
- Detector choice (2026-12-18). Inference runs on the Mac that runs robotd, within a 33 ms frame. Timings per
  640x480 frame unless noted (benchmarked in isolated environments, nothing added to the project):
  - RF-DETR-Seg Nano (Roboflow's default recommendation; Apache-2.0 for its instance segmentation sizes): too slow
    here. `predict()` 104 ms on the Mac's GPU (MPS), 149 ms on CPU; the network alone 63 ms on MPS at its 312x312
    input; ONNX Runtime 161 ms on CPU and 320 ms with CoreML (851 of 1,005 nodes supported, split into 108
    partitions). Its speed claims are for NVIDIA GPUs.
  - torchvision LR-ASPP MobileNetV3 (BSD-3, 3.2M parameters, binary object mask): 42 ms in PyTorch on MPS, but
    converted to CoreML 3.4 ms on the Neural Engine (0.9 ms at 320x240; 13 ms on CPU and GPU only). Chosen: one
    "rolling object" mask per frame, split into connected blobs. coremltools is tested with PyTorch up to 2.7, so the
    conversion runs in its own pinned environment.
- Segmenter v1 (2026-12-19): LR-ASPP MobileNetV3 from ImageNet, 3,000 steps (batch 16, 320 px crops) on the Mac's
  GPU in 41 min, on 8,000 synthetic renders (`perception/synthetic.py`: random cylinder sizes and materials, some
  translucent; random table, floor, distractors, arm pose, lights; camera anywhere opposite the arm). Held-out renders:
  centroid error 2.3 px median, IoU 0.74, finds the object in 92% of frames with one, 5% false positives on empty
  frames (validation swung widely mid-training and settled in the last third). CoreML export agrees with PyTorch on
  99.997% of mask pixels; 3.4 ms per 640x480 frame on the Neural Engine, ~4.8 ms with blob extraction in the project.
  Run: `runs/perception/segmenter_v1/`.
- The real-robot controller end to end (`deploy/so101_catch_roll/controller.py`, `controller_sim.py`: rendered frames
  from the `front` camera at 30 FPS, 40 ms latency, true object size), v9, the same 30 starts: 73% success (7% fell)
  with a perfect segmenter (MuJoCo's segmentation), 53% (13% fell) with segmenter v1. Paired by episode, the loss is
  mostly settling: 8 of the perfect segmenter's 22 successes ended "not at rest" with v1 (2 fell), while 4 of its 6
  unsettled episodes succeeded. Segmentation jitter reads as object velocity, the same weakness as before.

- v10 (2026-12-19): v9 trained on what the robot's tracker reports, through `rl/wrappers/tracked_object.py`: a
  batched torch twin of `RollTracker` (checked against it measurement by measurement) fed simulated detections at 30
  FPS, with per-frame error (2-8 mm per axis, log-uniform per episode), a per-episode bias (3 mm), 3% outliers, 0-15%
  missed frames, and detections shifted up to 15 mm away from a near gripper and missed more often; object delay
  20-60 ms plus each frame's age. 16k worlds on Warp, 40 min. Same 512 starts, CPU:

  | Policy | exact delayed state | simulated tracker |
  |---|---|---|
  | v9 | 86% (fell 7%) | 48% (fell 12%) |
  | v10 | 30% (fell 33%) | 79% (fell 10%) |

  v9's drop under the simulated tracker (48%) matches its rendered-frame result with segmenter v1 (53%), so the noise
  model reproduces the real pipeline's damage. End to end on the 30 rendered starts: v10 57% (fell 20%) with
  segmenter v1 (v9 53%), but 33% with a perfect segmenter (v9 73%), mostly "not at rest". v10 fits the trained noise
  rather than the object: it fails on clean observations. Run: `runs/catch_roll/warp_v10/`.
- v11: observation mixing in the spirit of classifier-free guidance's condition dropout (Nick): every detection error
  (jitter, bias, misses, outliers, occlusion, axis) scaled by 0.25-1.5 per episode; the policy isn't told which. v10
  held outliers, occlusion and axis error fixed and never saw jitter under 2 mm. No exact-state episodes: the arm
  always observes through the tracker, so its lag and gating stay in every episode (a first draft gave a quarter of
  episodes exact state; stopped before training).
  Results (`runs/catch_roll/warp_v11/`): training best eval 78.9%. 512 starts, success (fell): exact state 25% (39%),
  v10 noise 71% (15%), v11 noise range 70% (15%); v10 81%/77% on the same, so v11 is no better in the tracker sim.
  Fixed noise scale through the tracker (`eval_scale.txt`), v10 vs v11: 0x 83/81%, 0.25x 85/78%, 0.5x 84/79%,
  1x 80/68%, 1.5x 61/45%. So v10 did not overfit to noisy detections: it is fine with clean ones through the tracker.
  Its exact-state failure is the missing tracker, and its 33% end to end with the oracle segmenter comes from
  something the noise model lacks (to trace). End to end, 30 starts: segmenter v1 70% (fell 20%), oracle 47%
  (v9 53/73%, v10 57/33%); 30 starts is about +-9 points.
- Why v10/v11 fail on exact state (traced): not the noise. The tracker gives exactly zero vertical velocity, vertical
  spin and axis tilt, so the observation normaliser's variance for those inputs is ~1e-17 and its floor (eps 1e-8)
  scales them by ~1e4: the exact state's small vertical parts (bounces, spin about z, 99th percentile axis tilt 0.005)
  saturate them at the +-10 clamp. Exact state with only those three zeroed: v10 83%, v11 75%, as through the tracker.
  Swapping exact components into clean tracked observations one at a time showed it: horizontal velocity, spin,
  position and axis direction each change nothing. No effect on the arm (`RollTracker` also gives zeros), but any
  input constant in training is a trap for a later observation source: floor the normaliser variance or drop them.
- End to end, 200 starts each (+-3.5 points), success (fell): segmenter v1 v9 47% (20%), v10 56% (22%), v11 57% (21%);
  oracle segmenter v9 76% (10%), v10 48% (17%), v11 50% (17%) (`runs/perception/e2e_200/`). v11's 70% at 30 starts
  was luck; v11 = v10. The oracle used to render its mask when a frame arrived, 40 ms after it was taken; fixed
  (`OracleSegmenter.capture`), results unchanged.
- Why the oracle does worse than segmenter v1 for v10 (traced, 60 starts each): the arm hides the object from the
  front camera, and a perfect mask of the visible part locates the cylinder centimetres off. Error vs the mask's area
  relative to the episode's first frame: >=0.8: 12 mm median; 0.6-0.8: 24 mm; 0.4-0.6: 49 mm; <0.4: 50-67 mm (90th
  percentile ~95 mm). 44% of oracle measurements have under 60% of the area. Segmenter v1 misses most such frames
  (45% missed far from the gripper), so the tracker coasts instead of following a wrong position. Training's
  occlusion model (15 mm shift near the gripper) is far too mild, and the occluder is the whole arm along the line
  of sight, not only the gripper. On the real rig this depends on where the camera sits.
- Occlusion weighting in the controller (`occlusion_std`, default 0.12 m): a detection's visible fraction is its mask
  area over the cylinder's projected silhouette at the tracker's prediction (unhidden frames read 0.84-1.0; 1 -
  visible correlates 0.8 with position error); its measurement std widens to 0.12 m x the hidden fraction, and under
  20% visible it is dropped and the tracker coasts. Not dropped outright, since a caught object stays hidden under
  the gripper. 200 starts, same seeds, success before -> after: segmenter v1 v9 47 -> 57%, v10 56 -> 63%, v11 57 ->
  60%; oracle v9 76 -> 74%, v10 48 -> 50%, v11 50 -> 52% (`runs/perception/e2e_200_occlusion/`). It helps the real
  segmenter but leaves most of v10's oracle gap (50% vs 83% through the simulated tracker): still to explain.
  Recordings now save each detection's visible fraction and measured position, the object's size and the policy.
- Robot node (`deploy/so101_catch_roll/robotd.py`, `elbows-so101-catch-roll`): robotd's scene-camera frames and
  states in, plans out. Each episode the arm must start near the trained ready pose (`--go-ready` moves it there
  slowly); the policy starts once the tracked object rolls faster than 0.1 m/s, runs 4 s (training's episode) or
  until the object is unseen for 0.5 s, then robotd holds; Enter before each episode. 4 rad/s step limit (0.08 rad
  per 20 ms). `--dry-run` runs camera, tracker and policy without commanding; `--record DIR` saves frames,
  detections, tracker states and targets per episode, and `scripts/so101_catch_roll/overlay.py` renders them.
  Untested on hardware: no simulated robotd exists, so its episode logic is covered by unit tests only.

## Open decisions

- **Renderer.** Accept slow CPU rendering for the first `reach` runs, or build a batch renderer first? Recommendation: CPU first. Build the batch renderer before moving to the SO-101.
- **Algorithm for the end-to-end arm.** PPO reuses our code and matches the post-training direction. An off-policy method like DrQ-v2 or RLPD needs roughly 10× fewer frames, which matters while rendering is expensive. Recommendation: PPO with the asymmetric critic first. Switch to off-policy if frames prove too costly.
