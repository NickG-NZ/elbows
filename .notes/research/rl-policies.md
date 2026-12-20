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

## Results and sub-notes

Results live in `rl-policies/`, one file per thread, so this page stays the plan:

- [Catch-roll teacher](rl-policies/catch-roll-teacher.md): privileged-state PPO on `so101_catch_roll`, v1-v8 (2026-12-10 to 12-17).
- [Training throughput](rl-policies/training-throughput.md): CPU, Modal and MuJoCo Warp; the grid results and the plateau (2026-12-17/18).
- [Reactive teacher](rl-policies/reactive-teacher.md): one policy across roll, tip, wobble and still on `so101_reactive`, and the scripted tipping expert (2026-12-18).
- [Reactive autoresearch, task version 2](rl-policies/reactive-autoresearch-v2.md): what the lanes found (2026-12-18 to 12-20).
- [Tip ceiling](rl-policies/tip-ceiling.md): faster servos and a YAM, to separate speed from configuration space (2026-12-19).
- [Perception for the real-robot test](rl-policies/perception-real-test.md) (2026-12-18).

## Open decisions

- **Renderer.** Accept slow CPU rendering for the first `reach` runs, or build a batch renderer first? Recommendation: CPU first. Build the batch renderer before moving to the SO-101.
- **Algorithm for the end-to-end arm.** PPO reuses our code and matches the post-training direction. An off-policy method like DrQ-v2 or RLPD needs roughly 10× fewer frames, which matters while rendering is expensive. Recommendation: PPO with the asymmetric critic first. Switch to off-policy if frames prove too costly.
