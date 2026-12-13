# Post-training a world action model for the SO-101

Can a pretrained world action model (WAM) learn SO-101 skills from a small set of demonstrations, then improve
with RL in simulation? FastWAM is the starting model. Part of the [research overview](overview.md); datasets are
in [dataset notes](datasets.md), upstream integrations in [fine-tuning notes](../fine-tuning-pretrained.md).

## Status (paused 2026-12-13)

- **Done.** A stage 1, option 1 pipeline (frozen video expert, action expert trained from cached latents) with
  validation-based checkpoint selection, offline test scoring and closed-loop scoring in the MuJoCo LEGO scene.
  It runs about 5× faster than LeRobot's trainer.
- **First result.** Trained on 90 real LEGO pickups, the policy beats holding the measured state offline but placed
  0/8 bricks in simulation, and the action expert overfits within two epochs. The visual gap between recording
  and render, the SO-100-to-SO-101 joint mapping and the small dataset are confounded, so this does not yet say
  whether FastWAM is a good base.
- **Next step when resumed.** Train on the simulated expert placements from the
  [latent video-action project](latent-video-action.md) (`elbows-so101-varied-placements` volume, 250 verified
  placements, 210/20/20 scene split). They are rendered by the scored camera with native SO-101 joints, which
  removes the first two confounds, and a from-scratch camera CNN gives a baseline of 5/20 test placements
  unassisted. The stored frames are 128×96 (an 8×6 Wan latent), so first re-run the deterministic expert on the
  accepted seeds at 384×288, convert to the cached-latent format, train about 5 epochs (about $5 on one H100) and
  score on the same 20 test scenes, unassisted and with the expert approach handoff. If FastWAM clearly beats
  5/20, move to stage 2 (filtered BC on its own rollouts); if not, try the smaller heads below first.

## FastWAM in brief

- **Model.** Wan2.2-TI2V-5B video transformer plus a ~1B action transformer in one Mixture-of-Transformers
  with shared attention in all 30 layers. Text (UMT5-XXL, ~5.7B, 11 GB in bf16) and a single proprioception
  token enter both branches by cross-attention. The action transformer starts from Wan's weights, linearly
  interpolated from width 3072 to 1024. [Paper](https://arxiv.org/abs/2603.16666) ·
  [Code](https://github.com/yuantianyuan01/FastWAM) · [LeRobot](https://huggingface.co/docs/lerobot/fastwam)
- **Training.** No robot pretraining: Wan2.2 is fine-tuned per benchmark (LIBERO 2,000 demos; RoboTwin 27,500;
  an unreleased 60 h real towel-folding run). The VAE and text encoder are frozen and the whole 6B transformer is
  trained with action and video flow-matching losses weighted 1:1. Without the video loss, real towel folding
  fell to 10% success.
- **Inference.** One 5B pass over the clean current frames fills a key/value cache. Then 20 denoising steps run
  only the action transformer. No future video is generated. About 110 ms end-to-end on an RTX 4090.
- **Released weights.** LIBERO and RoboTwin checkpoints only, all trained on simulation. `lerobot/fastwam_base`
  (Apache 2.0) has LIBERO-shaped inputs and outputs and does not state its training data.

## Stage 1: behavior cloning base

All options below are behavior cloning on the action loss, optionally with the self-supervised video loss.
Hold SO-101 data, cameras, action chunking and evaluation fixed across options. Report success against number
of demos, training cost and per-chunk latency.

| # | Option | Trainable | Estimated cost per run (1× H100 on Modal) |
| --- | --- | --- | --- |
| 1 | **Video frozen, action head fully trained (start here)** | ~1.02B action transformer + new SO-101 action and state layers; no video loss | ~$15 per million samples (measured, cached path) |
| 2 | Video LoRA, action head fully trained | ~20M+ LoRA on video, action head, video loss on | ~$40–160 |
| 3 | Video LoRA, pretrained action head with LoRA | LoRA on both branches, new SO-101 layers | ~$40–160 |
| 4 | Full fine-tune (reference) | Whole 6B transformer, as in the paper | multi-GPU, 5–10× option 2 |

Costs for options 2 to 4 are estimates from parameter counts (2.4M samples, 25–35% GPU utilization). Option 1
through LeRobot's trainer measured about 3× slower than estimated ($76 per million samples); the cached path
below brings it to about $15.

### Code and storage

Recipes are in `elbows_learn/scripts/fastwam_so101/`; `modal_app.py`'s docstring has the commands.

- `policy.py`: builds FastWAM through LeRobot (`lerobot/fastwam_base` weights, SO-101 action and state sizes,
  unused cameras dropped) and runs its cached inference graph for training and chunk sampling.
- `latent_cache.py`: encodes every frame once with the Wan VAE, plus raw state, actions and text context.
- `train_cached.py`: equivalence check against LeRobot's training path, training, validation-loss checkpoint
  selection (`best.pt`, `last.pt`) and offline test scoring.
- `sim_rollout.py`: closed-loop trials in the latent video-action project's MuJoCo LEGO scene.
- Modal volumes: `elbows-fastwam-data` (converted dataset, latent caches under `latent-cache/`),
  `elbows-fastwam-weights` (base weights) and `elbows-fastwam-runs` (checkpoints and metrics). Local outputs are in `runs/fastwam-lego-*` (not committed).

**Implementation.** LeRobot 0.7.0's `fastwam` policy covers options 1 to 3 without code changes:
`--policy.freeze_video_expert=true` with `loss.lambda_video=0` (option 1) and `--peft.*` LoRA (options 2 and 3).
With `action_dim`/`proprio_dim` changed, it loads `lerobot/fastwam_base` and reinitializes only the
shape-mismatched action and state layers. LeRobot encodes frames with the VAE on every step and still runs the
video expert over the full future window when the video loss is off, which the cached path below avoids.

### Results

**LeRobot's trainer, both cameras (2026-12-10).** LeRobot 0.7.0 on one Modal H100, LEGO pickup data (90 training episodes,
front and side cameras at 224×224 each), batch 8, bf16, no gradient checkpointing, defaults otherwise
(33-frame window subsampled to 9 video frames, 32-step action horizon). 1,020,912,646 trainable of 6,020,700,358
parameters; only the action input/output layers and the state encoder were reinitialized from `fastwam_base`.
Steady state 0.55 s per step (data loading 0.005 s), **14.4 samples/s**, 46.6 GB peak allocated (49 GB per
nvidia-smi). Model loading took about 3.5 min, plus 15 s for data workers to start. At $3.95/h that is about
52k samples per GPU-hour, or about $76 per million samples; 10 epochs of the LEGO training split (~500k samples)
is about 10 h, roughly $40. Action loss fell from 2.0 to about 0.5 in 60 steps (sanity check only). Run log:
Modal app `ap-` link in the local `runs/fastwam-lego-profile-3/`.

**Cached latents (2026-12-10).** With the video expert frozen and the video loss off, the action loss depends
only on the current frame's clean latent: FastWAM gives the first frame timestep 0, and the
`first_frame_causal` mask stops it attending to future frames. Training can therefore run the inference graph
(one no-grad video prefill over a cached latent, then the action expert with gradients) and skip video decoding,
VAE encoding and the future frames. `latent_cache.py` encodes every frame once (56,865 frames, 48×1×14×28 bf16
latents, plus raw state, actions and the text context) into
`latent-cache/lego-pickup-clean-100@064c9e2/wan22-ti2v-5b-vae-224x448/` on the `elbows-fastwam-data` volume,
kept indefinitely. `train_cached.py` first compares itself with LeRobot's training path on two probe frames:
states, actions and padding match exactly; latents differ by at most 0.019 (mean magnitude 0.54) because the
cache encodes single frames rather than 9-frame clips; predicted action velocities differ by at most 0.05 (mean
magnitude 0.30) with identical latents, consistent with bf16 rounding in a different attention layout. An fp32
comparison would settle that last point. Throughput at batch 32: 0.43 s per step, **75 samples/s** (5.2× the
LeRobot trainer), 48 GB peak. That is about $15 per million samples; 10 epochs of the LEGO split costs about $7.

Further speedups to try: `fp32_attention=false`, `torch.compile`, and the Faster-WAM single-layer head.

**First trained policy, side camera only (2026-12-10).** The MuJoCo LEGO scene renders one camera, fitted to the
recording's side view, so this run trains on `observation.images.side` alone at 288×384 (4:3, a 48×1×18×24
latent; new cache `.../wan22-ti2v-5b-vae-side-288x384`). The equivalence check still holds (state, actions and
padding exact; prediction max difference 0.028 against mean magnitude 0.31). Ten epochs over the 90 training
episodes (15,659 steps at batch 32, 80 samples/s, 1.9 h, about $8) with validation loss on every 4th frame of the
eight validation episodes every 500 steps, fixed noise and timesteps. Validation loss fell from 2.09 to a minimum
of 0.139 at step 3,000 (1.9 epochs) and rose steadily to 0.237 by the end while training loss kept falling to
0.038: the 1B head overfits 90 demonstrations within two epochs. The step-3,000 checkpoint is selected.

Offline test score: every 15th frame of the four test episodes (164 windows), 10 denoising steps, mean absolute
error against the recorded commands in the dataset's units (arm −100..100, gripper 0..100):

| | Arm, first 8 | Gripper, first 8 | Arm, 32-step chunk | Gripper, chunk |
| --- | --- | --- | --- | --- |
| FastWAM, step 3,000 | 3.85 | 3.57 | 7.07 | 6.37 |
| Hold the measured state | 4.43 | 5.21 | 9.57 | 8.64 |

Closed loop in the MuJoCo LEGO scene (20 s, the latent-head rollout's two demonstration start poses × four
brick layouts, replanning every 8 ticks from the newest frame and measured joints, the same speed limit, joint
bounds and tracking guard): **0/8 placements, and no brick moved** (0.0 mm travel in every trial). From pose A
the arm reaches over the bricks, hovers above the pink one without closing, swings to the tray as if placing,
then lifts away; four of the eight trials ended in the tracking guard. From pose B it stays near the start
and keeps requesting shoulder-lift and elbow targets past the joint limits (429 and 175 of 600 ticks clipped
in one trial), never opening the gripper. The policy reproduces the task's coarse sequence from one start
but not the grasp. The visual gap between the recording and the render, the SO-100-to-SO-101 joint mapping and
90 demonstrations all remain possible causes; the small latent heads also scored 0/2 in this scene. Batched
inference for nine environments took 0.53 s per chunk on an H100. Modal runs:
[training](https://modal.com/apps/nick-3/main/ap-Gl7Tt1tE8h2N9UFTdmyMuj),
[closed loop](https://modal.com/apps/nick-3/main/ap-DhL7nW4rlXc9a33zJ5koMn); local outputs in
`runs/fastwam-lego-side/` and `runs/fastwam-lego-side-sim/` (per-trial MP4s and traces).

### Data

The LEGO set (`sandhyavs/lego-pickup-clean-100`: 102 SO-100 episodes, 30 Hz, two external cameras, one task) is
too small for a meaningful FastWAM result and serves to test the pipeline; it uses the latent video-action
project's train/validation/test episode split, and that project's MuJoCo LEGO scene replays its episodes and
scores closed-loop pickups. The simulated expert placements (see Status) are the next training set.
`ddduk/so101_pick_place_unified_success_v3` (128 episodes, Apache 2.0) is a real-data alternative. None of these
matches our rig's cameras and scene; closing that gap needs simulation demos rendered from our viewpoints or real
demos from our setup. The custom arm's forearm roll needs padding.

### Ablations within stage 1

- **Action head size.** Shared attention fixes the head's layer count (30) and attention width (3072), so
  attention projections dominate. Compare the default ~1.02B head with width 512 (~440M), width 256 (~200M),
  width 256 without text cross-attention (~110M), and a ~1–10M head outside the shared attention that reads
  cached video features (the [latent video-action controller](latent-video-action.md)). Smaller heads may
  generalize as well from few demos and cut the 20-step denoising cost.
- **Faster-WAM depth.** Faster-WAM (arXiv 2608.02365, not the unrelated hustvl paper 2608.04404) uses a
  single-layer, ~28.6M action expert that mixes keys and values from all 30 video layers per head (Lite
  KV-Fusion), optionally with no text or state input to the action expert. LeRobot implements it as
  `--policy.action_expert_layers=1 --policy.lite_kv_fusion=true` (plus `retracted_1d_rope` and
  `world_model_only_conditioning`), initialized from `fastwam_base`. It is the cheapest head-size point to test.
- **Action head initialization.** Wan-interpolated (FastWAM default) vs. random vs. the LIBERO-trained head.
- **Proprioception.** One cross-attended token from a single timestep vs. a short state history fed to the
  action tokens.
- **Language.** Text embeddings vs. a learned constant or nonverbal goal token, which removes the text encoder.

## Stage 2: RL post-training in simulation

After the stage 1 policy works in sim, freeze and merge the video branch, cache its features per frame and train
in MuJoCo. Compare options against the stage 1 policy on the same tasks and seeds.

| # | Option | Idea | Expected trade-off |
| --- | --- | --- | --- |
| 1 | **Filtered or advantage-weighted BC (start here)** | Roll out in sim, keep or upweight successful rollouts, retrain with the stage 1 loss | Reuses the BC pipeline. Improves reliability; rarely discovers new strategies |
| 2 | Noise-space steering (DSRL) | A small RL policy selects the initial noise of the frozen action denoiser | Very cheap, no gradients through the large model. Limited to behaviour the base policy can produce |
| 3 | Residual RL | A small RL policy adds corrections to the BC action | Cheap; suits precision and fast reactive corrections |
| 4 | Policy gradient through denoising (DPPO, ReinFlow, flow-GRPO, πRL) | Treat each denoising step as a stochastic action and run PPO or GRPO | Most flexible. Practical with a small head and cached video features; expensive with the 1B head |

Method names are from memory; check each paper before implementing. Our PPO recipes
(`elbows_learn/rl/recipes/`) cover state-based SO-101 tasks; a pixel-based manipulation task with rendered camera
views is still needed.

## Later: mid-training before the SO-101 post-train

- **Video-only mid-train.** Continue the video loss on robot and human manipulation video (DROID, AgiBot World,
  Galaxea, SO-100/101 community data, egocentric human video). No action alignment needed. Expensive with the 5B
  backbone (likely thousands of GPU-hours); cheaper with Cosmos-Predict2.5-2B or a small transition module over
  frozen, cached latents.
- **Action mid-train across embodiments.** Per-embodiment input and output projections around a shared core
  (GR00T, LingBot-VA 2.0), padded action vectors (π0), or latent actions inferred from video.
- **Measure.** SO-101 success against number of demos, with and without each mid-train.

## Open questions

- Does the frozen Wan video branch, without SO-101 video co-training, give the action head enough
  control-relevant features?
- How much does the LIBERO-trained action head transfer to SO-101 joint actions compared with Wan interpolation?
- Can the direct-action policy react to a new frame soon enough for System 1 control at 30 Hz?
