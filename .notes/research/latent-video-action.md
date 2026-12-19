# Latent video-action control

Part of the [System 1 investigation](system-1.md). Can a lightweight SO-101 policy learn from video what a successful maneuver looks like, then act on a compact representation of that future at 30 Hz? Object stabilization is the first application. The longer-term interest is whether more interaction data can extend the same architecture to other skills.

The [next pickup experiments](#next-pickup-experiments) cover real-camera augmentation and randomized simulation.

## Motivation

*Proposed 2026-12-07.*

**Nick’s proposal.** Video generation is useful supervision. At execution time, a planner could generate a short sequence of latents and an inverse dynamics model could read them directly to command the full arm and gripper. A still smaller representation might make the future itself cheaper to generate. The action head should keep responding to fresh observations while the planner runs asynchronously. Giving the planner access to its previous plan, or the portion still ahead, is an additional possibility.

**GPT6.2 Astra’s recommendation.** Separate two questions. First, can a small action head recover the intended motion from the video model’s existing latents? Second, how much further can we compress those latents before we lose control-relevant detail? Use recorded futures to answer the first question before investing in a predictor. In the mug-and-bottle example, a successful representation needs to preserve the onset of the tip, the direction of the arm’s response and when contact has to occur. Image quality alone is a poor measure of that information.

## Starting point in Mirror

*Self-Improving Video-to-Action Models* (Mirror) uses a visual planner and an inverse dynamics model. In its Minecraft setup, the Wan VAE represents four subsequent video frames with one 12 × 20 × 48 spatial feature map, which is patchified into 60 planner tokens. The initial frame has its own encoding. Eight **future latent steps** therefore cover 32 future frames and contain 480 planner tokens at that resolution. Eight **compact plan tokens** would be a new, substantially tighter bottleneck. The paper also trains its Minecraft action model on observations passed through a VAE round trip to resemble generated plans. [Mirror, Appendices A.1 and B.1.6](https://arxiv.org/html/2610.24177v1)

## First controller to build

*Design and ablations recorded 2026-12-08.*

**Working choice.** Keep three recent observations and four planned latent steps individually accessible until the action readout. Spatial features can mix across time so the head can detect motion. The feature at a given location still has a source, a position and a time. This lets the controller compare what the object actually did with what the plan anticipated.

| Path | Initial parameterization |
| --- | --- |
| Observed motion | Run the same small IMPALA-style 2D CNN on each camera frame separately. Keep its spatial feature grid. With one 30 Hz camera the three capture times are nominally −67, −33 and 0 ms. Cache the two older grids and encode only the new frame on each tick. |
| Planned motion | Project each of four consecutive frozen Wan latent maps into the controller width, retaining a spatial grid per step. Cache the projected maps when the plan arrives. With Mirror’s four-frame temporal stride, these four intervals span 16 source frames. Derive their times from the source frame rate. Use that same interval for the decoded-video comparison. |
| Fusion | Add 2D position, an observed/planned embedding and time relative to the current control tick. For a plan step, encode its interval relative to now and the age of the source observation. Start with two attention blocks, width 128 and four heads. Keep the seven sets of spatial tokens through both blocks. A single action query conditioned on measured joint state and a nonverbal task-goal embedding reads them by cross-attention. |
| Command | Use an MLP to predict the next five SO-101 arm joint targets and the gripper target in one pass. Train against normalized recorded commands with a Huber loss. A fresh observation can change the entire command, including the direction of travel, while the same plan is still in use. |

Start with the recorded-future experiment below. For closed-loop training, include examples in which the plan still shows a successful mug pickup while the live frames show the neighboring bottle starting to fall. A paired simulation rollout can supply the undisturbed plan and an expert recovery can supply the action target on the disturbed branch. This gives the head examples where following the plan and achieving the task require different immediate actions. In evaluation, generate every plan from information available at its issue time.

### Parameterization questions and ablations

Run the decoded-video versus latent-map readout first. Then change one choice at a time, reusing trajectory splits, disturbance seeds, action labels and task goals. Match head capacity where practical and report latency for each variant.

Two generalist policies motivate the history comparison. Octo groups patch tokens by observation time, then gives its diffusion head a compact readout. π0.7 compresses history sampled one second apart into the token budget of one frame and can take a generated visual subgoal. Our experiment asks which representation preserves enough motion over 67 ms to redirect the arm. [Octo, §III-A](https://arxiv.org/html/2405.12213v2#S3.SS1) · [π0.7, §VI](https://www.pi.website/download/pi07.pdf#page=6)

| Question | Comparison |
| --- | --- |
| Do we need direct access to recent motion? | Compare three ordered observations with one current frame, then with a learned summary of the same three frames. Include trials with the cylinder at the same position moving in opposite directions. Vary frame spacing separately from frame count. |
| How much of the visual plan matters? | Hold observation history fixed. Compare four ordered future steps, the endpoint alone and no visual plan. Then vary the spatial tokens per step at fixed horizon. Check whether contact timing is already lost inside the VAE’s four-frame intervals. |
| Does the head use timing and source? | Remove relative-time or observed/planned embeddings separately. Vary plan age at fixed scene state. Compare a shared RGB stem for observed and decoded frames with separate stems in the decoded-video variant. |
| What needs to run at camera rate? | Compare one command per fresh frame with executing a short action chunk before reading the camera again. Keep the actuator command rate fixed. Separately test whether the planner benefits from its time-aligned previous plan. |
| Does action-aware video training help? | After establishing frozen-latent performance, add a compact learned transition code between adjacent maps and retrain the head. Compare with the same frozen visual features and robot action labels. Test on both arm-induced motion and an object rolling independently. |

Prioritize stabilization **and** original-task completion. Measure disturbance-to-first-appropriate-command delay, p95 capture-to-applied-command age and clean-trial performance. A timely reach in the wrong direction scores as a failed recovery.

### WAMology and the SO-101 experiment

*2026-12-18.* NVIDIA’s WAMology makes future DINOv2 patch features a candidate for the compact visual plan. Our [earlier DINOv2 experiment](#learning-local-grasp-corrections-from-signed-geometry) used current images to estimate grasp error. Here the question is whether predicting where the jaws and object will be helps a policy choose its next full-arm action. [WAMology, §5.5](https://arxiv.org/html/2612.29375v1#S5.SS5)

**What the authors tested.** They randomly initialized the dynamics transformer, kept pretrained DINOv2-L with registers frozen, and also supplied frozen RynnBrain VLM features. They reduced each normalized DINO patch feature to 128 channels with training-set PCA, grouped four frames per latent, and matched frame timing and spatial grid across target types. On DROID-trained 5B models, changing the future target from Wan VAE to DINOv2 raised zero-shot RoboLab-120 success from 17.9% to 31.5%. At 1.3B the gap on that benchmark was inconclusive, and the VAE led on in-domain RoboDojo (10.2% vs. 7.6%). The paper’s strongest deployed recipe retained a video-pretrained Wan 2.1 backbone and VAE. Its hardware result and the DINO target ablation answer different questions. [Target comparison, Fig. 8](https://arxiv.org/html/2612.29375v1#S5.SS5) · [Final recipe and real-robot results](https://arxiv.org/html/2612.29375v1#S6)

**First comparison.** Keep the [full-arm ACT baseline](#full-arm-act-baseline-for-the-paired-target-dataset) as the reference on our 128 paired-target demonstrations. Use the same front and wrist observations, initial target mask, measured joints, action labels and layout splits for the following three variants. In the two prediction variants, share the observation encoder between the action and future branches so the future loss can train features used by both.

| Variant | What the action head can use at deployment | What it tests |
| --- | --- | --- |
| A. Action cloning | Current observations and task inputs | Reference pickup and placement success |
| B. Add a future-feature loss | Same inputs as A. A small predictor learns future DINO patch grids during training and can be omitted at deployment. | Does future supervision alone improve control? |
| C. Read the predicted future | Same inputs plus the predictor’s time-ordered patch grids | Does the forecast help enough to pay for generating it? |

Cache frozen targets from each view offline. Fit any PCA on training layouts only. In C, feed the action head the model’s own forecast during training and rollout. Recorded future grids are reserved for a separate oracle diagnostic. To isolate the target choice, repeat C with Wan VAE grids at matched spatial and temporal resolution, head capacity and training budget. First check that each predictor beats copying the current features forward around jaw closure or object motion. A low average feature error on a stationary tabletop is easy to obtain.

**Why these controls matter.** On RoboLab-120, WAMology’s reference got 2.6% without future supervision, 13.9% with the future loss but no action access to future tokens, and 38.4% with both. Under camera viewpoint shifts, access to the forecast sometimes *lowered* success. Evaluate our variants on the same held-out layouts with the usual camera mount, a shifted mount, and a target displaced after the initial mask. Score correct-target lift and placement, empty closures, and time from displacement to an appropriate command. Add expert disturbance-recovery trajectories before drawing conclusions about catching from routine pickups. [World-modeling ablations, §5.1](https://arxiv.org/html/2612.29375v1#S5.SS1)

**Spatial detail, history and latency.** Our initial target covers a median of 26 pixels, and ACT’s final grid is 3 × 4 per view. Preserve a denser wrist grid as an experimental condition before shrinking the plan to a handful of tokens. Test recent frames against current-only input at a fixed replan rate. WAMology saw fewer repeated empty grasps with history, but its DROID protocol also changed how many actions ran before replanning. Its low-latency full recipe still took 208 ms per chunk on an H100. For a 33 ms reaction budget, time the fresh observation-to-command path separately from the asynchronous predictor, and record the age of the plan the controller actually used. [Compression, §5.4](https://arxiv.org/html/2612.29375v1#S5.SS4) · [History, §5.6](https://arxiv.org/html/2612.29375v1#S5.SS6) · [Serving latency, §6.1](https://arxiv.org/html/2612.29375v1#S6.SS1)

Two inexpensive checks for later ACT runs are evaluating raw and exponential-moving-average checkpoints on identical validation rollouts, and comparing absolute joint targets with offsets from the current measured joints. WAMology’s preferred action representation changed across embodiments. Keep both choices fixed during the future-target comparison. [Training protocol, §4.5](https://arxiv.org/html/2612.29375v1#S4.SS5) · [Action representation, Table 21](https://arxiv.org/html/2612.29375v1#A4.SS8)

## What LingBot-VA 2.0 does

LingBot trains a control-oriented visual tokenizer and a causal diffusion transformer from scratch. The tokenizer is a ViT autoencoder with pixel reconstruction and a frozen pretrained Perception Encoder as a semantic teacher. The initial frame is encoded separately. Later visual tokens cover four frames apiece. The tokenizer retains their temporal order. [LingBot-VA 2.0, §§2.2 and 4.1](https://arxiv.org/html/2607.08639v2#S2.SS2)

**Actions enter twice.**

1. **Unlabeled video.** With the visual tokenizer frozen, an inverse model reads adjacent visual latents and infers a compact transition code. A forward model must recover the second latent from the first and the code, with a reverse consistency loss. This supplies a training target from video alone. A code can describe a bottle tipping under gravity as well as a hand moving it. Executing a save on the SO-101 still requires grounding in robot actions. [LingBot-VA 2.0, §2.2.2](https://arxiv.org/html/2607.08639v2#S2.SS2.SSS2) · [RepWAM tokenizer](https://wdrink.github.io/RepWAM/)
2. **Labeled human and robot trajectories.** Video and action experts share causal attention. The action expert reads the predicted visual transition and generates its commands. The implementation projects padded 30-dimensional action vectors into 768-dimensional tokens and projects back to command space. Human and robot trajectories have separate input and output projections. Human hand-root poses and finger tracking supply motion and aperture targets. Deployment uses the robot projections. [LingBot-VA 2.0, §2.3.5](https://arxiv.org/html/2607.08639v2#S2.SS3.SSS5) · [Action expert, §4.1.1](https://arxiv.org/html/2607.08639v2#S4.SS1.SSS1)

Their asynchronous policy conditions a forward prediction on the executing action chunk, prepares the next chunk and replaces the imagined outcome with the observed one when feedback arrives. Table 3’s 225 Hz is **32 commands per 142 ms of inference**. Our criterion is whether a distinct camera frame can change the next applied command every 33.3 ms. [LingBot-VA 2.0, §§2.3.7 and 4.4](https://arxiv.org/html/2607.08639v2#S4.SS4) · [Authors’ execution diagram](https://technology.robbyant.com/lingbot-va-v2)

The tokenizer is worth an ablation. In the authors’ matched 1.3B RoboTwin experiment, replacing the Wan tokenizer raised mean easy/hard success from 78.0/76.0% to 86.6/83.1%. That comparison changes the tokenizer as a whole. For our budget, first test whether a small transition module on frozen features improves recovery before investing in a new visual tokenizer or diffusion backbone. [LingBot-VA 2.0, Table 2](https://arxiv.org/html/2607.08639v2#S4.T2) · [RepWAM ablations](https://wdrink.github.io/RepWAM/)

## First milestone — can the action head read the plan?

*Milestones and runtime test proposed 2026-12-07. The three parts of the first experiment were enumerated 2026-12-08.*

Start offline with synchronized SO-101 camera frames, measured joint state and executed commands, from simulation or recordings. At time (t), supply the live observation and joint state plus a representation of the recorded future. Train the head to predict the command that was applied. The realized future is deliberately privileged here. It isolates what the representation can convey before planner errors enter the experiment.

1. **Generate actions directly from video latents.** Train the action head to read the planner’s VAE latents before RGB decoding.
2. **Learn a more compact plan representation.** Compress those latent maps into fewer tokens while preserving the motion and contact timing the arm needs.
3. **Run control asynchronously using the latest observations.** On each tick, combine fresh camera and joint observations with the latest available plan while the planner computes its successor.

| Variant | Future supplied to the head | What gets trained |
| --- | --- | --- |
| 1. Decoded video | Encode the recorded clip with a frozen VAE and decode it back to frames. This adapts Mirror’s action-decoding stage to the SO-101. | An SO-101 inverse dynamics head that reads the decoded frames. |
| 2. Existing latent maps | Supply the exact same VAE output immediately before decoding. | A separate SO-101 head with a latent-map input. The VAE stays frozen. |
| 3. Compact plan tokens | Compress those same future maps into a small set of learned tokens. Eight is a starting hypothesis. | A compressor and its own action head, trained together. Action supervision encourages the bottleneck to retain contact-relevant information. |

Run **1 versus 2 first**, alongside an observation-and-state-only head to check whether future information helps. Each variant needs its own trained input path. Match rollouts, action labels, live inputs, action-head capacity and trajectory-level splits. Report held-out command error around disturbance onset and first contact as well as over the whole sequence. Swapping a save plan with a continue-reaching plan from a matched initial state tests whether the prediction actually depends on the supplied future.

Measure batch-one latency from available plan latents to command, including RGB decoding and visual re-encoding in variant 1. Variant 2 can save that cost while leaving the cost of sampling the planner’s latent maps intact. Both use recorded futures for this milestone. Porting Mirror’s planner and online self-improvement loop would be a separate experiment.

## Second milestone — generate a compact future

If direct latent readout works, try variant 3. During training, a video decoder can reconstruct the future from the compact tokens **and the current image**. Giving it the current image makes it cheaper to carry forward static appearance. The action head also reads current observations and proprioception. Its loss encourages preservation of subtle but consequential changes, such as a bottle starting to rotate. Vary token count and check both control accuracy and prediction cost.

Train a causal predictor to produce these plan tokens from observations available now and the task intent. Evaluate the action head on predicted tokens as well as tokens encoded from realized futures. If even the latter lose contact timing, revisit the bottleneck. If they work and predicted tokens fail, investigate the predictor and the distribution of plans used to train the head. Only closed-loop trials can establish whether this improves stabilization.

The offline readout comparison leaves the closed-loop training route open. Simulated interaction can post-train a pretrained video-action policy or train the full controller with RL. Track real SO-101 data used for calibration, training and evaluation separately when assessing transfer. [Research overview](overview.md)

## Runtime and closed-loop test

Refresh the latent plan in the background. On each control tick the action head reads the latest completed plan, its age, fresh sensory features and measured arm state. It can change the next command when the bottle tips while a new future is still being generated. Train with realistic plan ages and measure capture-to-applied-command latency with the predictor running. For plan refresh, compare predicting from the current scene and intent alone with conditioning on the whole previous plan or its time-aligned remainder. Check both continuity during steady motion and responsiveness when the old plan becomes obsolete.

Use matched mug pickups with a neighboring bottle. On some trials the bump settles on its own. On others the bottle needs support before the mug pickup can finish. Human-hand demonstrations can show the full sequence from reach through contact and back to the task. Paired simulation branches can show what would have happened had the arm continued reaching. Score whether the bottle remains upright **and** the mug reaches its destination by the deadline. Report both trial types, latest disturbance onset the arm can recover from, and p95 observation-to-command age against the 33.3 ms tick budget.

## First SO-101-family policy head pilot

*Pilot, training-duration study and dense-history comparison recorded 2026-12-09.*

Use the real LEGO pickup recordings for a single-task imitation test. The public set has 102 episodes and 56,865 synchronized 30 Hz ticks (31 min 36 s), with two external cameras, measured joint positions and commanded targets. The source identifies the follower as an SO-100. The pilot uses the higher-angle external view and the task “Place the lego blocks in the tray.” The 12 training episodes yield 786 sampled decision points. Four separate evaluation episodes yield 300. Split by episode before constructing overlapping windows. [Source metadata](https://huggingface.co/datasets/sandhyavs/lego-pickup-clean-100/blob/064c9e2bcf9e5730aa919d724710a00cfd0e165d/meta/info.json)

At the last completed tick, each head sees the FLUX video VAE’s spatial maps for ticks −7 and 0, with the corresponding measured positions and issued commands. Both heads predict the change from the last command to the next one for all five joints and the gripper. One also sees three ordered latent maps from recorded future frames +1 through +9. This is privileged supervision for the readout experiment. Both 97,942-parameter heads use the same initialization, training-only scales, Huber loss and schedule. The FLUX weights are frozen.

Compare the two heads with holding the last command and continuing its recent velocity. Report per-joint error in the dataset’s native units, arm and gripper separately, and the same metrics for the moving subset. The movement threshold is set from training episodes. On 16 prespecified held-out windows, also compare the future-conditioned head with an actual FLUX forecast and FLUX’s native action prediction. The pretrained FLUX corpus includes this dataset, so these episodes test generalization of the new heads within a familiar setup. Closed-loop success, perturbation recovery and transfer to our hardware require separate evaluations.

The implemented [action head](../../elbows_learn/src/elbows_learn/reactive/latent_head.py) applies a shared 1×1 convolution (96 to 16 channels), GELU and 3×3 spatial average pooling to each 8×8 latent map. Each of the five temporal slots occupies a fixed position in the input vector. Three zero slots represent an absent future in the observation-only baseline. Concatenating the 720 visual features and 24 normalized robot values gives 744 inputs. A 128-unit hidden layer with LayerNorm and GELU feeds six linear outputs. Adding the predicted change to the last issued target gives the next full-arm and gripper target. The head learns the fixed LEGO task; the frozen FLUX planner receives its text instruction when generating a forecast.

### Single-camera run, 2026-12-09

Both heads trained for 35 epochs on the higher-angle external view. The table reports mean absolute command errors on the four held-out demonstrations in the dataset's native units. Each arm value averages the five arm joints. The moving subset contains the 59 windows above the training set's 75th-percentile normalized arm movement.

| Input or baseline | Arm (300 windows) | Gripper (300 windows) | Arm while moving (59 windows) |
| --- | ---: | ---: | ---: |
| Repeat the last command | 0.563 | 0.490 | 1.466 |
| Continue recent velocity | 0.316 | 0.557 | 0.657 |
| Observation-only head | 0.415 | 0.612 | 0.640 |
| Head with recorded future | 0.383 | 0.674 | 0.635 |

The recorded future improved aggregate arm error and increased gripper error. Continuing recent velocity had the lowest overall arm error. The 16 equally spaced forecast checks included zero windows above the motion threshold. On those 16, supplying the FLUX forecast gave 0.402 arm error, compared with 0.371 for observations alone and 0.190 for recent velocity. These are offline next-command comparisons on ordinary pickups.

For a post-hoc forecast check, keep the original weights and threshold. Within each held-out episode, select four evenly spaced indices among the windows above that threshold. Across these 16 distinct moving windows, arm/gripper errors were 0.607/0.550 for observations alone, 0.553/0.567 with a generated FLUX future and 0.522/0.705 with the recorded future. Continuing recent velocity scored 0.719/0.469. FLUX's native action head scored 0.230/0.460. The generated future helped the small head match arm motion on this subset, while the gripper metric favored the observation-only head. The selected episode and frame indices and per-joint errors are in `moving_forecasts.json` alongside the checkpoints.

The [Modal recipe](../../elbows_learn/scripts/so101_latent_head/modal_app.py) stages the public data on CPU and trains on one H100. The completed run wrote `observed_only.pt`, `future_readout.pt`, and `metrics.json` under `runs/so101-lego-head/`.

### How long to train the LEGO heads

The original 35 epochs were enough for both heads to start overfitting the 12 demonstrations. To isolate training duration, keep the same camera, frozen encoder, head, 786 training windows, batch size of 64 and AdamW settings. Train each head for 200 epochs (13 optimizer steps per epoch) with seeds 42, 43 and 44. Evaluate after every epoch on eight additional demonstrations (527 windows). Select one epoch per head by minimizing validation Huber loss, scaling the six command deltas by their training-set RMS and weighting each joint, validation episode and seed equally. Score the original four test demonstrations (300 windows) after selecting both epochs. The seed-42 rerun reproduced the original epoch-35 arm and gripper MAEs to six decimal places.

| Head | Selected epoch | Validation loss at selection | At epoch 35 | At epoch 200 | Test arm MAE, epoch 35 → selected | Test gripper MAE, epoch 35 → selected |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Observations alone | 20 | 0.1579 | 0.1661 | 0.2023 | 0.413 → 0.382 | 0.644 → 0.593 |
| Observations + recorded future | 26 | 0.1532 | 0.1570 | 0.1742 | 0.383 → 0.364 | 0.675 → 0.591 |

Values are means across three seeds. From the selected epoch to epoch 200, training loss fell from 0.0955 to 0.0028 for observations alone and from 0.0623 to 0.0023 with the recorded future. Leaving out any one validation demonstration moved the observation-only choice to epoch 20 or 22 and always selected epoch 26 for the future-conditioned head. Individual seeds favored epochs 16–36 for the latter, so 26 is a choice for this training recipe.

Continuing the recent joint velocity still gave the lowest overall test arm MAE (0.316). On the 59 moving windows, the selected heads scored 0.657 for observations alone and 0.626 with the recorded future, against 0.657 for recent velocity. These runs measure one-step imitation on routine pickups. The future frames come from the demonstrator. The next data-scaling experiment should increase the number of independent training demonstrations while keeping validation and test episodes fixed and selecting the epoch again.

Reproduce with `modal run elbows_learn/scripts/so101_latent_head/modal_app.py --adequacy`. The run directory `runs/so101-lego-adequacy/` contains the per-epoch curves, test metrics and six selected checkpoints. Run `python elbows_learn/scripts/so101_latent_head/plot_adequacy.py runs/so101-lego-adequacy` to render the figure. [Training and selection code](../../elbows_learn/scripts/so101_latent_head/adequacy.py) · [Completed Modal run](https://modal.com/apps/nick-3/main/ap-gCDFavuarbHH6WqY5GtRge)

### All eligible ticks and dense robot history

Train on the 90 LEGO demonstrations outside the existing eight validation and four test episodes. Use every tick with seven preceding ticks and eight following ticks in the same episode. This gives 48,759 training, 4,195 validation and 2,381 test windows. A matched control uses 6,270 windows from the original 12 training episodes. Compared with the earlier pilot, the shared window ends at +8 because the causal heads only need labels through that tick.

Each head sees frozen FLUX features from the same high-angle camera at ticks −7 and 0. Supply either robot positions and commands at those two ticks, or all eight state/command pairs through tick 0. Predict either a single six-joint offset or eight offsets, each relative to the latest issued command. Each of the eight outputs has its own training-set normalization per joint. The eight-step head predicts out to 267 ms and can issue its first command at the next 33 ms tick. All inputs are causal. The study measures offline command prediction.

Use seed 42, AdamW at 0.001, weight decay 0.01 and batches of 64. Compare models on the first command by averaging validation Huber loss equally over six joints and eight episodes. Save the minimum and stop after eight epochs without a new minimum or at 60 epochs. Score the four test episodes once the four models have selected their checkpoints.

| Model or baseline | Best / final epoch | Next-tick arm MAE | Next-tick gripper MAE |
| --- | ---: | ---: | ---: |
| 12 demos, two history ticks, one output | 12 / 20 | 0.349 | 0.556 |
| 90 demos, two history ticks, one output | 13 / 21 | 0.238 | 0.423 |
| 90 demos, eight history ticks, one output | 21 / 29 | 0.215 | 0.372 |
| 90 demos, eight history ticks, eight outputs | 20 / 28 | 0.247 | 0.408 |
| Hold latest command | — | 0.566 | 0.515 |
| Continue mean velocity over seven ticks | — | 0.316 | 0.536 |
| Continue velocity from the last tick | — | 0.133 | 0.289 |

The table shows MAE on all 2,381 test windows in dataset command units. At the partway check, the eight-history one-step head's first-command validation Huber had fallen from 0.0986 to 0.0601 by epoch 8. It reached 0.0508 at epoch 21 and ended at 0.0524. More demonstrations reduced test arm error by 32% with the two-tick architecture held fixed. Dense robot history reduced it by a further 10%. Last-tick velocity still achieved lower first-command loss on each of the four test episodes. The eight-output head overtook last-tick velocity on test arm MAE at horizons 7 and 8. At tick 8, its arm/gripper errors were 2.397/3.371 versus 2.707/4.487 for last-tick velocity.

The prespecified whole-arm onset, braking and reversal criteria found zero test windows. In a post-hoc diagnostic, compare each joint's three-tick mean velocity on either side of the decision. Define quiet as at most 0.05 and active as at least 0.15 times that joint's training-set RMS one-tick command change. Onset goes from quiet to active, braking from active to quiet, and reversal changes sign while active on both sides. Only evaluation labels use subsequent commands. The table scores the affected joint at the first predicted tick. Multiple joints can change during the same tick.

| Joint event | Joint-ticks | Dense one-step head MAE | Last-tick velocity MAE | Hold MAE |
| --- | ---: | ---: | ---: | ---: |
| Onset | 376 | 0.247 | 0.187 | 0.254 |
| Braking | 395 | 0.247 | 0.187 | 0.082 |
| Reversal | 159 | 0.379 | 0.376 | 0.225 |

These diagnostic events are command changes during routine pickups. The four test episodes and one training seed limit precision. No closed-loop disturbance or object-catching trials were performed. A follow-up could predict an offset from last-tick velocity and compare vision against a robot-history-only head on identical events.

Run `modal run elbows_learn/scripts/so101_latent_head/modal_app.py --dense`. The four checkpoints, curves and test metrics are in `runs/so101-lego-dense/`. To reproduce the joint diagnostic, run `joint_events.py RUN_DIRECTORY FEATURE_CACHE` with the test episode feature files from the Modal data volume. [Training recipe](../../elbows_learn/scripts/so101_latent_head/dense_experiment.py) · [Joint diagnostic](../../elbows_learn/scripts/so101_latent_head/joint_events.py) · [Completed Modal run](https://modal.com/apps/nick-3/main/ap-TCGohtOSni5DlL8aGQtUl3)

### Frozen pickup policy in closed loop

*Simulation trials and read-only hardware check recorded 2026-12-09.*

The epoch-21 observation-only head trained on 90 SO-100 demonstrations lifted a brick in **0 of 3 SO-101 simulation trials**. This was a test of ordinary pickup from rest. The training demonstrations and trials contained no catching task. Each policy decision used camera frames from ticks −7 and 0, eight measured joint states, and the eight preceding issued commands, including the command active at the current tick. The policy received observations from its own rollout.

| Start | Closest gripper reference to any brick | Largest brick displacement | Highest lift | Outcome |
| --- | ---: | ---: | ---: | --- |
| Near initial pose of demo 3 | 16 mm | 8.4 mm | 0.3 mm | Nudged pink brick. Gripper tracking error stopped policy control at 10.8 s. |
| Near initial pose of demo 91, bricks shifted | 38 mm | 0.0 mm | 0.0 mm | Wrist-flex tracking error stopped policy control at 2.1 s. |
| Physical rig's observed pose, reproduced in sim | 272 mm | 0.0 mm | 0.0 mm | Shoulder lift moved 159° from its start. The gripper missed every brick. |
| Hold at the first pose (control) | 58 mm | 0.0 mm | 0.0 mm | Bricks stayed at rest. |

Each trial allowed 20 s of control at 30 Hz in simulation time. Times in the table start at the first policy decision. The scene used three plain 32 × 16 × 10 mm bricks, a circular basket with a rim, a dark table and an approximate high-angle camera. The second layout shifted the bricks by 12 mm along one table axis and 10 mm along the other. The simulator used the rig-fitted actuator model, joint limits and speed limit. Sustained tracking error over 10° for 0.3 s switched the trial to hold. A pickup required a lift greater than 15 mm. Placement additionally required the brick to remain in the basket for the final half-second.

A separate check using known brick coordinates put the simulated tool reference within 0.1 mm of each brick and a point above the basket. A scripted grasp lifted the blue brick about 22 mm and then dropped it. This verified reachability and lift. The later 35 mm scene has a verified full placement from each demonstration start, documented below. The missed approaches are visible before grasp mechanics become relevant.

The rollout reproduced the original command predictions on eight held-out recorded windows to within 5 × 10⁻¹⁵ dataset units. For the SO-101, we mapped radians through the rig's calibrated motor ranges to normalized arm units (−100 to 100) and gripper units (0 to 100). The recorded joints' distinct quantization steps support that interpretation. The source arm's physical calibration and camera extrinsics are unavailable, so the two demonstration starts and the camera view are approximate.

**Read-only hardware check.** Sixty distinct camera windows from the SO-101 in hold spanned 1.93 s, with at most 32.4 ms between paired camera and joint timestamps. The command stayed constant on all six joints. Scored offline, the largest proposed one-tick change was 0.64° across the five arm joints and 1.23° at the gripper. The camera showed a bowl and dark cylinder on a light desk. The measured wrist-flex coordinate was 4.6 training standard deviations below its mean. Physical task success and end-to-end control latency remain unmeasured. [Completed simulation](https://modal.com/apps/nick-3/main/ap-ahcjVFFLZdhHgmUVK8etHv) · [Read-only hardware scoring run](https://modal.com/apps/nick-3/main/ap-iaCUHKbgCjx7ROEkp6MHVu)

The local run directory `runs/so101-lego-rollout/` contains per-trial MP4s, joint and brick traces, and labeled stills in `evaluation/`. It also contains `scripted-grasp-check.json`, the synchronized camera and robot observations in `physical-readonly/`, and predicted targets in `shadow-evaluation/`. For the original yellow-arm scene use revision `037f363`. To replay the three starts with the scene at the checked-out revision, run `modal run elbows_learn/scripts/so101_latent_head/rollout_modal.py --output runs/lego-replay --live-window runs/so101-lego-rollout/live-window.npz`. To collect new read-only observations, run `.venv/bin/python elbows_learn/scripts/so101_latent_head/live_sample.py runs/lego-observations --count 60`, then pass the resulting `live-window.npz` to the Modal command with a fresh output directory and `--no-simulate`. [Rollout and scoring](../../elbows_learn/scripts/so101_latent_head/rollout.py) · [Read-only capture](../../elbows_learn/scripts/so101_latent_head/live_sample.py)

### Pickup camera and appearance comparison

The revised LEGO scene widens the vertical field of view from 43° to 49°, colors the printed SO-101 links off-white, and frames the dark matte tabletop with white walls. The motors keep their dark finish. The back and side panels are visual geometry with collisions disabled.

For the comparison, replay all 608 simulated joint commands from the closest original trial, then compare the first frame against frame 0 of held-out episode 3, which supplied the nominal start pose. The joint angles matched the original trace within 8 × 10⁻⁹ rad and the brick coordinates within 2 × 10⁻⁸ m throughout the replay. The white arm and wall borders more closely resemble the recording. The simulated basket still occupies less of the image, and the gripper tip still starts lower. The 0/3 pickup result above belongs to the original scene. The local comparison image and timestamped video are in `runs/so101-lego-rollout/appearance-comparison/`.

To reproduce the recorded camera's oblique view, keep its simulated height at 0.48 m and vertical field of view at 49°. Choose a 5° rightward bearing and fit the horizontal position, tilt and roll to the back and right table edges in the first frame of episode 3. The resulting tilt is 25.3° from downward vertical and the roll is 5.7°. These are approximate simulation settings. The original camera extrinsics are unknown.

At the native 4:3 aspect ratio, the back edge slopes down to the right by 2.09° in the recording, 0° in the previous simulation and 2.08° in the revised view. The right edge angles outward from vertical by 12.87°, 12.0° and 12.8°, respectively. Training episode 0 also shows a roughly 2.1° back-edge slope. The side-by-side image and ten-second video in `runs/so101-lego-rollout/camera-angle-comparison/` show the recorded demonstration and both cameras viewing the same simulated command replay.

Move the simulated robot mount 25 mm toward the back of the table (world −x). With the same starting joint angles and camera, the gripper reference projects 14.8 pixels higher and 0.3 pixels to the right in the 400 × 300 image, closer to the recorded starting height. The 25 mm offset is a visual estimate. The ten-second comparison in `runs/so101-lego-rollout/base-position-comparison/` replays the original joint commands from both mount positions.

### Closed-loop inference at 25 mm and 35 mm

Move the base another 10 mm back and run the frozen epoch-21 head at both offsets. Each run uses the oblique camera, off-white arm, identical joint and brick starts, and 20 s of simulated control at 30 Hz. Each command is inferred from that rollout's own images, joint measurements and command history. Both runs also include a stationary hold control. [25 mm run](https://modal.com/apps/nick-3/main/ap-ehHhObdLDh6oTJHGl8IOKU) · [35 mm run](https://modal.com/apps/nick-3/main/ap-EAywuWUGPYmUQ1q2wSBHiu)

| Start | 25 mm offset | 35 mm offset |
| --- | --- | --- |
| A, near demo 3 | Closest brick 52.2 mm. Shoulder tracking stop at 1.37 s. | Closest brick 51.9 mm. Shoulder tracking stop at 1.53 s. |
| B, near demo 91 | Closest brick 60.5 mm. Wrist tracking stop at 2.03 s. | Closest brick 70.1 mm. Completed the 20 s window. Commands exceeded the gripper's lower limit on 598 ticks and the elbow's upper limit on 569 ticks. |

Distances are from the gripper reference to the nearest brick center. Times start at the first policy decision. In all four trials the closest approach occurred during the initial observation window, before the head issued its first command. Every brick's maximum displacement and lift rounded to 0.0 mm at 0.1 mm precision. Pickup success was 0/2 at each offset. Both holds left the bricks at rest. The checkpoint hash and the eight-window numerical parity check matched across runs.

The raw videos, per-tick traces and metrics are in `runs/so101-lego-rollout/base-25mm-inference/` and `base-35mm-inference/` under the same parent. The 35 mm directory also contains `matched-inference.mp4`, with starts A and B in rows and mount offsets in columns. For a fresh run at the current 35 mm offset, use `modal run elbows_learn/scripts/so101_latent_head/rollout_modal.py --output runs/lego-35mm-repeat`. Revision `38a19ee` supplies the matched 25 mm scene.

### Scripted expert in the 35 mm scene

*Recorded 2026-12-09.*

A 30 Hz scripted SO-101 controller picked up the green brick and dropped it into the basket from both starts used for the frozen policy. The expert reads simulated brick positions, selects the brick nearest the basket, and computes joint waypoints for an angled pinch, lift and carry. It commands the gripper to open when the target is above the basket rim, inside a 53 mm radius and within 20 mm of the tool reference. The free brick moves through contact and gravity. The expert and policy share the scene, initial states, actuator model, speed limits, tracking guard and basket scoring function. [Scripted controller](../../elbows_learn/scripts/so101_latent_head/scripted_expert.py) · [Shared evaluation scene](../../elbows_learn/scripts/so101_latent_head/rollout.py)

| Start | Peak lift above starting height | Release time | Final distance from basket center |
| --- | ---: | ---: | ---: |
| A, near demo 3 | 37.8 mm | 6.93 s | 14.5 mm |
| B, near demo 91, shifted bricks | 53.4 mm | 6.93 s | 18.9 mm |

In an independent headless replay, MuJoCo reported contact with both jaws at the release command in each trial. For the final 30 ticks, the brick touched only the basket. The open gripper finished about 96 mm away. The largest commanded-to-measured joint error was 8.0° in either run. These are two deterministic layouts used to tune the expert. They establish feasibility for this evaluation scene. The gap between these results and the frozen policy's 0/2 still leaves both visual and control errors as possible explanations.

From the repository root, run `uv run python elbows_learn/scripts/so101_latent_head/scripted_expert.py runs/lego-expert-repeat` with a fresh output path. Add `--no-video` for a headless check. The script produces a per-start trace and a results file. Frame *t* and `q_before` precede command *t*, while `measured`, `tip` and `bricks` follow its physics step. The local run, contact audit and side-by-side video are in `runs/so101-lego-rollout/scripted-expert-35mm/`.

### Diagnosing the frozen pickup head

*Recorded 2026-12-10.*

**Can the command history cause drift even with the original camera?** Start 78 non-overlapping one-second predictions across the four held-out SO-100 episodes. Initialize each with eight genuine command and measured-state samples. Supply the real camera frames and recorded measured joints on every subsequent tick. In one condition, feed the head the demonstrator's previous commands. In the other, put the model's issued commands back into that same input. Integrate the predicted deltas from the same initial target in both conditions, with the dataset's normalized position bounds. Score the distance to the demonstrator's target after 30 ticks. The measured robot follows the recording throughout this offline intervention, so a second test lets the simulated robot respond to the policy.

The difference is visible even at rest. Over the first one-second prediction in episode 3, the demonstrator issued the same target on every tick. With the genuine frames, genuine measured poses and its own previous commands, the head moved its commanded wrist flex by 30.8 normalized units. At the start of episode 91 the recorded target also stayed fixed, while the predicted wrist roll moved by 10.4 units. Arm units span −100 to 100 and gripper units span 0 to 100.

| Inputs to the frozen one-step head | Arm error at 1 tick | At 8 ticks | At 30 ticks |
| --- | ---: | ---: | ---: |
| Demonstrator's command history | 0.20 | 1.27 | 3.56 |
| Head's own command history | 0.20 | 2.71 | 21.93 |
| Hold the initial target | 0.54 | 4.21 | 13.78 |

Entries are mean absolute endpoint errors per arm joint, in native dataset units, pooled by window. With its own commands, the head first does worse than holding at tick 18 (0.60 s). The one-second difference between supplied histories has the same sign in each of the four episodes. This establishes amplification of command errors with genuine visual inputs.

For the already-trained eight-step head, keep its weights fixed and execute 1, 4 or 8 of its predicted commands before replanning. One-second arm error on the same replay windows is 18.99, 13.17 and 10.73, respectively. All eight targets in a plan are relative to the command active when the plan was predicted. Eight-step execution still issues targets at 30 Hz, with a new plan every 267 ms.

In the full 20-second MuJoCo trials, executing eight commands per plan produced zero pickups from two starts. The tracking guard took over 0.60 s after the first policy decision on A (shoulder lift) and 0.80 s on B (elbow flex). All three bricks stayed at rest to 0.1 mm in both trials. Neither trial clipped a proposed target before the stop. These results establish a second limitation beyond accumulation of one-step command errors. The simulated actuators could not track the chunked commands under the same guard the scripted expert passed. [Eight-step replay and simulation](https://modal.com/apps/nick-3/main/ap-GjyGNcmz4GZwHUR5n9Uk0S)

**What changes when only the pictures change?** For episodes 3 and 91, render the SO-101 at each recorded measured joint pose using the existing calibration map. Keep the recorded joint/command inputs and labels fixed. During the first motion, replacing real images with renders increased one-tick arm error from 0.293 to 0.322 in episode 3 and from 0.305 to 0.367 in episode 91 (32 windows each). In the first stationary second with the policy feeding back its commands, the same visual substitution changed arm endpoint error from 10.21 to 6.87 in episode 3 and from 4.11 to 4.73 in episode 91. The camera affects the output. Its effect on accumulated error depended on the start. The render substitutes the simulated arm, camera and brick layout together. The original extrinsics and brick poses are unknown, and this comparison covers the start and first movement only.

**Can the one-step policy complete part of a successful pickup?** Replay the scripted expert up to each handoff in the 35 mm scene. Give the frozen head the preceding eight measured states and active commands, then let it drive the simulated arm with live images and joint feedback for the remaining trial. The fully scripted control reproduced both placements. Independent branches on the same two layouts gave the following results for the green brick.

| First policy decision | Start A | Start B |
| --- | --- | --- |
| Early approach, tick 8 | No lift | No lift |
| Gripper positioned, tick 152 | Jaw closed 13.1° in eight ticks, versus expert's 1.6°. Tracking stop after 10 ticks. | Jaw closed 13.0°, versus 1.6°. Tracking stop after 10 ticks. |
| Expert has closed the gripper, tick 180 | Peak lift 4.0 mm. Tool 74 mm from the successful path after one second. | Peak lift 4.1 mm. Tool 92 mm from the successful path after one second. |
| Brick already over basket, tick 208 | Placed. Jaw closed 4.3° over eight ticks. | Placed. Jaw closed 5.0° over eight ticks. |

The expert opens the jaw 7.1° during those eight release ticks. A separate headless control simply held the tick-207 command for the remainder of the episode and scored placement from both starts. The release-stage result therefore gives no evidence that the head learned when to open. Across the earlier handoffs the policy placed the target in zero of six trials. These are repeated interventions on two layouts, and the scripted expert uses a different movement strategy from the human demonstrations. [One-step interventions](https://modal.com/apps/nick-3/main/ap-KXPnQBqw3EfO62j2BLHqYr)

**Research decision.** Give command feedback and trackability priority in the next model comparison. With the encoder, data and action horizon fixed, test replacing the previous issued target as the origin of the prediction with the current measured joint position. Both versions then output ordinary joint targets. Score them at 30 Hz on stationary holds, handoffs before closing and lifting, and complete placements, including fresh brick positions. This tests whether re-anchoring reduces drift while preserving the ability to move intentionally.

The local artifacts are in `runs/so101-lego-rollout/failure-diagnosis/`. The experiment used simulator revision `b89bc1f` and the original 35 mm evaluation settings. Reproduce with `uv run modal run elbows_learn/scripts/so101_latent_head/diagnose_pickup_modal.py --output runs/lego-diagnosis/result.json`. Add `--chunk` and select a distinct output path for the eight-step checkpoint. [Diagnostic implementation](../../elbows_learn/scripts/so101_latent_head/diagnose_pickup.py) · [Chunk comparison](../../elbows_learn/scripts/so101_latent_head/diagnose_chunk.py)

### Can a learned head lift a block in its training environment?

*Simulated lifts, jaw-contact experiments and placement audit recorded 2026-12-10.*

**First milestone.** Keep the mass, camera and task fixed. Train on synchronized images, measured joints and issued commands from successful simulated lifts. Test the head in closed loop on fresh block placements, both from reset and with the gripper already positioned. The two starts answer different questions about approach and grasp execution. The learned-policy endpoint is a physically carried block at least 15 mm off the table. The payload adaptation study can follow this milestone.

**Sim expert data.** The scripted SO-101 lifted the green brick in 26/26 episodes with small randomized changes to the initial joint pose (up to 3° on three joints) and brick positions (up to 5 mm on each table axis). The 16 training, four validation and six test episodes contain 3,351, 858 and 1,272 labeled camera frames through lift and carry, before opening the gripper. Each RGB frame and measured pose precede its labeled command. The expert score requires three consecutive 30 Hz ticks with the brick center more than 15 mm above its starting height and within 20 mm of the tool. These are demonstrations in a narrow range of known layouts. The local dataset is in `runs/so101-lego-lift/expert-v1/`. [Generator](../../elbows_learn/scripts/so101_latent_head/sim_lift_data.py)

**Nick's real-to-sim proposal.** Use the lowest measured pinch position during jaw closure to infer where a tabletop object must have been. In episode 3 the source video shows the first closure around the blue brick, followed by a lift. Convert the recorded SO-100 joint units into the SO-101 model frame and use forward kinematics to locate the pinch center. Its tool-frame offset comes from the two scripted grasps with known brick centers. Use the projected jaw-closing axis to estimate the short axis of a 32 × 16 × 10 mm rectangular brick. This only infers a candidate location and yaw. A close can miss, an object can slide, and the source scenes contain bricks of different sizes.

**What the pilot found.** Across four held-out recordings, the mapped pinch centers at first closure lay 23–28 mm above the expected center height of a resting brick. Fitting the work-surface height on the other three recordings brought each vertical residual below 4 mm. The fit can absorb errors in joint zero, link geometry and mount height. Replaying the recorded commands still failed to produce a verified lift. Following the measured motion with a bounded SO-101 joint controller and a gentler closing limit produced two lifts from just before contact. These four recordings informed controller development. Their original test labels are preserved, and fresh layouts are needed for an independent policy test.

**First-grasp conversion across the corpus.** Detect the first opening above 20 and closing below 12 in the source gripper units. Search for the lowest pinch point from six ticks before the last open sample to four ticks after closure. Fit one shared work-surface height (25.46 mm) using only the 90 training episodes. Initialize one free target brick and follow the recorded measured pose trajectory. The target brick moves through simulated contact and gravity. The resulting labels are the six joint targets issued by the SO-101 controller. Accept a clip only if it passes the lift score, the brick is airborne and touching both jaws exclusively for at least three consecutive ticks, and the tracking guard stays clear. The 0.1 s contact requirement establishes a brief lift. A transport evaluation would also measure how long the block remains in the grasp.

| Source split | Episodes screened | Accepted from source start | Additional accepted from near closure | Exported frames |
| --- | ---: | ---: | ---: | ---: |
| Train | 90 | 17 | 24 | 4,763 |
| Validation | 8 | 0 | 3 | 211 |
| Test | 4 | 1 | 2 | 319 |
| **Total** | **102** | **18** | **29** | **5,293** |

All 102 episodes contained a candidate first closure. Original-command replay from episode start produced zero clips that passed the contact and tracking criteria. Retargeting produced 47 accepted source segments, including 18 that cover the initial approach through lift. The other 29 initialize the arm near the object, 12 ticks before the last open sample. Uniform blue target geometry stands in for the inferred object. Other brick poses, full-scene appearance, successful placement and later grasps have yet to be reconstructed. For those, use video before occlusion to identify the target and estimate its outline and orientation, then use video after closure to check that it moved with the gripper. Episode 2 gives a source-matched visual example and a 51.6 mm simulated lift.

Run `uv run python elbows_learn/scripts/so101_latent_head/port_corpus.py SOURCE_CACHE FRESH_OUTPUT --export-clips` with the per-episode NPZ cache or its joint-only export. The current default checks the release and final placement. Add `--brief-lift` to select the historical lift-only clips. The local converted set is in `runs/so101-lego-lift/reconstruction/corpus-v1/`. Each NPZ contains aligned pre-action RGB, measured joints, previous and issued commands, source frame indices, and post-action brick, tool and contact labels. Preserve source-episode splits when combining real and simulated data. [Corpus converter](../../elbows_learn/scripts/so101_latent_head/port_corpus.py) · [Grasp reconstruction and replay](../../elbows_learn/scripts/so101_latent_head/port_grasp.py)

Both sets store the issued joint target (`command`) and the target after the simulator applies its actuator limits (`actuator_target`). These differ on 1,224 of 5,293 converted ticks, by up to 2.98° at the wrist, and on 377 of 5,481 scripted ticks, by up to 3.04° at the gripper. The measured joint pose is recorded separately.

The proposed lift-only comparison used sim-expert-only BC and the same recipe augmented with the 41 converted training segments. The carry and release audit below revises which demonstrations qualify for full-task supervision.

#### Block height and rubber jaw contact

Nick's physical gripper has rubber jaw pads. The revised pickup scene uses a 32 × 16 × 12 mm, 3 g brick with a sliding friction coefficient of 1.15 against each jaw. This approximates pad grip using rigid contact. The coefficient is an estimate. A scripted grasp confirmed that MuJoCo used 1.15 at both jaws and 1.0 where the brick touched the table.

We replayed the same 102 first grasps at the original fitted table height (25.46 mm). Each run used the same inferred horizontal brick poses, joint trajectories, controller and success criteria. Lift is measured from the resting center of the brick at each height. “Either start” counts each recording once, preferring a successful approach from the beginning of the episode.

| Brick height | Jaw–brick sliding friction | Verified lifts from episode start | Verified lifts from either start |
| --- | ---: | ---: | ---: |
| 10 mm | 1.00 | 18 | 47 |
| 10 mm | 1.15 | 19 | 45 |
| 12 mm | 1.00 | 23 | 61 |
| 12 mm | 1.15 | 28 | 63 |

The taller brick accounted for most of the additional verified lifts. With the 12 mm brick, increasing jaw friction raised the full-approach count from 23 to 28 and the overall count from 61 to 63. Compared with the original scene, 19 additional recordings qualified and three previously accepted recordings lost their lift. These are retargeted demonstrations. In episode 2, peak simulated lift rose from 51.6 to 61.9 mm.

The lift-only archive is `runs/so101-lego-lift/reconstruction/corpus-v2/` (57 training, three validation and three test segments, 7,672 frames total). The scripted set is in `runs/so101-lego-lift/expert-v2/` (26 scripted lifts on the original randomized starts). Reproduce the matched surface with `--surface-height-m 0.02546062079139169` when running the corpus converter.

#### Carry and release audit

Episode 2 is an early drop. The gripper lifts the blue brick 61.9 mm, loses contact around 6.6 s while still commanded closed, and leaves the block 81 mm from the tray center. The source opening command crosses 12 at 7.0 s. The earlier 63/102 result counts three consecutive airborne ticks. Using those entire clips as successful imitation targets would reward early drops.

The converter now follows the first established lift until the first loss of two-jaw support. At that loss, the block center must be inside the tray opening with clearance and the simulated gripper must have commanded at least 0.02 rad of opening after pickup. A converted replay must also have reached the source opening command. The replay continues for up to 1.5 s after the source jaw reopens. A pass requires contact solely with the tray floor and less than 1 mm of movement for the final 0.5 s, with the tool clear. [Placement check](../../elbows_learn/scripts/so101_latent_head/placement.py)

**0/102 converted recordings** passed from either start. Six of the earlier 63 selected replays finished settled in the tray despite failing the controlled-release check. Keep the converted set out of the positive carry-and-place training pool. The local per-start outcomes are in `runs/so101-lego-lift/reconstruction/placement-v1/manifest.json`.

**21/26 scripted demonstrations** passed the same contact, release and settling checks (14 train, two validation, five test). The scripted opening phase supplies the intended release time. The complete `train-03` replay shows release over the tray at 7.0 s and withdrawal, with the green brick resting 15 mm from the tray center. The original expert RGB archives stop before opening, so they cover approach and lift only. The full-placement audit for each episode is in `runs/so101-lego-lift/placement-audit-expert-v2/manifest.json`.

## Next pickup experiments

*Proposed 2026-12-10.*

Nick proposes two behavior-cloning experiments. The real-data policy trained on 90 SO-100 demonstrations. The simulated expert produced 21 verified placements, but all 26 attempts came from two layouts with the blocks shifted together by only a few millimetres. That leaves little evidence that a policy could generalize to independently placed objects.

### 1. Real-camera augmentation and a few demonstrations on Nick’s SO-101

Train on the original 90 demonstrations with randomized lighting, exposure, zoom and crop. Apply one sampled transform across each observation sequence so augmentation preserves motion cues. Compare the existing real-data baseline, augmentation alone, and augmentation plus a few successful demonstrations Nick records on his own robot. Record the deployment camera, measured joints and issued commands together, and map both robots’ joint conventions into the policy’s coordinates. Evaluate all three on the same fresh physical layouts. Count completed placements per attempt and record whether failures occurred during approach, grasp, carry or release.

**Horizontal flips are a separate ablation.** Nick suggested inverting the wrist measurement to match the mirrored gripper. Mirroring the camera image alone leaves the physical joint readings and commands unchanged. For a physically mirrored maneuver, derive the mapping for both the measured joint history and action targets, accounting for joint zeros, base rotation and wrist roll. Check representative poses and motion directions with forward kinematics and a simulator render before training on mirrored trajectories.

In the fitted simulator camera, we projected the tool reference and jaw meshes at 451 poses from pilot demonstrations into the 128-pixel-wide image. Against the exact horizontal image flip, the median tool-reference error was 23.3 px with unchanged joints, 23.0 px with wrist roll negated, and 7.4 px with shoulder pan and wrist roll both negated. The latter also missed the two jaw centers by medians of 6.7 and 7.1 px. These simple sign rules leave a meaningful image–action mismatch in this setup. Results are in `runs/so101-lego-real-augmented-v1/mirror-fk.json`.

### 2. Train on more than 200 varied, successful simulated placements

Generate independent scenes with different block counts, target and distractor colors, individual XY positions and orientations, and arm starting poses. As colors vary, use the expert’s existing rule of picking the block closest to the tray. Align the grasp with that block’s orientation. Sample nonoverlapping layouts in the arm’s working region, solve IK for the approach, grasp and carry, and reject candidates whose waypoint errors or joint limits make them infeasible.

Count a trajectory toward the **target of over 200 successes** only after the expert carries the block, opens over the tray and withdraws while the block stays settled. Export every phase, including release and withdrawal. Log attempted layouts, IK rejections and physical failures alongside successes so we can see which positions and angles survived selection. Start with jaw–block sliding friction at 1.15. If secure grasps still slip, test a modest increase on matched scenes and record its effect.

Train a sim-only policy on the verified trajectories. Split by whole scene before training, then score closed-loop placements on held-out layouts across block counts, target positions and orientations.

### Public-data camera augmentation run

*Recorded 2026-12-10.*

The matched observation-only head used the original 90 training demonstrations and all 48,759 eligible windows. Each training window sampled the original camera or one of two pre-encoded variants. Within a variant, exposure, channel gain, gamma, crop position and zoom (up to 1.16×) stayed fixed across the episode. The physical measurements and action labels stayed in the original coordinate system. Both heads used the same FLUX encoder, eight-tick history, one-step output, optimizer, stopping rule and original-camera validation/test splits.

| Held-out public recordings | Original head | Augmented head |
| --- | ---: | ---: |
| Validation-selected epoch | 21 | 38 |
| Test arm command MAE | 0.215 | 0.204 |
| Test gripper command MAE | 0.372 | 0.297 |
| Episode-mean test Huber loss | 0.0435 | 0.0378 |

All four test episodes improved on normalized Huber loss. Swapping both camera frames for frames at the same relative time in a different test episode raised the augmented head’s arm MAE from 0.204 to 0.211. It retained considerable predictive power from joint and command history. The checkpoint and metrics are in `runs/so101-lego-real-augmented-v1/`. [Training run](https://modal.com/apps/nick-3/main/ap-OqUplzEqEWXP330w8NICDX)

In two matched 20-second simulated trials, both heads scored **0/2 lifts and 0/2 placements**. Neither moved a block. The original head hit a sustained tracking error at tick 50 in layout A and clipped commands on 578 ticks in layout B. The augmented head hit the elbow tracking guard at ticks 23 and 93. The hold controls also left the blocks stationary. These two layouts establish that the improvement in recorded-command error did not produce a working simulated pickup. The traces and settings are in `runs/so101-lego-augmentation-compare/{base,aug}/`. [Original rollout](https://modal.com/apps/nick-3/main/ap-DYNg7AF92we9jPJIPbNLQh) · [Augmented rollout](https://modal.com/apps/nick-3/main/ap-KvsjPpnE84uuJsKVYzbOSz)

For the local-data comparison, capture each operator-demonstrated placement with the read-only `live_sample.py` subscriber through release and withdrawal. Review the outcome and reserve separate physical setups for evaluation. Convert each training recording with `prepare_local.py RECORDING.npz REVIEWED_DIR/episode-NNN.npz`. It aligns each 30 Hz decision to preceding camera and robot samples and applies the same calibrated joint mapping as the public-data inference runner. The augmented training entry point accepts `--local-demos REVIEWED_DIR` to include those episodes. An archived stationary rig capture exercised the conversion and was excluded from training. [Capture](../../elbows_learn/scripts/so101_latent_head/live_sample.py) · [Conversion](../../elbows_learn/scripts/so101_latent_head/prepare_local.py)

### Varied simulation and the first sim-trained controller

*Dataset, training and initial rollouts recorded 2026-12-10. Training-scene replay and 30 Hz rollout comparison recorded 2026-12-13.*

Each scene samples one to five blocks with separate centers and long-axis angles, distinct colors from an eight-color palette, and a randomized initial joint configuration. The target is the nearest block to the tray. The candidate region spans 145–290 mm in X and −115 to 85 mm in Y, with target yaw drawn over 180°. Each grasp tracks the block's short axis. The expert checks arm limits, waypoint error and jaw orientation before running contact physics. We kept jaw friction at 1.15. On a separate matched pilot of 75 layouts, friction 1.15 and 1.35 each produced three strict placements. The higher setting reduced the number of established lifts from eight to six. [Scene sampler](../../elbows_learn/scripts/so101_latent_head/varied_pickup.py) · [Expert controller](../../elbows_learn/scripts/so101_latent_head/scripted_expert.py)

For the sim-only baseline we trained a small camera CNN from scratch. It sees the initial and latest 128 × 96 camera frames and three samples of measured joints and active commands spanning seven 30 Hz ticks. It predicts six joint targets at each of ten offsets, all relative to the latest measured joint positions. Offsets 0–7 cover eight consecutive commands starting now. Two extra outputs predict the expert commands at offsets +15 and +31 (0.50 s and 1.03 s ahead at 30 Hz). Their errors contribute to the same imitation loss as the first eight. A separate head learns the initial target’s XY and yaw from simulator labels.

The baseline rollout executes offsets 0–3 before refreshing the image (7.5 visual decisions/s, 30 commands/s). The 30 Hz comparison executes only offset 0. This tests whether supervised imitation can learn the full pickup in a matched environment. Comparing it directly with the real-data FLUX head changes both the model and the training domain. [Training](../../elbows_learn/scripts/so101_latent_head/varied_bc.py) · [Closed-loop evaluation](../../elbows_learn/scripts/so101_latent_head/varied_eval.py)

One source of selection bias is the asymmetric gripper. In a separate pilot with 60 fixed layouts whose target yaw was between −90° and −60° (12 per block count), the original grasp failed IK 50 times and placed 0/60. Reversing which jaw approached each side of the brick, by adding 180° to the planned grasp yaw while keeping the world fixed, passed IK on all 60 but placed only 2/60. This identifies a feasible alternate grasp and a remaining contact or trajectory problem on most of those layouts. The pilot is outside the training and evaluation splits. Per-scene results are in `runs/so101-varied-placements-v1/reversed-grasp-negative-yaw.json`.

**The production dataset contains 250 verified placements from 8,835 candidate layouts (2.8%).** Of the other layouts, 1,251 failed waypoint IK and 7,334 failed the physical placement criteria. Each block count contributed 42 training scenes, four validation scenes and four test scenes. The 210 training trajectories contain 64,399 frames, and the full set contains 76,672. The sampler needed 820 one-block layouts and 3,217 five-block layouts to obtain 50 successes in each group. The held-out scenes measure the distribution on which this expert can complete the task.

| Target yaw | −90° to −60° | −60° to −30° | −30° to 0° | 0° to 30° | 30° to 60° | 60° to 90° |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Verified expert placements, all splits | 1 | 3 | 60 | 93 | 76 | 17 |

The Modal volume `elbows-so101-varied-placements` holds the dataset under `so101-varied-placements-cloud-v1/`. Each accepted archive stores one camera stream, measured pose, previous command, issued command and phase through withdrawal. Failed attempts are in the manifest. [Production run](https://modal.com/apps/nick-3/main/ap-jXI29XiL0EtDuzzVwjKcmv)

**What the camera head learned.** Validation selected epoch 41 of 50. On the 20 test scenes, the initial target estimate had 20.8 mm XY RMSE, compared with 43.5 mm when always predicting the training mean. Its predicted center was closest to the correct block in 20/20 scenes. The median center error was 11.8 mm on a 16 mm-wide brick, and the median long-axis error was 12.4°. Recognizing which block to pick is easier than centering the jaws accurately enough to lift it.

With demonstrator history supplied, one-tick test arm/jaw command errors were 0.435°/0.283° for the learned controller, 0.377°/0.304° for holding the previous command, and 0.056°/0.082° for continuing the demonstrator's command velocity for one tick. The scripted trajectories have smooth ramps and long dwells. This offline comparison measures their local predictability. The rollout checks below measure task execution. Detailed metrics are in `runs/so101-varied-bc-v1/{training,dataset-audit,initial-target-errors}.json`.

**Can the policy lift and place unassisted?** Yes, in 5/20 held-out test scenes it lifted the correct block, released it over the tray and withdrew while the block remained settled. It achieved an established lift in 6/20. By block count, placements were 1/4, 1/4, 2/4, 0/4 and 1/4 for one through five blocks. Two rollouts reached the tracking guard. The expert reproduced 20/20 on those same selected scenes. One seed trained the policy, and 20 scenes give a preliminary success estimate. [Test rollouts](https://modal.com/apps/nick-3/main/ap-1rWm6nJ6pBuchIAxUtmZ5V)

**Can it reproduce its training demonstrations?** We sampled four training scenes per block count (20 of the 210 training demonstrations, random seed 20261213). The epoch-41 policy started from each original arm and block configuration and issued every command itself under the held-out rollout settings. It lifted 8/20, released over the tray in 7/20 and completed 5/20 placements. The scripted expert reproduced 20/20. In the first successful trial, scene 501010380, the policy lifted the block 49.9 mm and left it settled in the tray. On the recorded expert states for these scenes, the model's initial target XY error was 1.3 mm RMS versus 20.8 mm on the held-out test set. The model localizes familiar targets accurately and still frequently fails during execution. Per-scene scores are in `runs/so101-varied-bc-v1/closed-loop-train-sample20-stride4.json`. [Training-scene rollouts](https://modal.com/apps/nick-3/main/ap-pR6ej2vA0VbRgYsfD9GfyO)

| Same 20 validation scenes | Established lift | Controlled release over tray | Verified placement |
| --- | ---: | ---: | ---: |
| Learned policy from the randomized start | 8/20 | 5/20 | 2/20 |
| Expert approach, learned policy from just before jaw closure | 13/20 | 10/20 | 9/20 |

The second row runs the expert for 152 ticks (5.07 s) and then gives the learned policy full control, including gripper closure. The improvement implicates approach and alignment as a bottleneck. The seven failed lifts after an expert approach and the four lifts that did not become placements leave room to improve grasp, carry and release as well. [Unassisted validation](https://modal.com/apps/nick-3/main/ap-B07aIG7tPCTobgl7uy7ZNb) · [Validation handoff](https://modal.com/apps/nick-3/main/ap-3mmpFqKAaS5KVN77TjJiKv)

At the last tick of the expert's descent, we compared the policy's horizontal tool position with the expert's on the identical scene. Among 20 training scenes the median difference was 4.3 mm on eight rollouts that lifted and 9.2 mm on 12 that missed. Among 20 validation scenes it was 8.3 mm on eight lifts and 19.2 mm on 12 misses. This comparison uses a common time on the expert's schedule, so it includes any difference in approach timing. A corrective-data experiment should also record the jaw-to-brick offset when the policy itself begins closing.

**How often should the policy look again?** With the same checkpoint, 30 Hz command stream and 20 validation scenes, executing four predicted commands per camera update (7.5 Hz) gave eight lifts, two placements and zero tracking stops. Executing the first predicted command and immediately replanning on the next tick (30 Hz) gave four lifts, three placements and three tracking stops. One scene succeeded under both settings. This changes both the age of the observation and which predictions in each action chunk get executed. Neither run perturbed the target mid-reach. The original four-command choice was a baseline setting. In 500 warmed-up, batch-one forward passes on one Mac CPU thread, with image and joint tensors ready in memory, the same model took 2.4 ms median and 2.65 ms at the 95th percentile. Hardware camera-to-command latency remains unmeasured. [30 Hz validation rollouts](https://modal.com/apps/nick-3/main/ap-pQnmdhhc6sLdBkJYhAnXlD)

**Does the reach follow the object?** Before each paired rollout, change just the target position or yaw and keep the arm start, colors and distractors fixed. In all nine valid 35 mm translations, the tool moved in the same direction as the edit at the end of the planned descent (tick 151), with a median projected shift of 7.5 mm. None of these edits produced a placement. For ten 30° rotations, the jaws turned in the requested direction in six, with a median signed response of 1.0° and one placement. The expert placed 2/9 translated and 2/10 rotated targets. These edits establish visual sensitivity and weak compensation. They were present before the first observation. Mid-reach perturbation and recovery remain open questions.

The checkpoint, per-scene scores and coverage figure are in `runs/so101-varied-bc-v1/`. The most informative next experiment would collect expert corrections from the learner's own near-miss approach poses, then rerun the same unassisted and matched-target evaluations with new held-out seeds. The data needed for the separate hardware comparison are operator-recorded successful SO-101 placements with synchronized images, measurements and commands.

### DAgger-style approach corrections at 30 Hz

*Paired collection, fine-tuning and rollout comparisons recorded 2026-12-14.*

This experiment asks whether extra supervision is more effective on states the learner reaches during a missed approach. Both arms start from the same epoch-41 checkpoint. Each new scene has a fresh arm start and colors. We independently perturb block positions by up to 8 mm per axis and yaw by up to 0.15 rad around a successful **training** layout. We pair an ordinary expert demonstration from the start with an expert recovery from the base policy's actual approach on the identical scene.

The collector runs the base policy every tick. During late approach it looks for an open gripper within 65 mm of the surface and a horizontal tool offset of 4–55 mm from the intended pinch on a resting block. At takeover, the expert retains physics state, active joint targets and tracking counters and recomputes its grasp and carry from the live block pose. It can lift clear before descending again. Both demonstrations must pass the controlled-release and final-settling checks. Command replay verifies the measured joints and final object position before any windows enter training. Learner commands appear only in the input history. [Collector](../../elbows_learn/scripts/so101_latent_head/dagger_collect.py)

Each pair provides 96 supervised decisions per arm, including every tick for the first 32 decisions of the selected segment. Both policies receive the same number of optimizer updates, the same original-data samples and the same indices into their paired additional data. The training budget is fixed before evaluation at 960 AdamW updates with a learning rate of 0.0001 and 128 original plus 32 additional examples per batch. Evaluation uses full, unassisted 30 Hz rollouts on the original validation scenes and 20 new, independently sampled, expert-verified layouts, four per block count. A separate handoff comparison gives each checkpoint an identical base-policy prefix on the eligible new layouts. [Training](../../elbows_learn/scripts/so101_latent_head/dagger_fit.py) · [Evaluation](../../elbows_learn/scripts/so101_latent_head/dagger_experiment.py)

To reproduce the experiment from the repository root, point `PYTHONPATH` at `elbows_learn/scripts/so101_latent_head`. Run `dagger_modal.py` with `modal run` to collect pairs. Run `dagger_experiment.py` with `--mode baseline` to freeze the evaluation scenes, `--mode compare` to fit and score both arms alongside the base checkpoint, and `--mode recovery` to evaluate the common handoffs. Use the same fresh `--run` name across commands for an independent run. The original run name is `so101-dagger-v1`.

Collection yielded **40 verified pairs from 313 candidates**, eight per block count, derived from 39 original training layouts. There were 102 geometry rejections, 122 unsuccessful ordinary placements, 15 rollouts without an eligible handoff, 31 unsuccessful recoveries and three IK rejections. The accepted interventions started at a median horizontal offset of 28.8 mm (range 4.0–54.7 mm) and tick 131 (range 97–172). The gripper could still have succeeded from some of these states on its own. Each arm received 3,840 new labeled windows. The fresh evaluation set required 752 independent proposals for 20 expert successes. The local paired archives, sampling manifest and data audit are in `runs/so101-dagger-v1/`. [Collection run](https://modal.com/apps/nick-3/main/ap-D3SAy5sapJqOSF8N4gmdTq)

At the first labeled decision of the 40 **training** recoveries, mean absolute arm-command error was 2.84° for the original policy, 3.01° after ordinary-data fine-tuning and 2.06° after corrective fine-tuning. The analogous errors on the ordinary windows were 0.67°, 0.19° and 0.44°. Only five accepted takeovers had a horizontal offset of 12 mm or less. Just one of those five also had a tool height below 28 mm. This round mostly supervised recentering during the approach. Both trained checkpoints and their fitting records are in `runs/so101-dagger-v1/models/` locally and `/so101-dagger-v1/models/` on the `elbows-so101-varied-placements` Modal volume.

**Unassisted 30 Hz rollouts.** Each policy controlled the arm from the first observation through release and settling. All three ran on the same worker for each scene. Each column covers 20 scenes.

| Policy | Fresh lifts | Fresh placements | Original validation lifts | Original validation placements |
| --- | ---: | ---: | ---: | ---: |
| Original BC | 0 | 0 | 4 | 4 |
| BC + ordinary demonstrations | 1 | 1 | 6 | 2 |
| BC + DAgger-style corrections | 1 | 1 | 1 | 1 |

The fine-tuned policies succeeded on different fresh scenes. On the original validation set the corrective policy retained one of the original policy's four placements and lost three. The historical baseline had placed 3/20 on this set. Two current evaluations of the original checkpoint agreed on all 20 placement outcomes. The scored fresh success for the corrective policy is seed 1400020003, with video in `runs/so101-dagger-v1/fresh-placement-1400020003.mp4`. [Matched training and rollouts](https://modal.com/apps/nick-3/main/ap-nRskbWTTdzS5eNhNcmYLzO)

**Recovery from an identical approach.** On all 20 fresh scenes the original controller reached an eligible handoff. Replaying its issued commands gave all three policies the same arm, block and observation history up to that decision. The corrective policy then achieved two lifts, both lost before controlled release. The ordinary and original policies lifted none. The expert completed 9/20 from those states. [Fresh recovery rollouts](https://modal.com/apps/nick-3/main/ap-xkhufm9smjt8Mzxn8I2zPg)

We also sampled four of the accepted **training** interventions per block count, independent of the fitted policies' outcomes. All 20 replayed at the original takeover tick, joint configuration and horizontal offset. The expert reproduced 20/20 placements. The base and ordinary-data policies each completed 5/20. The corrective policy completed 2/20, gaining two placements and losing five relative to the base. Its lower first-command imitation error did not produce reliable closed-loop recovery even on familiar states. Reproduce with `--mode training-recovery` after downloading the paired archives into `runs/so101-dagger-v1/pairs/`. [Training recovery rollouts](https://modal.com/apps/nick-3/main/ap-EdGkw3O7q62K1NMNysa7At)

One collection round, filtered for successful expert recoveries, and one training seed showed no placement advantage over equal extra ordinary data. Before scaling collection, replay a small set of familiar near misses and find the first point where the learned recovery departs from the expert. Include low, misaligned pre-closure poses and stalled grasps in that diagnostic. Measure approach alignment, closure, lift and retention separately so an improvement in one phase can be traced through to a settled placement.

#### Does the gripper squeeze hard enough?

*Grip-force experiments recorded 2026-12-15. Close-up and tabletop-penetration analysis recorded 2026-12-16.*

On the same 20 fresh scenes, the corrective policy touched the target in 14, loaded both jaws simultaneously in three, and lifted it in one. The expert achieved all three milestones in 20/20. Six policy rollouts never touched the target and 11 touched it without developing opposing jaw forces. Contact here means more than 0.001 N of normal force, summed separately across each jaw's target contacts, sampled at the end of each 30 Hz tick. Command replay reproduced the original scores on all 20 scenes and on both previously observed recovery lifts.

The brick is 16 mm across its short side. We measured the opening between the two mesh surfaces on a line across the fingertips, 1 mm back from the fixed tip. The nominal expert carry target of −0.01 rad gives 15.1 mm in free space. The expert's median measured opening at established lift was 15.6 mm. Sixteen learned approaches brought the tip within 30 mm horizontally of the intended pinch and 30 mm vertically of the table with the brick still down. In eight of these the measured jaw joint stayed above 0.38 rad throughout that window. In seven the smallest readable gap was 45–53 mm, and in one the moving jaw stayed outside the measurement line. Gap readings describe this cross-section. They depend on finger angle and need not equal the width at the actual contact.

We replayed the five recorded arm commands at each tick and, on entering that near-target region, closed the jaw to −0.08 rad or tighter at the usual speed limit. That command gives a 9.9 mm unloaded opening. On those 16 scenes, at least momentary two-jaw contact rose from 3 to 8, but established lifts fell from 1 to 0. The override held the jaw closed through the rest of the recorded arm trajectory, so lift is the outcome for this comparison. It changes both grip timing and the requested opening. [Matched gripper replays](https://modal.com/apps/nick-3/main/ap-ZjVDbN9JE79bPoywZpkr1r)

The two previously observed recovery lifts both lost support before controlled release and then settled in the tray. At established lift the measured openings were 14.2 and 13.0 mm, and the weaker jaw carried 0.50 and 0.38 N of normal force. The corresponding median across the expert's 20 unassisted lifts was 0.34 N. During the original airborne holds the largest sampled motor torques were 0.086 and 0.106 N·m against the model's 1.765 N·m limit. Starting the tighter command after the original three-tick lift shortened the first hold from 11 to nine ticks and left the second at three. Starting it one tick after first bilateral load shortened the first hold to three ticks and eliminated the second lift. The evidence supports investigating when and where the policy closes and how it carries a captured brick. It gives little reason to raise the torque or friction limits. These forces come from simulated rigid contacts. Local traces and the two recovery plots are in `runs/so101-dagger-v1/grip-audit/`. [Earlier squeeze comparison](https://modal.com/apps/nick-3/main/ap-O6F4e8jeXSLVH2XdkyGyBp) · [Diagnostic](../../elbows_learn/scripts/so101_latent_head/grip_audit.py)

**What the three close-ups establish.** The side and overhead views were rendered from saved simulator poses for inspection. The controller received the initial and live 128 × 96 RGB images from the fixed scene camera, plus joint and command history. On scene 1400008014 its explicit initial target estimate was off by 18.1 mm in XY. At tick 165, the tool missed the intended pinch by 22.2 mm in approximately the same direction. The brick had shifted less than 1 mm. This supports a localization error on this scene. The controller also reads live image features, so the pose estimate alone does not explain every command. [Camera probe on the frozen policy](https://modal.com/apps/nick-3/main/ap-CbEv5aE1qdWA3BbYjIBPJL)

Scene 1400002006 was held out from corrective training. The recovery evaluation gave the original policy control for 118 ticks and then handed control to the corrective policy. Its brick settled in the tray, 21.7 mm from center. At the last supported tick it was 54.7 mm from center, outside the 45 mm release region. The tighter replay left the brick outside. Across the 20 fresh recovery handoffs, the corrective policy finished with the target settled in the tray on 2/20 and met the controlled-placement criteria on 0/20.

Saved poses confirm tabletop penetration in two clips. For the expert on scene 1400008014, the lowest of the eight brick corners reached 5.18 mm below the plane. For the learned success on scene 1400020003 the lowest points of the fixed and moving jaw meshes reached 0.95 and 0.42 mm below it, respectively. These are maxima over the 30 Hz frames shown. The placement score does not check for table penetration.

#### Wrist camera and soft-fin jaw geometry

*Camera fit, jaw swap and framing checks recorded 2026-12-17.*

**Wrist camera mount for the pickup comparison.** Raising the simulated camera 10 mm away from the jaw plane and moving it 20 mm toward the tips gave closer framing to the archived SO-101 wrist photo. The candidate camera position in `gripper_link` coordinates is `(0.005, 0.055, -0.030)` m. The comparison used the stock 20° tilt, 80° vertical field of view, and a 2 mm near plane. On the same saved grasp pose, the upper edges of the simulated jaws moved from image rows 260–262 to 318–321 of 480. The physical tips appear near rows 314–325. The archived photo lacks a synchronized jaw angle, and a single view cannot determine both camera translation and tilt. Use this pose as a visual estimate for the pickup experiment. The side-by-side is in `runs/so101-dagger-v1/grip-audit/videos/real-and-raised-wrist-frames.png`.

Upstream also publishes an SO-101 assembly with a 32 × 32 mm hex-nut camera bracket. Composing its two fixed joints and following the lens barrel gives a nominal pitch of 25.1° from the gripper’s forward axis toward the jaws. The center of the barrel’s front rim is at `(2.5, 62.3, −17.2)` mm in `gripper_link`. Using that rim as a proxy for the optical center, with the same 80° vertical field of view and saved grasp pose, put the simulated tips at rows 287–290. They sit roughly 30 pixels higher than in the real frame. The real jaw opening and lens intrinsics remain unmeasured. Use the CAD pose as the starting point if the physical bracket matches. A side-on photo with a ruler beside the fixed jaw would distinguish a different mount angle or offset. Comparison image: `runs/so101-dagger-v1/grip-audit/videos/real-vs-cad-wrist.png`. [Camera-equipped URDF](https://github.com/TheRobotStudio/SO-ARM100/blob/main/Simulation/SO101/so101_new_calib_camera.urdf) · [Bracket and assembly photos](https://github.com/TheRobotStudio/SO-ARM100/tree/main/Optional/SO101_Wrist_Cam_Hex-Nut_Mount_32x32_UVC_Module)

**XLeRobot jaws on the desk rig.** Nick identified the detachable ribbed fingers from the two-screw attachment, rib pattern and tip shape. The default simulated follower and the LEGO pickup environment now use the XLeRobot carriers and finger meshes. Each finger has its own rigid contact hull. TPU bending, loaded contact area and measured grip force remain open sim-to-real questions. [Model and source geometry](../../elbows_sim/src/elbows_sim/robots/so101/soft_fin/NOTICE)

We reran the scripted expert on the same 20 scenes in `runs/so101-dagger-v1/fresh-scenes.json` with the same expert settings and 1.15 jaw–brick sliding friction. The stock geometry produced 20 verified placements. With the XLeRobot geometry, 15 blocks lifted and reached release over the tray. Twelve settled successfully. These scenes previously worked with the stock expert, so the result measures the effect of the geometry swap on that set. Paired per-scene results are in `grip-audit/stock-jaw-expert-check.json` and `grip-audit/soft-fin-expert-check.json` under the same run. The wrist comparison uses the 25° CAD camera estimate and a saved sim pose.

**Wrist framing with the confirmed jaws.** The physical 640 × 480 frame shows the ribbed jaws through the bottom edge. The 80° vertical FOV render also showed both screw carriers. Holding the CAD lens-front position fixed, reducing the vertical FOV to 55° removed both carriers but left the fixed tip at row 300 (physical row about 324). Fitting the pitch to 22.4° from the gripper's forward axis put that tip at (269, 322) px, against approximately (267, 324) in the photo. The fit used landmarks on the fixed finger to avoid relying on the unknown physical opening. At the saved simulated opening, the moving tip sits about 17 px farther left than in the photo.

The simulated wrist camera now defaults to this effective pinhole fit. Both screw carriers produced zero visible pixels at six tested jaw angles from 0 to 1.75 rad, using a 2 mm near plane. The production near plane gave the same fitted tip positions in the saved grasp. The comparison uses the same simulated pose in both panels, with the base turned to clear the block from the jaw outlines. The single frame constrains the framing near the jaws. Identifying the lens intrinsics and distortion across the workspace requires a calibration target at multiple orientations in the same camera mode. The manufacturer lists 106° horizontal and 130° diagonal for the module. [Module specifications](https://github.com/INNO-MAKER/U20CAM-1080P-S1#technical-specification)

Comparison and segmentation results are under `runs/so101-dagger-v1/grip-audit/` in `videos/wrist-framing-correction.png` and `wrist-framing-check.json`.

#### Restoring the scripted expert with soft fins

*Expert repair and replay checks recorded 2026-12-17.*

The old expert missed five sustained two-jaw lifts. In three other trials it released 44–48 mm from the tray center and the brick failed the settled-placement check. The repaired expert pinches across the short side, lifts 42 mm toward a waypoint before crossing the tray rim, damps measured joint motion, and commands opening while the jaws still support the brick within 35 mm of the tray center.

For demonstrations from reset, the expert previews up to 12 transfers in a separate copy of the simulated scene. It varies the pinch height (6 or 10 mm), the position along the brick (center or ±6 mm), and whether the first lift is vertical or moves partway toward the tray. Among successful previews it prefers one with at most 1 mm of brick/table penetration at the 30 Hz samples. If none meets that preference, it selects the successful preview with the least penetration. The execution scene runs the selected plan once. The success checks require sustained bilateral lift, continuous support up to release over the tray, settling on the tray floor and withdrawal.

| Scene set | Previous expert | Repaired expert | First candidate placed |
| --- | ---: | ---: | ---: |
| Same 20 scenes originally verified with stock jaws | 12/20 | 20/20 | 10/20 |
| 20 new unfiltered scenes, four per block count | 2/20 | 13/20 | 0/20 |

All eight regressions recovered. The median number of previews on the regression set was four, including previews to improve contact quality. The unfiltered set used seeds 1800000000–1800000019 with one through five blocks cycled in order. Five exhausted the candidate set without placing and two had no IK path within tolerance. These results describe a privileged simulator expert starting from reset. Live DAgger recovery and learned-policy rollouts need separate evaluation.

Replaying the selected commands on the regression set showed that the lowest brick corner stayed within 1 mm of the table plane or above it in 15/20 scenes. The worst penetration at the sampled ticks was 2.05 mm. A paired video shows the previous and repaired experts with the same soft-fin geometry in scenes 1400034036 and 1400018022, with synchronized front and wrist views. Per-scene results and video are in `runs/so101-dagger-v1/grip-audit/soft-fin-expert-repaired.json` and `runs/so101-dagger-v1/grip-audit/videos/soft-fin-expert-repair.mp4`.

#### Dual-camera demonstrations with the soft-fin gripper

*Dataset conversion, 2026-12-18.*

The transfer preserves each archived scene's initial arm configuration, block poses, target, colors and split. It replays the issued commands on the updated gripper, scoring bilateral lift, support through release, tray-floor settling, withdrawal and tracking error. When the original commands fail, the expert can generate a new trajectory on the same scene. Each record identifies the method and reports the worst sampled brick/table clearance. Failed placements remain in the manifest without a training archive.

The full-placement sources are the 250 production trajectories and 52 pilot trajectories. The 26 narrow lift episodes and 40 DAgger scenes have partial archives. For these we run the stock-jaw experiment code at revision `b4b8a7c` and compare its commands with the saved lift prefixes or the paired DAgger command labels and joint histories before accepting a reconstructed stream. The older lift recordings use the same 26 starts but different commands. Their separate transfer uses revision `6163380` and is indexed in `alternate-manifest.json` to avoid double-weighting those starts. A DAgger recovery that needs replanning uses a learner handoff under the new geometry. The archive retains the learner prefix as observation history. Only decisions at or after `expert_start_tick` receive expert action labels. Benchmark rollouts stay outside both training manifests.

Each 30 Hz example contains `rgb` (front), `rgb_wrist` (calibrated gripper-mounted view), measured joints `q`, the previously issued target `active`, the next target `command` and the phase. Both RGB arrays are 128 × 96 and are rendered from the same physics state before the command is applied. The dual-camera BC option runs both views through the same CNN and concatenates their features in front/wrist order, separately for the initial and latest observations. The front-only checkpoint format remains supported.

The dataset directory is `runs/so101-soft-fin-dual-v1/` locally and `/so101-soft-fin-dual-v1/` on the `elbows-so101-varied-placements` Modal volume. The ordinary demonstrations use `manifest.json`. Verified learner-state corrections use `recovery-manifest.json`. The following command trains the dual-camera policy from the repository root.

```sh
.venv/bin/modal run elbows_learn/scripts/so101_latent_head/varied_cloud.py \
  --dataset so101-soft-fin-dual-v1 --output runs/so101-soft-fin-dual-bc-v1 \
  --train-existing --wrist
```

Add `--include-recoveries` to train on the expert suffixes of the verified corrections as well. The optional `--max-train-penetration-mm 1` drops training clips where a block corner passed more than 1 mm below the tabletop at a recorded tick. Validation and test retain every verified placement from their original splits. The dataset summary gives training counts for limits of 1, 3 and 5 mm.

| Ordinary placements by source | Original commands placed | Placed after replanning | Train | Validation | Test |
| --- | ---: | ---: | ---: | ---: | ---: |
| Production | 130 | 120 | 210 | 20 | 20 |
| Varied-scene pilot | 26 | 26 | 41 | 11 | 0 |
| Earlier lift starts, expert v2 | 17 | 9 | 16 | 4 | 6 |
| DAgger scenes run from reset | 17 | 23 | 40 | 0 | 0 |
| **Total** | **190** | **178** | **307** | **35** | **26** |

All 368 ordinary scenes yielded controlled placements, covering 117,339 paired camera ticks. Of the 307 training trajectories, 138 stayed within 1 mm of the table plane, 271 within 3 mm and 302 within 5 mm. The worst recorded penetration was 7.02 mm on a 12 mm brick. The complete manifests retain these trajectories and their measured clearances so quality filtering can be evaluated explicitly.

**Learner-state corrections.** Of 40 original DAgger pairs, 39 yielded verified corrections with 8,940 expert-supervised decisions, all in the training split. Twenty-one kept the archived commands. Sixteen used the updated expert after a new learner approach. Two replayed the archived learner commands to the original takeover tick and then used the updated expert, after checking the resulting pose against the original handoff criteria. For scene 1200015011 the stock handoff could not be reproduced from the archived labels, and the learner on the new geometry did not reach an eligible pose. The reset demonstration for that scene did place. Of the 26 alternate expert-v1 command streams on the same lift starts, 16 placed and 10 failed. These alternates are available in their own manifest.

#### First dual-camera behavior-cloning run

*Trained 2026-12-18.* The policy used all 307 ordinary training placements (97,863 decisions), with the calibrated front and wrist images as inputs. The corrections and alternate command sequences were held back for comparisons. We used the existing BC recipe, seed 42 and the full range of recorded contact clearances. Epoch 50 had the lowest validation loss, 0.02034, at the run's 50-epoch limit. The curve was still improving at the limit. On 26 held-out test trajectories, offline loss was 0.01900, mean absolute next-command error was 0.42° across the five arm joints and 0.20° on the gripper, and the initial target center estimate had 28.5 mm XY RMSE. Checkpoint and metrics are in `runs/so101-soft-fin-dual-bc-v1/`. [Training run](https://modal.com/apps/nick-3/main/ap-EJuI119A52Ckh2Gcojh5Eb)

The 437,792-parameter controller then ran from reset on every original test scene with a fresh observation and command every simulated 33.3 ms. A controlled placement required sustained two-jaw lift, opening over the tray and a settled block after withdrawal. Six blocks finished settled in the tray. Five satisfied the controlled-release check. [Closed-loop evaluation](https://modal.com/apps/nick-3/main/ap-iLggmnFkPdSrbBwo7LHLHS)

| Held-out scenes | Established lift | Controlled placement | Fresh scripted expert placement |
| --- | ---: | ---: | ---: |
| Varied production layouts | 3/20 | 2/20 | 19/20 |
| Earlier lift layouts | 3/6 | 3/6 | 6/6 |
| **All** | **6/26** | **5/26** | **25/26** |

The controller reached the gripper-closing threshold in 25 scenes. At that instant the median horizontal distance from the tool tip to the expert pinch point was 28.9 mm (32.6 mm across the 19 varied scenes with a closure). The block is 16 mm wide. Twenty trials never established a lift, and there were zero tracking stops. The one fresh expert failure was scene 703020035, where both the archived commands and the learned policy placed successfully. To isolate the benefit of wrist vision, the comparison would use a front-only policy on the same soft-fin data, splits and control rate. Per-scene outcomes are in `runs/so101-soft-fin-dual-bc-v1/closed-loop-test-stride1-originals.json`.

#### Can the policy follow an explicit target request?

*Paired target-conditioning experiment, 2026-12-18.*

The old expert picked the block closest to the tray on all 368 scenes. On the 16 varied multi-block test layouts, the dual-camera policy's initial XY estimate was closest to the intended block in 14 cases. Always predicting the average training target location achieved 11/16 on the same proxy. Among those 14 correctly ranked scenes the median center error was 22.9 mm for a 16 mm-wide block. All four single-block varied test scenes also failed to lift. These measurements motivate testing which object the policy approaches separately from its grasp precision.

Each new scene has two blocks. We draw two distinct block poses from the production pose bank for that split, separate their centers by at least 55 mm, and sample a fresh arm start and colors. The source banks have 210 train, 20 validation and 20 test poses, with no exact pose shared between splits. We accept a layout when both targets have at least three visible pixels in the initial front image and the expert completes a verified placement for either request. Replaying both commands must produce identical initial front RGB, wrist RGB and measured joints. This defines a pilot on visible, reachable two-block scenes.

We compare blank, point and visible-mask cues using the same verified trajectories, initialization seed, dual-camera CNN, action loss and checkpoint selection. The cue is supplied once from the initial front view. The point is the visible pixel nearest the target mask's centroid. The mask is an exact simulator instance mask. Both are encoded as normalized image XY plus a 16 × 12 grid of relative pixel occupancy. The blank control gets zeros with the same dimensionality. A small cue encoder feeds the initial pose estimate and the controller. Live front RGB, wrist RGB and robot history are identical in format across all three policies. A person or a perception model would have to supply the cue on hardware.

Evaluate at 30 simulated decisions per second on 12 held-out layouts, issuing both requests from each reset. At the first gripper-closing threshold crossing, compare the tool tip with each block's intended pinch point. Report the nearest block, distance to the requested pinch in mm, how often both requests in the same layout select correctly, sustained lifts and controlled placements of the requested block. A distant closure can rank the right block and still miss. A layout with no closure counts as an unsuccessful selection.

`target_pairs_modal.py --phase collect` builds `runs/so101-target-pairs-cloud-v1/`. Train each of `blank`, `dot` and `mask` with `varied_cloud.py --train-existing --wrist --goal-cue MODE` on that dataset, writing to `runs/so101-target-cue-bc-v1/MODE/`. Run `target_pairs_modal.py --phase eval` for the matched comparison.

The completed dataset contains 64 training layouts (128 trajectories and 42,537 decisions), eight validation layouts (16 trajectories) and 12 test layouts (24 trajectories). The final selections use 86, nine and 12 distinct source block poses respectively. All 84 pairs have pixel-identical initial RGB and wrist images, equal initial joint measurements and disjoint visible target masks. Masks span 21–32 original image pixels, with median 26. The median maximum sampled brick/table penetration per trajectory was 0.95 mm, with two of 168 above 3 mm. Each policy has 452,416 trainable parameters. [Dataset collection](https://modal.com/apps/nick-3/main/ap-qfnHXoOAoDR5stxTnxXjaR)

| Initial cue | Selected epoch of 50 | Test action loss on expert states | Initial target XY RMSE | Predicted center nearer requested block | Median predicted movement after switching request |
| --- | ---: | ---: | ---: | ---: | ---: |
| Blank | 49 | 0.0199 | 54.9 mm | 12/24 | 0.0 mm |
| Point | 50 | 0.0229 | 9.8 mm | 24/24 | 92.7 mm |
| Mask | 50 | 0.0377 | 23.3 mm | 23/24 | 76.2 mm |

The median true separation between requested block centers on the test layouts was 99.4 mm. Switching the cue changed both conditioned pose estimates in the initial image. The median per-request position errors were 49.8, 7.8 and 9.2 mm for blank, point and mask respectively. The larger mask RMSE reflects a tail of less accurate estimates. Action loss is evaluated on the corresponding expert trajectory, whose live images and joint history reveal where the expert has already moved. The autonomous paired rollouts measure whether the policy can initiate the appropriate movement itself. [Blank training](https://modal.com/apps/nick-3/main/ap-JmMx1Z6EPxunNSQvuy08bh) · [Point training](https://modal.com/apps/nick-3/main/ap-bHrUpm0D81Q7Nmhq6chucJ) · [Mask training](https://modal.com/apps/nick-3/main/ap-RontQvbx4UnVx3VTrnCQnZ)

| Initial cue | Closed | Requested block nearest at first close | Correct for both requests on a layout | Median requested pinch error at closure | Lifted requested block | Placed requested block |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Blank | 18/24 | 9/24 | 0/12 | 60.8 mm | 1/24 | 0/24 |
| Point | 15/24 | 15/24 | 5/12 | 23.7 mm | 7/24 | 2/24 |
| Mask | 21/24 | 19/24 | 8/12 | 24.7 mm | 5/24 | 1/24 |

Switching the mask directed the first closure toward the requested block for both choices on eight layouts. The point policy approached the correct block on every trial where it closed, but never reached the closing threshold on nine requests. Both conditioned policies reduced the median miss from about 61 mm to about 24 mm, still substantial relative to a 16 mm-wide brick. The point policy completed one nearer and one farther placement. The mask policy completed one nearer placement. This single-seed pilot establishes sensitivity to the requested target on these layouts, while the three total conditioned placements leave the relative placement performance of point and mask uncertain. [All 72 scored simulator trials](https://modal.com/apps/nick-3/main/ap-Hy3qSsQm6aAvqyC7YiqBfs)

The video `runs/so101-target-cue-bc-v1/mask/same-layout-two-requests.mp4` shows both requests on preselected test slot zero (scene 2050200004), with the initial target mask and synchronized front and wrist observations. The mask changes which block is nearer the tool at closure. The two misses are 55.5 and 49.4 mm, and neither produces a lift. Full per-request scores are in each policy's `closed-loop-test.json`, and `comparison.json` summarizes the three policies.

#### Learning local grasp corrections from signed geometry

*2026-12-18.* Can a mask-conditioned two-camera policy see which way the open jaws need to move and turn, then lift the requested brick? The previous mask BC policy closed on 21 of 24 requests and missed the expert pinch point by a median of 24.7 mm. The brick is 16 mm wide.

![Top and side views showing the fixed-jaw reference, the expert target, lateral displacement, height error and closing-axis yaw.](figures/grasp-correction-geometry.png)

We use the SO-101 fixed-jaw tool reference. The target lies 11 mm from the brick center along its positive short axis, using the centered grasp from the scripted expert. The supervised label contains signed world-frame Δx, Δy and Δz in metres, plus the signed rotation from the projected jaw-closing axis to the brick's short axis, wrapped to ±90°. Angular equivalence assumes the approach is already on the demonstrated fixed-jaw side. The 35 mm hover target and the 10 mm closing target use the table as the height origin.

Training uses 24 randomized open-jaw configurations for each of 128 target requests on 64 layouts. Validation uses 192 starts on eight other layouts. The test uses 96 starts on 12 layouts, four perturbations for each of two requests. Requests on the same layout share their layout split. Inputs are live 128 × 96 front and wrist RGB, five measured arm joints, and the initial front mask's centroid, second moments and average selected color. Simulation supplies the pose labels. At inference only the privileged comparison receives the current brick pose.

The public DINOv2 ViT-B/14 encoder is frozen. Both views retain an 8 × 11 patch grid. Two supervised error heads use the same features, data and loss, with hidden widths of 96 and 192. A third head receives the initial mask features and joints alone. We select the checkpoint using validation loss. [Pretrained backbone](https://huggingface.co/facebook/dinov2-base)

Each controller has five chances to align the open jaws over 50 simulation ticks. Local damped IK maps the predicted correction to arm targets, using measured joints. Every trial shares the relative 25 mm descent, closing routine and vertical lift. A lift requires the requested brick to clear its starting center height by 15 mm while touching only both jaws for three consecutive ticks. We also measure the same recovery after the original mask policy requests its first jaw closure from reset. Requests that never reach closure count as failures.

On a separate visual feedback test, we keep the mask and arm configuration fixed, translate the selected brick center 15 mm, and turn the brick by ±20°. The target tool point moves by a slightly different distance because it lies off-center. We measure the change in the predicted correction projected onto the true change, divided by the squared length of the true change. A gain of 1 tracks the full displacement, 0 ignores it, and a negative gain moves the wrong way. Angular gain is the signed predicted yaw change divided by the imposed yaw change. Each method gets the same 24 displaced starts.

The training heads had 11,332 parameters for mask and joints alone, 576,676 for the smaller DINO readout and 1,147,108 for the larger one. Both visual heads used 86,580,480 frozen encoder parameters. Their best validation epochs were both 80, the training limit. In the static held-out observations, median horizontal prediction error was 1.8, 4.7 and 5.4 mm respectively, with median yaw errors of 2.7°, 4.8° and 4.4°. These figures measure the estimated correction before any command is issued. [Training run](https://modal.com/apps/nick-3/main/ap-YW2LujCQuGrzsriYyRYR9b)

After the brick moved, the larger head immediately picked up 38% of the horizontal displacement along its true direction and 14% of the rotation at the median. The smaller head picked up 43% and 1%, respectively. The mask-and-joints model produced exactly the same output at the same arm pose. On the 24 shifted requests the larger head lifted 10, the smaller head seven, mask and joints nine, holding position three, and the simulator-pose controller 18. The larger head's median yaw miss at closure was 17.8°, compared with 1.5° for simulator pose. These are displaced static objects, with a new live observation after the move. Continuous tracking of a moving object is a separate test. [Matched target displacements](https://modal.com/apps/nick-3/main/ap-nbVL0QOV67pCdyzCYRlSP1)

All five controllers started from the same 96 static-target perturbations, with median initial horizontal error of 26.7 mm and yaw error of 22.0°. The following errors are medians at the end of the descent, just before closing the jaws. All 480 trials completed without a tracking stop. [Closed-loop evaluation](https://modal.com/apps/nick-3/main/ap-2P7wPU1zRgMVW4tCvn3C17)

| Correction input | Horizontal error | Height error | Yaw error | Requested brick lifted |
| --- | ---: | ---: | ---: | ---: |
| Hold initial arm position | 28.2 mm | 2.8 mm | 22.1° | 16/96 |
| Initial mask features and joints | 22.9 mm | 2.6 mm | 6.7° | 43/96 |
| DINO with 96-wide head | 16.8 mm | 2.8 mm | 5.7° | 53/96 |
| DINO with 192-wide head | 17.8 mm | 2.7 mm | 7.7° | 56/96 |
| Current simulator pose | 4.0 mm | 2.8 mm | 2.8° | 81/96 |

The larger head gained 40 lifts over holding on these starts and three over the smaller head. Resampling the 12 paired layouts gave a 95% bootstrap interval of +24 to +57 percentage points versus holding and 0 to +6 points versus the smaller head. Single seed and fixed camera calibration. The larger model's synchronized two-image forward pass on an L40S took 3.58 ms median and 3.62 ms p95 with RGB already in host memory. The pilot issues joint commands at 30 Hz and recomputes the visual correction every ten ticks (3 Hz). The timer excludes exposure, rendering, IK, command transport and actuation.

From reset, the existing mask BC policy reached the closing threshold on 20 of 24 requests in this run. Every branch replayed the same approach commands and used the same open-jaw move to hover height. Holding before descent yielded 8/24 lifts, the larger head 7/24, and true simulator pose 11/24. Among the 20 closures, median horizontal/yaw errors were 26.0 mm/24.8°, 20.5 mm/7.4°, and 5.2 mm/3.0° respectively. The earlier standalone policy run reached closure on 21 requests and used its own descent and lift. Use the paired 8/24 baseline for this experiment. The experiment ends at lift.

The next training data should include states the approach policy actually reaches, and pairs in which the same initial mask and same arm pose lead to a different required action because the brick subsequently translated or rotated. This would directly supervise the weak live yaw response. The larger head alone gave little advantage over the smaller one. Checkpoints, timing, and per-start outcomes are under `runs/so101-grasp-correction-v1/`. The Modal entry point is `elbows_learn/scripts/so101_latent_head/grasp_correction_modal.py`.

#### Full-arm ACT baseline for the paired target dataset

*Implemented 2026-12-18.* LeRobot 0.7.0 ACT receives live front and wrist RGB (128 × 96), six measured joints, and one target descriptor computed from the initial front mask. The descriptor combines the same centroid and 16 × 12 occupancy grid as the preceding mask baseline with the selected pixels' mean RGB. The shared ImageNet-initialized ResNet-18 is fine-tuned and keeps a 3 × 4 feature grid per view. The CVAE and transformer predict contiguous absolute joint commands for the five arm joints and gripper. The default 100 × 6 policy has 51,699,078 trainable parameters. Its training loss combines normalized L1 on valid actions with KL regularization. Window padding, joint and command statistics, and the reset mask respect episode and split boundaries.

At rollout, the simulator requests a new plan each 30 Hz simulation tick. The default coefficient of 0.01 gives older overlapping predictions slightly higher weight. The latest-plan option executes the first command of each fresh chunk. Both use the same tracking checks and score the requested block from reset through placement. Wall-clock inference speed requires a separate measurement.

The first-run recipe uses the existing 128 training trajectories, a batch size of 32, seed 42, and a budget of 3,000 optimizer steps. It selects a checkpoint every 250 steps by validation chunk L1 with the inference latent fixed to zero. The same checkpoint can run both execution modes. The Modal entry point writes the best weights, validation curve, held-out action errors and paired simulator scores to the run folder.

```sh
uv run --extra lerobot modal run elbows_learn/scripts/so101_latent_head/act_modal.py --phase all
uv run --extra lerobot modal run elbows_learn/scripts/so101_latent_head/act_modal.py --phase eval --latest
```

##### First ACT baseline results, 2026-12-18

Ran the action-only baseline with seed 42 on one H100. The 128 training trajectories span 64 layouts and 42,537 decision frames. Training drew 96,000 windows with replacement (3,000 updates × 32). The final update had the lowest validation chunk L1 (0.0963 across 536 windows). Optimization and validation took 109 s. On 809 held-out test windows, chunk L1 was 0.1107 and first-command MAE averaged 1.90° over the five arm joints and 0.79° for the gripper. The checkpoint was still improving at the end of this budget. [Training and evaluation run](https://modal.com/apps/nick-3/main/ap-8h37cym91YWw38cAO9FgPi)

Each simulation started from reset, requested a fresh chunk each tick and used temporal ensembling (coefficient 0.01). Each layout was evaluated twice with the two different initial target masks. Selection is the brick nearest the jaws at first closure. Placement requires a supported lift, a controlled release over the tray and final settling after the jaws withdraw.

| Held-out result | Earlier mask BC | ACT baseline |
| --- | ---: | ---: |
| Requested brick nearest at first closure | 19/24 | 24/24 |
| Median horizontal miss at first closure | 24.7 mm | 7.0 mm |
| Requested brick lifted | 5/24 | 19/24 |
| Requested brick placed | 1/24 | 9/24 |
| Placed when requested brick was nearer / farther from tray | 1/12 · 0/12 | 8/12 · 1/12 |

ACT lifted the nearer brick on 12/12 requests and the farther brick on 7/12. Of the 10 lifts that failed placement, nine missed the controlled-release check. Four of those bricks nevertheless settled in the tray. One further lift met the release criterion and failed settling. These outcomes put transport and release, especially from the farther starting positions, alongside grasp precision as measurable failure modes. This comparison uses one training seed, the same 12 simulated layouts for both policies, and stationary targets. The checkpoint and per-request results are in `runs/so101-act-mask-v1/`.

The first two recordings show both requests on layout 2050200102. The nearer brick was placed. The farther one settled in the tray after failing the controlled-release check. In the third clip the target finishes on the table. In the fourth it reaches the tray rim and fails the release and settling checks. Each clip has a one-second target marker, synchronized front and wrist cameras and elapsed simulation time. The recorded reruns reproduced all four lift, release and settling outcomes. Jaw contact on the second clip ended four ticks later than in the original evaluation. [Paired recordings](https://modal.com/apps/nick-3/main/ap-tlNX9YBbDF27pR7N0iEAz2) · [Fourth recording](https://modal.com/apps/nick-3/main/ap-DR0NDXpSqJMIDUCmDUC1fK)

```sh
open "/Users/nick/Documents/elbows/runs/so101-act-mask-v1/videos/01-near-placed.mp4"
open "/Users/nick/Documents/elbows/runs/so101-act-mask-v1/videos/02-far-lift-only.mp4"
open "/Users/nick/Documents/elbows/runs/so101-act-mask-v1/videos/03-far-lift-only.mp4"
open "/Users/nick/Documents/elbows/runs/so101-act-mask-v1/videos/04-far-lift-only.mp4"
```

##### What the ACT baseline learned, 2026-12-18

**The requested brick becomes easier to distinguish farther into the reach.** On each of the 12 held-out layouts, we kept both reset images and the measured joints fixed and switched only the target cue. At the first tick the two expert commands differed by **0.01°**. At ticks 31 and 99 they differed by **3.75°** and **16.55°**. ACT’s corresponding differences were **0.91°, 5.23° and 10.86°** (mean absolute difference across five arm joints, then median across layouts). Predicting a longer chunk gives the policy a stronger training signal to use the target cue even when either reach starts with nearly the same command. The placement gain could also reflect the pretrained vision backbone, mask color, absolute joint targets or temporal ensembling.

**The latent is standard ACT.** During training, a variational encoder reads measured joints and the demonstrated action chunk. It outputs 32 means and 32 log-variances. Sampling `z = μ + σ ⊙ ε` with independent standard-normal noise lets action error train the encoder and policy jointly. A KL penalty with weight 10 regularizes the latent. All rollouts used `z = 0` and ran the 34,325,830-parameter inference path. The training-only encoder accounts for the other 17,373,248 parameters. Our proposed DINO predictor would learn future visual features. Near episode ends, ACT masks missing actions out of both the variational encoder and the action loss. [Original ACT, Fig. 4](https://arxiv.org/pdf/2304.13705#page=4) · [SO-101 training windows](../../elbows_learn/scripts/so101_latent_head/act_train.py)

**Ablations to separate the effects.** First score the existing checkpoint using only the newest chunk’s first command to isolate temporal ensembling. Then compare 1-, 8- and 100-step training horizons with that execution rule fixed. Separately, compare 100-step ACT with and without the variational encoder to test whether the training-time hint helps on our scripted demonstrations. Use the same paired layouts and score correct-target lift and controlled placement.
