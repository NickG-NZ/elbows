# Latent video-action control

Part of the [System 1 investigation](system-1.md). Can a lightweight SO-101 policy learn from video what a successful maneuver looks like, then act on a compact representation of that future at 30 Hz? Object stabilization is the first application. The longer-term interest is whether more interaction data can extend the same architecture to other skills.

## Motivation

**Nick’s proposal.** Video generation is useful supervision. At execution time, a planner could generate a short sequence of latents and an inverse dynamics model could read them directly to command the full arm and gripper. A still smaller representation might make the future itself cheaper to generate. The action head should keep responding to fresh observations while the planner runs asynchronously. Giving the planner access to its previous plan, or the portion still ahead, is an additional possibility.

**GPT6.2 Astra’s recommendation.** Separate two questions. First, can a small action head recover the intended motion from the video model’s existing latents? Second, how much further can we compress those latents before we lose control-relevant detail? Use recorded futures to answer the first question before investing in a predictor. In the mug-and-bottle example, a successful representation needs to preserve the onset of the tip, the direction of the arm’s response and when contact has to occur. Image quality alone is a poor measure of that information.

## Starting point in Mirror

*Self-Improving Video-to-Action Models* (Mirror) uses a visual planner and an inverse dynamics model. In its Minecraft setup, the Wan VAE represents four subsequent video frames with one 12 × 20 × 48 spatial feature map, which is patchified into 60 planner tokens. The initial frame has its own encoding. Eight **future latent steps** therefore cover 32 future frames and contain 480 planner tokens at that resolution. Eight **compact plan tokens** would be a new, substantially tighter bottleneck. The paper also trains its Minecraft action model on observations passed through a VAE round trip to resemble generated plans. [Mirror, Appendices A.1 and B.1.6](https://arxiv.org/html/2610.24177v1)

## First milestone — can the action head read the plan?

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
