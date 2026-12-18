# Real to sim and distillation

We need a photorealistic camera simulator that can render the views a robot policy encounters as it acts. The proposed pipeline reconstructs the workspace from real captures, simulates robot and object motion, and renders the resulting scene from the robot’s cameras. A teacher learns the task from simulator state. A student learns to perform it from camera images and proprioception. Only the student phase needs rendered frames.

## From capture to camera observations

Capture the workspace from the poses the cameras can reach, including close wrist-camera views and recovery trajectories. A student that misses a grasp may see the scene from angles absent from successful demonstrations. Check reconstruction quality at those angles using held-out real images.

Use a Gaussian splat reconstruction for the static workspace. Exclude movable objects and the robot from the static capture, then render them at their simulated poses with depth-correct occlusion. Align the reconstruction to the physics world and match camera intrinsics and mounting transforms to the rig. Lighting is largely baked into the reconstruction. Use captures under different lighting conditions, supplemented by exposure, color and sensor-noise augmentation.

## Physics and renderer candidates

Evaluate Newton with its MuJoCo Warp solver behind the existing sim backend interface. Keep task behavior shared. Each renderer should consume the same body and camera poses so a recorded trajectory can serve as a repeatable comparison.

| Candidate | Role and question to resolve |
| --- | --- |
| Newton Warp ray tracer | Low-cost geometry baseline. Verify which splat features the backend exposes. |
| Batched gsplat renderer | Load each reconstruction once per GPU and share it across environments. Verify compositing of articulated geometry and splats, especially when the gripper crosses in front of an object. |
| RTX with NuRec | Reference for reconstructed scenes blended with ray-traced geometry. Verify splat support in OVRTX before selecting the runtime. Isaac Sim is the fallback for this comparison. |
| GS-Playground | External throughput baseline. Its use of MotrixSim makes an end-to-end comparison sensitive to physics differences. |

## Teacher and student training

1. Train a PPO teacher on privileged state with cameras disabled. Use collision geometry for physics. Withhold exact randomized dynamics parameters from the actor when the student cannot infer them.
2. Freeze the teacher. Initialize the RGB student with a pretrained image encoder and a recurrent head. Give it synchronized images and proprioception at the policy rate.
3. During DAgger rollouts, choose the teacher action with probability β and the student action otherwise. Anneal β from near one to zero. Query the teacher at every visited state, including states reached after student mistakes. Aggregate labeled sequences across iterations and train the student to minimize squared action error.
4. Evaluate with the student driving the whole episode. Track task success and recovery alongside imitation loss. If imitation plateaus, consider RL fine-tuning with a privileged critic.

With squared error, the optimal prediction is the conditional mean teacher action given the student’s observation history. If two visually indistinguishable states require opposite corrections, their mean can fail in both. Memory helps when an earlier frame revealed the object. For persistent ambiguity, mask occluded pose inputs to the teacher or train it with noisy observations so its actions remain learnable.

## Rendering budget and GPU layout

Count one frame per camera per observation. Render when the policy consumes an image. For example, 300 Hz physics and a 30 Hz policy require one camera update per ten physics steps.

For N frames, sustained throughput R frames/s per GPU and G GPUs, ideal rendering time is N/(R × G). At an illustrative 10,000 frames/s, one billion frames cost about 28 GPU-hours, or 3.5 hours on eight GPUs with ideal scaling. A tenfold slowdown costs about 280 GPU-hours. Measure end-to-end training throughput separately to account for physics, inference, updates and synchronization.

- Crop each reconstruction to the workspace and profile Gaussian pruning at the student resolution. Lowering resolution reduces pixel blending work but still leaves Gaussian projection and sorting.
- Budget for scene data and renderer working memory. At degree three, 59 float32 values per Gaussian require 236 bytes, or about 470 MB for two million Gaussians before temporary buffers. Degree one uses 92 bytes per Gaussian and retains less view-dependent color detail.
- Share each resident scene across multiple environments. Split scenes across GPUs by measured render time, using Gaussian count as an initial estimate. Rotate scenes between DAgger iterations if the library exceeds available memory.
- Keep images and student inference on the rendering GPU. One RGB8 view at 128 × 128 across 2,048 environments is about 101 MB per policy step. Synchronize gradients during updates and weight local losses to preserve the intended sampling distribution when batch sizes differ.

## Choosing a renderer

Replay identical camera trajectories at the intended camera count, resolution, Gaussian count and environment batch size. Inspect wrist views, occlusion boundaries and moving objects against held-out rig images. Record frames/s per GPU and peak memory. Then distill students with the same teacher and GPU-hour budget and compare closed-loop task success on held-out scenes. This tests whether higher image fidelity earns its rendering cost.
