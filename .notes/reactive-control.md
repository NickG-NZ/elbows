# Full-arm reactive control

The research target is a local controller that updates the entire SO-101 arm and gripper from each fresh camera frame at 30 Hz, while a slower model supplies task intent. A displaced target mid-reach is a first test. Catching a tipping object also requires inferring velocity, reaching a feasible intercept pose, and timing contact.

## Two nominal interfaces

- **Video reference.** A video-action model or a WAM that predicts video supplies a time-indexed desired future. Encode that clip once on arrival. On each tick, compare recent live observations with the upcoming reference features. Condition the inverse model on that comparison, joint state, previous command and timing, then predict the next full-arm command. A reference showing an upright object can stay useful after a disturbance if the model learns the intended relation between the gripper and object. Exact pixel matching can drive the arm toward the object's old location.
- **Joint reference.** A VLA or an action-producing video model supplies a nominal joint trajectory. Align its lookahead to the current time in the robot's joint coordinates. Condition the same local model on that trajectory and live observations. Predict a bounded full-arm correction. Joint commands alone can leave the intended object ambiguous when multiple objects lie along the nominal path. Include visually ambiguous trials and evaluate this failure separately.
- **Both available.** Use both inputs on the same trials to measure the extra information a visual reference provides. Cached video embeddings can come from our own encoder, so the initial comparison can use ordinary RGB outputs across planners. Reusing planner-native latents is a later speed and accuracy ablation.

## Architecture candidates

1. **Video-conditioned inverse model.** Learn the mapping from the nominal clip, live image history and joint state directly to the next arm and gripper command. OpenWAM provides a precedent for decomposing video prediction and inverse dynamics. Our question is whether the inverse model preserves task intent when a disturbance invalidates the predicted future. [OpenWAM](https://openwam.stanford.edu/)
2. **Object-relative visual servoing.** Extract the desired gripper pose relative to the target object from the same clip. Estimate the object's pose and velocity in live frames, predict a reachable intercept, and command the joints to achieve that relative pose. Recording the estimated object motion and intercept pose lets us distinguish a tracking error from a late or unreachable command.
3. **Joint-conditioned reactive policy.** Give the controller the planned joint trajectory and live observations. On trials where the planner supplies both video and commands, this tests how much intent is recoverable from the arm trajectory alone.

## Prototype

The untrained PyTorch module in `elbows_learn/src/elbows_learn/reactive/policy.py` supports all three input combinations. The initial design uses two live image embeddings and four nominal lookahead samples. The action head produces six normalized SO-101 targets across shoulder, elbow, wrist and gripper. This scaffold assumes one camera and one nominal reference coordinate convention. A deployment adapter still needs time alignment, calibration, and the rig's actual joint and speed limits.

Run `uv run python elbows_learn/scripts/reactive_arm_latency.py` for batch-one CPU timing. The script encodes one synthetic 128×128 RGB image per iteration and uses cached references. It times the live encoder and action head after warmup. It does not measure image acquisition, resize, reference refresh, message delivery or motion.

## First controlled comparison

1. Script a nominal reach to a specified object and record its synchronized camera sequence and joint commands. Branch the same scene mid-reach into clean and disturbed rollouts by displacing the object laterally or vertically. Keep the original clip and commands frozen across each branch. Vary displacement direction and onset independently of the nominal reference. Start with a stationary gripper opening and score sustained reach to the displaced object. Add moving and tipping objects once spatial recovery works.
2. Generate corrective action labels from a privileged controller with access to the displaced target and robot state. Pair each disturbed observation with the original nominal reference and the corrective joint targets. Mixing clean and disturbed examples teaches when to preserve the plan. Split by scene, object, nominal trajectory and perturbation seed before sampling windows. Train with each nominal interface available independently.
3. First compare direct video inversion with object-relative visual servoing on the same nominal clips and disturbed rollouts. Include nominal replay as a baseline. Then evaluate the joint-conditioned and combined modes on those same trials. Use identical perturbations, command limits and vision delays. Measure final 3D target error, recovery success within the task deadline, clean-task degradation and corrective travel. Test generated reference clips separately from clean simulator video to expose planner hallucinations and timing drift.
4. Timestamp capture, observation receipt, model completion, command application and first measured corrective motion. Count distinct frames that actually influence commands per second, p95 capture-to-command age, missed 33.3 ms deadlines, and event-to-motion latency. Keep physics advancing during inference. Camera phase and servo response contribute even when the policy is fast. Existing rig measurements are in [lessons.md](lessons.md).

## What 30 Hz establishes

RTPolicy is a task-specific imitation policy. A frozen DINOv3 ConvNeXt encoder extracts features from three camera views. The model fuses and compresses them into 12 visual tokens, then conditions a four-step flow-matching transformer on those tokens and robot state to generate an action chunk. [RTPolicy, section III](https://arxiv.org/html/2610.41625v1#S3)

The real-robot experiments refreshed the policy at **10 Hz** and executed commands at **30 Hz**, giving the policy a new opportunity to react visually roughly every 100 ms. The headline **32.9 Hz** comes from a separate batch-one inference benchmark of 30.35 ms on the RDK S600 at INT16 precision. Our target is an applied full-arm command informed by a distinct camera frame every 33.3 ms. Capture-to-command age and disturbance-to-measured-motion latency quantify how promptly the arm responds at that cadence. [RTPolicy, sections V–VI](https://arxiv.org/html/2610.41625v1#S5)

The earlier `elbows_learn/scripts/tip_intercept.py` isolates the value of extrapolation in a one-axis alignment toy. Its 83.2% result applies to exact position samples and a scheduled intercept. It provides no full-arm, learned-policy or camera-loop performance measurement.

## Mixed-precision quantization for the nominal planner

ISTA-DASLab's Qwen4-35B-A3B release is a candidate technique for fitting a larger nominal planner on local hardware. GSQ learns weight assignments and group scales after training. RCO allocates a quantization type to each tensor under a total weight-size budget. At 3.25 bits per weight, IQ3_XXS placed 14.03 GB of weights on GPU and scored 76.08 against BF16's 75.91 across five reasoning and coding benchmarks, within benchmark noise. The shared n-gram table is memory-mapped on the host (40.96 GB BF16 or 21.76 GB Q8_0). Image input also requires a 0.90 GB vision projector. [Model card and memory breakdown](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF)

The card's December 7 speculative-decoding result compares the same IQ3_XXS build with multi-token prediction enabled and disabled. On three prompts with greedy decoding on one H200, relative generation speed ranged from 0.9× to 1.5×. For a compatible planner, benchmark quantization and speculative decoding separately. Replay identical visual observations and measure time to the first usable plan, peak host and device memory, and recovery success on paired disturbances. If the planner shares hardware with the fast controller, also measure p95 capture-to-command age while a new plan is being generated. [Speculative decoding test](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF#speculative-decoding)
