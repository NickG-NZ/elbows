# Full-arm reactive control

The research target is a local controller that updates the entire SO-101 arm and gripper from each fresh camera frame at 30 Hz, while a slower model supplies task intent. A displaced target mid-reach is a first test. Catching a tipping object also requires inferring velocity, reaching a feasible intercept pose, and timing contact.

## Two nominal interfaces

- **Video reference.** A video-action model or a WAM that predicts video supplies a time-indexed desired future. Encode that clip once on arrival. On each tick, compare recent live observations with the upcoming reference features. Condition the inverse model on that comparison, joint state, previous command and timing, then predict the next full-arm command. A reference showing an upright object can stay useful after a disturbance if the model learns the intended relation between the gripper and object. Exact pixel matching can drive the arm toward the object's old location.
- **Joint reference.** A VLA, Fast-WAM, or an action-producing video model supplies a nominal joint trajectory. Align its lookahead to the current time in the robot's joint coordinates. Condition the same local model on that trajectory and live observations. Predict a bounded full-arm correction. Joint commands alone can leave the intended object ambiguous when multiple objects lie along the nominal path. Include visually ambiguous trials and evaluate this failure separately.
- **Both available.** Use both inputs on the same trials to measure the extra information a visual reference provides. Cached video embeddings can come from our own encoder, so the initial comparison can use ordinary RGB outputs across planners. Reusing planner-native latents is a later speed and accuracy ablation.

Fast-WAM explicitly skips future generation at inference. OpenWAM describes factorized video prediction and inverse dynamics. Our question is how well an inverse controller can recover from an unexpected observation while the existing reference continues to describe the undisturbed scene. [Fast-WAM](https://arxiv.org/abs/2603.16666) · [OpenWAM](https://openwam.stanford.edu/)

## Prototype

The untrained PyTorch module in `elbows_learn/src/elbows_learn/reactive/policy.py` supports all three input combinations. The initial design uses two live image embeddings and four nominal lookahead samples. The action head produces six normalized SO-101 targets across shoulder, elbow, wrist and gripper. This scaffold assumes one camera and one nominal reference coordinate convention. A deployment adapter still needs time alignment, calibration, and the rig's actual joint and speed limits.

Run `uv run python elbows_learn/scripts/reactive_arm_latency.py` for batch-one CPU timing. The script encodes one synthetic 128×128 RGB image per iteration and uses cached references. It times the live encoder and action head after warmup. It does not measure image acquisition, resize, reference refresh, message delivery or motion.

## First controlled comparison

1. Script a nominal reach to a specified object and record its synchronized camera sequence and joint commands. Branch the same scene mid-reach into clean and disturbed rollouts by displacing the object laterally or vertically. Keep the original clip and commands frozen across each branch. Vary displacement direction and onset independently of the nominal reference. Start with a stationary gripper opening and score sustained reach to the displaced object. Add moving and tipping objects once spatial recovery works.
2. Generate corrective action labels from a privileged controller with access to the displaced target and robot state. Pair each disturbed observation with the original nominal reference and the corrective joint targets. Mixing clean and disturbed examples teaches when to preserve the plan. Split by scene, object, nominal trajectory and perturbation seed before sampling windows. Train with each nominal interface available independently.
3. Compare nominal replay, a geometric visual-servo baseline and the learned video-only, joints-only and combined modes. Use identical perturbations, command limits and vision delays. Measure final 3D target error, recovery success within the task deadline, clean-task degradation and corrective travel. Test generated reference clips separately from clean simulator video to expose planner hallucinations and timing drift.
4. Timestamp capture, observation receipt, model completion, command application and first measured corrective motion. Count distinct frames that actually influence commands per second, p95 capture-to-command age, missed 33.3 ms deadlines, and event-to-motion latency. Keep physics advancing during inference. Camera phase and servo response contribute even when the policy is fast. Existing rig measurements are in [lessons.md](lessons.md).

## What 30 Hz establishes

RTPolicy reports 30.35 ms inference on the RDK S600 for multi-view action-chunk generation. That is a relevant precedent for compute throughput. Measuring disturbance recovery and fresh-frame command age on the SO-101 addresses the closed-loop question directly. [RTPolicy](https://arxiv.org/abs/2610.41625)

The earlier `elbows_learn/scripts/tip_intercept.py` isolates the value of extrapolation in a one-axis alignment toy. Its 83.2% result applies to exact position samples and a scheduled intercept. It provides no full-arm, learned-policy or camera-loop performance measurement.
