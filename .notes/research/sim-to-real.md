# Sim-to-real transfer for robot control

**Research question.** When a skill works in simulation, which differences in the real robot, objects,
sensing or timing change the outcome? Measure each difference against the task. A few millimetres of
hand error may be harmless during transit and decisive at gripper closure. A stale velocity estimate
can make a controller try to stop an object that has already settled.

Start with [reactive manipulation](system-1.md). The immediate experiment is whether one controller
can leave a reach to save a rolling cylinder, let the same roll pass on request, and finish the reach.
Use exact state in simulation for that experiment. Keep the transfer work below as a separate line
of investigation. The numerical examples from other robots are reference points for designing tests.

## How to design a transfer experiment

| Gap | Measurement on the target setup | Matched test in simulation |
| --- | --- | --- |
| Actuation and load | Commanded and measured angles, velocity, tool pose, payload, controller settings | Replay identical commands, then replay plans through the controller from measured states. Compare errors approaching contact and after release. |
| Contact and object dynamics | Roll deceleration, tipping threshold, bounce, sliding, slip under load | Reproduce passive motion first. Then measure contact time, post-impact velocity and retention during a disturbance. |
| Geometry and appearance | Camera calibration and drift, lighting, occlusion, error against measured object pose | Replay one physical trajectory with different camera poses and appearances. Measure position and velocity error with the gripper near and far. |
| Timing | Timestamps for capture, state estimation, inference, command issue and measured motion | Vary observation age, dropped frames, command delay and servo response separately. Measure time to the first useful change in arm motion. |
| Plan and goal | Plan update cadence, discontinuities, changes of goal and planner errors | Hold the scene fixed and change only the goal. Then hold the goal fixed and change the plan. Check decisions, task completion and smooth recovery. |

1. **Establish the reference.** Save the policy, simulator, rig settings, reference, goal, timestamps and
   random seed. Pair each disturbance with an undisturbed trial. Count unnecessary interventions,
   sustained saves, releases and completion by the deadline. Keep first-attempt results separate from retries.
2. **Identify systematic errors.** Use short windows starting from measured states. Fit on some
   recordings and check others from different sessions, loads and speeds. Report per-joint error and
   task-space error around critical events. Check whether multiple parameter sets explain the data equally well.
3. **Separate ordinary variation from stress.** Record the source, units, distribution, correlations and
   resampling frequency for each parameter. Keep persistent calibration offsets constant within an
   episode. Model sensor noise and jitter at their actual cadence. Reserve wider, hypothetical ranges
   for stress tests. Change one factor at a time before testing combinations.
4. **Spend real data where it helps.** Collect missing interactions such as contact, occlusion and recovery.
   Split by physical episode, object and session before generating new views. Report distinct trajectories,
   rendered variants, real hours and training weights separately.
5. **Evaluate transfer.** Compare exact state, degraded state, vision in simulation and hardware on
   matched cases. Report outcomes by difficulty and uncertainty across seeds. Record whether hardware
   data supported calibration, demonstrations, policy updates or evaluation. A policy can transfer
   without on-robot updates while still relying on real demonstrations.

## Current evidence on the SO-101

- **Actuation.** The [robotd servo model](../../elbows_sim/src/elbows_sim/robots/so101/actuators_robotd.toml)
  fits a second-order response to one 10-second free-motion recording. The shared fit had 1.1° RMSE
  versus 7.0° for the command alone. Shoulder pan had little excitation. The fit used torque limit 600
  and a 3 rad/s speed cap. The current configuration uses 800 and 4 rad/s. Repeat identification under
  the current settings before interpreting the fit as representative. Contact compliance remains unmeasured.
- **Sensitivity.** The [tracking experiment](system-1.md#variable-plans-for-tracking-autoresearch-2026-12-20)
  draws natural frequency and damping ratio independently per joint and episode. Training and standard
  evaluation use multipliers 0.90–1.10. Stress uses 0.80–0.85 or 1.15–1.20. These are experimental
  ranges. On the same 32 fast general plans, the earlier actor passed 30 with the fitted response and
  12 under stress. Feedforward passed 31 and 6 respectively. This measures sensitivity. The incidence
  of such deviations on hardware is unknown.
- **Perception.** The [simulated camera and tracker test](rl-policies/perception-real-test.md) measured
  3.6 mm median position error with the arm clear and 10 mm near the gripper. Across 96 starts,
  success was 79% with perception and 88.5% with exact state. The perception test included one pixel
  of noise, 5% dropped frames and 40 ms latency. See also the [camera calibration notes](../handoff-camera-calibration.md)
  and [scene reconstruction and distillation proposal](../real-to-sim-and-distillation.md).

**Later hardware study.** Record synchronized approaches, reversals, closures and releases across
loads. Compare replay of commanded targets with replay of the same plan tokens through the saved
controller. Fit on whole recordings and hold out sessions. Measure tool error at interception, contact
timing, passive roll distance and release success. Use the residual variation to choose training ranges.
Until then, keep the current fitted response fixed for the main reactive comparison.

### What to vary for a visual System 0

Our intended fast controller will use vision to decide whether to interrupt a plan. That puts
camera errors directly in the control loop. Treat the amount of actuator variation and the
amount of visual variation as separate decisions.

- **First establish the behaviour.** Use exact object state and fixed fitted servos for the
  [paired intervention experiment](system-1.md#next-experiment--interrupt-a-reach-then-finish-it).
  Vary the reach, goal, roll timing, speed and distance to the edge. This tests when to act.
- **Test actuation separately.** Compare training with fixed servos against a narrow range
  supported by recordings. Use the same starts, plans, seeds and update counts. Keep the wider
  response shifts as diagnostic tests. A large drop under stress alone tells us little about how
  often the robot will encounter that shift.
- **Train the visual controller on multiple views of the same event.** Replay both saves and
  deliberate non-interventions. Vary viewpoint, intrinsics, distortion and mounting pose around
  the measured calibration. Keep each camera consistent throughout a sequence. Change background,
  materials, lighting, exposure and blur across replays. Include views where the arm occludes
  the cylinder during contact. Keep the physical trajectory and goal fixed across visual variants.
- **Test timing in closed loop.** Vary frame age, jitter and dropped frames independently of servo
  response. Compare an exact-state controller and the visual controller on matched disturbances.
  Report paired success, false interventions and time to measured arm response. Re-rendering stored
  trajectories cannot reveal how the policy recovers after its own actions change the next view.

## Reference study — SuperSONIC on the Unitree G1

Luo et al., [SuperSONIC, Scaling and Unifying Perceptive Skills for Humanoid Loco-manipulation](https://nvlabs.github.io/SuperSONIC/),
18 December 2026 report. The paper calls the 50 Hz whole-body controller **System 0** and the
perceptive policy **System 1**. Our [System 1 notes](system-1.md) use that name for the fast reactive
controller. Compare the functions of each layer when applying the results.

The report describes deployment without task-specific real-world fine-tuning or on-robot RL.
It combines physical calibration, randomized simulation, multiple visual replays, real manipulation
demonstrations and a frozen low-level controller during higher-level RL. The reported transfer
recipe uses an explicit dynamics fit. It does not describe a learned actuator or residual dynamics
model or teacher–student distillation as its transfer mechanism.

### Which stage uses each randomization?

**The 80-parameter fit is for synthetic grasp generation.** System 0 already knows how to execute
the edited motion tokens when the authors fit the MuJoCo model. During this search its weights
stay fixed. Table 32 lists no sampling of actuator gains, damping, joint friction loss or armature
during System 0 PPO. Its ankle-pitch gain adjustment is a constant. The paper separately varies
contact friction and the resistance of objects such as drawers.

| Stage | What learns or changes | Reference |
| --- | --- | --- |
| System 0 PPO in Isaac Lab | Train the whole-body controller from commands and proprioception. The actor has no camera input. Task critics receive privileged simulator state. | §4, Table 32 |
| Grasp synthesis in MuJoCo | Replay edited pickups through the trained controller. Fit dynamics, search placements and retain successful grasps. | Appendix B.2.2, Table 13 |
| System 1 imitation data | Render validated trajectories under different viewing conditions and augment the examples used to train the perceptive policy. | Appendices B.2 and D.3 |
| System 1 GRPO in Isaac Lab | Update the perceptive policy in token space while System 0 stays frozen. | §5.5, Appendix E.2, Tables 36–37 |

The table records **where a fresh variation is introduced**. A visual replay inherits the physics
of the saved trajectory. A dash means no additional variation is described for that stage.

| Factor | System 0 PPO | Grasp synthesis | System 1 imitation data | System 1 GRPO |
| --- | --- | --- | --- | --- |
| Contact | Friction and restitution | Friction at floor, fingers and supports | — | Friction and restitution by task |
| Mass and centre of mass | Torso ×0.8–2.5, backpack ×0.8–1.2 | Torso ×0.90–1.15, backpack ×0.90–1.25 | — | Terrain and manipulation. Torso ×0.8–2.5, backpack ×0.9–1.25 |
| Actuator dynamics | Fixed ankle-pitch PD scale ×2/3 except terrain | Calibrated ranges in Table 13 | — | Fixed in manipulation. No terrain ranges listed. |
| Joint offsets | Default position ±0.01 rad | Target ±2°, shoulder and waist pitch −2° to 0° | — | Same degree ranges for terrain and manipulation |
| Pushes | Every 4–6 s | — | — | Disabled on stairs, unspecified elsewhere |
| Sensor readings | Proprioceptive noise | — | Perturb half of simulated examples | Controller observation noise |
| Initial state | Pose and velocity perturbations | — | — | Terrain perturbations |
| Commands, motion augmentation and object curricula | Command noise, freezes, swaps, wrist offsets and resistance ramps | — | — | — |
| Appearance and camera calibration | No camera | — | Multiple views, lighting, materials, calibration, exposure and blur | Terrain and manipulation. Navigation keeps original scenes and calibration. Blur is listed for all tasks. |
| Image age | No camera. No action delay listed. | — | 20–100 ms with history jitter | 40, 60 or 80 ms per worker |
| Compression, cropping and state dropout | — | — | Applied to training examples | — |

**Working hypothesis.** The controller sees ten steps of joint positions and velocities, root
angular velocity, gravity and prior actions (§4, p. 20). Closed-loop feedback plus training under
pushes, mass changes and noisy observations may help it tolerate gain errors in balance and tracking.
Even a small position error at closure can put a fingertip on the wrong side of an object.
The paper does not isolate this mechanism. The pickup fit ranges also do not establish the size of
gain errors the controller tolerates. Our visual System 0 adds a reason to study camera variation
even if a fixed actuator model proves sufficient.

### Data volume and reuse

Figures 3 and 16, Tables 11–12, 17, 21–22 and §5.4.1 distinguish robot interactions from visual examples.

| Source | Physical or scene diversity | Synthetic visual episodes | Hours |
| --- | --- | ---: | ---: |
| Pickup | 20,660 selected teleoperated demonstrations → 185,504 validated simulated pickups | 1,531,465 | 5,425.9 |
| Terrain | 84,000 stair trajectories × 15 visual replays | 1,260,000 | 1,813.0 |
| Navigation | 3,382 scenes | 556,094 | 1,589.0 |
| Total | | 3,347,559 | 8,827.9 |

- The manipulation data include about **1,467.5 hours of real teleoperation**. This is the implied
  balance from Figure 3 and Table 12, calculated as 6,683.3 hours of pick and place less 5,425.9
  synthetic hours, plus 210.1 hours of opening and closing. Navigation and terrain use synthetic
  demonstrations for the perceptive policy. The controller also has its own motion data.
- Around 90% of real teleoperation used earlier controllers. They fit new motion tokens to match
  the source controller's torques. On a 30-object tabletop test, direct re-encoding scored 63.3%,
  fitted tokens scored 86.7% and 96.7% for two target controllers, and the source scored 86.7%.
- Navigation includes 13 scanned and reconstructed scenes, 685 Gaussian-splat reconstructions
  (668 ScanNet++, 16 Replica and one NVIDIA-NuRec), 1,239 authored scenes and 1,445
  language-model-designed scenes. For manipulation, the paper
  describes gsplat backgrounds composited with a Warp-rendered robot and objects, randomized RTX
  scenes in Isaac Sim and furnished rooms including SAGE. Physical validation precedes visual replay.

### Controller training in Isaac Lab

Table 32 gives the following System 0 settings. Ranges are uniform unless specified. Some settings
are task-specific, including zero friction and restitution on the left gripper links for refrigerator opening.

| Factor | Training setting |
| --- | --- |
| Contact | Static friction 0.3–1.6, dynamic friction 0.3–1.2, restitution 0–0.5 |
| Mass and geometry | Torso and wrist-yaw links ×0.8–2.5, backpack ×0.8–1.2, torso centre of mass ±(2.5, 5, 5) cm, default joint positions ±0.01 rad |
| Fixed gain change | Ankle-pitch PD gains ×2/3 except for terrain. The table gives no explanation for this choice. |
| Pushes | Every 4–6 s, root velocity perturbations up to ±(0.5, 0.5, 0.2) m/s and ±(0.52, 0.52, 0.78) rad/s |
| Initial state | Task-dependent pose and velocity variation. Joint positions ±0.1 rad for general tracking, pickup, terrain and sitting, ±0.02 rad for drawers, doors and refrigerators |
| Proprioception | Joint position ±0.01 rad, joint velocity ±0.5 rad/s, root angular velocity ±0.2 rad/s, projected gravity ±0.05 per component |
| Commands | Global link trajectory offset ±1 cm per axis and heading ±1° per episode, plus ±1 cm per element each step. Table 32 lists no randomized action delay. |
| Reference changes | Freeze from a random frame to the end with probability 0.1. For motion tracking, wrist offsets with probability 0.3 and upper-body swaps with probability 0.5 on an eligible subset |
| Object curricula | Drawer friction 0–0.1 → 1–30 over 50,000 iterations. Refrigerator hinge friction 0–0.1 → 5–10 and peak seal torque 0–0.1 → 2–8 N·m over 2,000 iterations |

### Closed-loop identification for synthetic pickup in MuJoCo

Appendix B.2.2.2, equations 9–10 and Figure 42. The quantity of interest is where the fingers arrive
at closure. Each of five G1s contributes 12 recordings. Start each one-second window at its measured
state and replay 50 recorded motion tokens through System 0. Fit one set of 80 parameters shared
across the five robots. Each of 16 joint groups has $K_p$, $K_d$, friction loss, damping and armature inertia.

$$
\theta^\star = \arg\min_{\theta \in \mathbb{R}^{80}}
\frac{1}{60}\sum_{r=1}^{60}
\frac{\sum_{w\in\mathcal W_r} a_w\,\ell_w(\theta)}
     {\sum_{w\in\mathcal W_r} a_w}
$$

$$
\ell_w = e_R + 0.5\,e_L +
\frac{0.1}{J}\sum_{j=1}^{J}
\left[\mathrm{RMS}_w(\Delta q_j)
+0.1\,\mathrm{s}\,\mathrm{RMS}_w(\Delta \dot q_j)\right].
$$

Each recording contributes equally. $\mathcal W_r$ contains its windows. Windows ending within
25 frames of closure receive weight $a_w=3$, all others 1. Failed windows cost 100. The peak hand
position errors $e_R,e_L$ are in centimetres at the finger-pad midpoints. The $J=29$ body joints
use angle errors in degrees and velocity errors in degrees per second. Three CMA-ES fits use
16 proposals per generation.

**Turning fits into ranges.** Table 13 uses the spread of the fits for 47 parameters, nominal ±5%
for 27 including weakly constrained armatures, and fixed zero for six. Left and right joints in a
group share a draw. These are pickup-generation intervals, distinct from the controller training
settings above.

| Joint group | $K_p$ multiplier | $K_d$ multiplier |
| --- | ---: | ---: |
| Knee | 1.00–1.10 | 0.50–0.70 |
| Ankle pitch | 1.10–1.20 | 1.35–2.25 |
| Waist roll | 0.70–0.80 | 1.60–2.75 |
| Waist yaw | 0.70–0.85 | 0.60–0.75 |
| Elbow | 0.80–0.90 | 0.95–1.05 |
| Wrist pitch | 0.95–1.10 | 1.25–1.90 |

Target offsets are ±2°, restricted to −2° through 0° for shoulder and waist pitch. Robot–floor,
finger–object and object–support friction each range from 0.3 to 1.6. Mass and inertia multipliers
are 0.90–1.15 for the torso, 0.90–1.25 for the backpack and 0.80–1.15 for both wrist and gripper
assemblies. Torso centre of mass varies by ±(2.5, 5, 5) cm. Candidate placements share physics draws.

**Retention test.** After a secure lift, apply a force of magnitude $mg$ for 30 frames. Its direction
sweeps from −30° to +30° about the world vertical relative to the wrist-to-gripper vector. Remove
the force and hold for another 100 frames to check for dropping or slipping (equation 15, pp. 69–70).
These 130 frames are used only to filter grasps and do not appear in the training episodes.

### Cameras, appearance and timing

Appendices B.2 and D.3 and Table 36. Rendering and goal projection share camera calibration and
the eight-coefficient OpenCV distortion model. Horizontal fields of view are about 107° for the head
and 103° for the wrist. Navigation and terrain also use a grayscale stereo pair with RGB.

| Factor | Setting |
| --- | --- |
| Intrinsics | Focal length ±1.5%, aspect ratio ±0.3%, principal point ±8 px at 320 px width, shared ±1% scaling of the first three radial coefficients per lens |
| Extrinsics | Manipulation head translation ±2 cm and rotation ±0.05 rad per axis. Wrist translation ±1 mm, rotation ±0.5°, plus pitch from −4° to 0° |
| Appearance | Exposure ±1 EV, red and blue gains 0.9–1.1, independent body and gripper brightness ×0.7–1.4 log-uniform, blur probability 0.25, varied dome and sun lighting |
| Video during supervised training | Image age 20, 40, 60, 80 or 100 ms with probabilities 30%, 30%, 30%, 5%, 5%. Earlier frames get independent jitter of −1, 0 or +1 control steps. Views and tracked points shift together. |
| Crops and codecs | Keep 95% of each image dimension before resizing. JPEG on 10% of examples at quality 60–95, MPEG-4 on 5%. Views and frames share settings. |
| State dependence | Perturb proprioception in half of simulated examples. Drop all three state embeddings together in 20% of examples across tasks. |
| Video during RL | Fixed 40, 60 or 80 ms per worker. No additional command delay in Table 36. |

### Higher-level RL and evaluation on hardware

System 0 stays frozen during GRPO. System 1 explores through tokens. This constrains the command
interface but does not guarantee that every possible token sequence will transfer. Rollouts within
a group share scene, initial state, goal, physics, controller noise and blur draws. Policy sampling
varies independently. Navigation preserves each scene's original appearance, calibration and robot
dynamics (Appendix E.2).

**Stage matters.** In manipulation RL the actuator gains, damping, joint friction and armature
stay fixed (Table 37). Contact friction varies over 0.3–1.6. Torso, backpack and wrist/gripper
mass multipliers are 0.8–2.5, 0.9–1.25 and 0.8–1.15 respectively. Joint calibration offsets, sensor
noise and camera variation remain active. The three-fit ranges above apply to generating pickups.

| G1 hardware test | Reported result | Protocol |
| --- | --- | --- |
| Manipulation | 94% tabletop, 78% floor, 87% varied platforms, 88% targeted placement, 78% articulated opening | 100 trials per setting except 105 opening trials, up to two autonomous retries (Table 7) |
| Navigation | 178/184 across two unseen rooms, 99% in room 2 by day and night | Synthetic navigation training (Table 10) |
| Controlled stairs | 99/100 | Four steps, no retries (Table 8) |
| Stairs in the wild | 171/176 | Single attempts on full flights (Table 9) |
| Stair RL comparison | 88% → 98% | Separate strict-criteria comparison over 100 trials (p. 39) |

For our project, the most useful comparison is whether a stable low-level controller and a learned
token policy preserve enough freedom to intervene. Test that after establishing what one full-action
reactive policy can do in simulation.
