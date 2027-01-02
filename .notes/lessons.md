# Lessons learned

Things we learned the hard way. Newest first. Each: what happened, why, and what to do about it.

## 2027-01-02 — Measure exploration at the intended contact surface

During eight matched box carries, sustained arm noise moved the hand a
median 110 mm off its baseline path at peak deviation. The forearm still
cleared the roller by at least 122 mm at the sampled control ticks. The
[PPO sweep](research/system-1.md#correlated-exploration-during-carrying-2027-01-02)
recorded 583 payload hits and zero forearm contacts on 1,343 valid stop
attempts. Check which surface can reach the object while preserving support
before spending another run on larger joint perturbations.

## 2027-01-02 — Separate skill retention from new saves

Requiring the object goal for nominal credit preserved a box transfer that
both original PPO runs lost. On 12 perturbed quiet starts all policies picked
up the box. The original runs then had an unsafe release every time, while
the gated runs and warm policy delivered all 12. Across all four training
runs there were zero valid stops in 384 carry interceptions. Compare
pickup, support and delivery against the warm policy. Replay quiet commands
under disturbance before counting a joint success as a new reactive skill.

## 2027-01-02 — Identify what guidance amplifies

A shutter controller with rail feedback masked still sees the plan, robot
and past actions. Its output is a guess under missing information. Taking
a larger step away from that guess amplifies the initial pull as well as the
catch. At 1.10 guidance the same 24 soft descents drew 15 contacts on one
training seed and two on another. Keep the sensor stream intact when testing
the effect of a protection goal. Check each training seed against its own
unguided checkpoint, and compare physical success with the detour rule removed.

## 2026-12-30 — Evaluate both outcomes on the same pull

After the reverse curriculum the mean shutter reward rose from 0.596 to 0.662
on 48 fresh pairs. Success on both descents fell from 25 pairs to 10. The arm
left every soft rail alone but exceeded 10 N on 37 fast descents. Report the
two physical outcomes together and count soft-close contact separately from
command deviation. A frozen prefix can generate good starting states while
shared weights drift on those same inputs. Check the unassisted actor from
reset throughout training.

## 2026-12-30 — Check the pull before debugging the catch

The large shared actor lost all 19 verified shutter saves after PPO. On one
pull the largest change in normalized action on identical observations was
0.0075, yet the commands diverged by 0.56 rad in closed loop. Switching from
the warm actor to PPO at 112 mm of rail travel yielded 30/48 fast passes.
Reversing the order gave 1/48. The approach changes the state and sensor
history inherited by the catch. Evaluate from reset and exchange checkpoints
at a physical landmark to locate a regression. Keep matched quiet trials in
the test. A good landing can hide an unnecessary intervention or a force spike.

## 2026-12-29 — Measure the catch as well as the landing

The shutter reached the sill at 0.027 m/s with both an immediate catch and a catch
delayed 120 ms. Peak simulated contact load rose from 4.2 N to 29.7 N. One more
control tick of delay made the impact faster than leaving the shutter alone.
Check which surface the hand touches, whether it re-hooks the cord, peak load,
rebound, impact speed and withdrawal. Exclude first contacts after the sill strike.

## 2026-12-29 — Verify support through touchdown

A vial dropped from the gripper could finish upright inside the destination pad. After
confirming a lift, trace back to the last tabletop contact and check both jaws at every
physics step through the next touchdown. Report the first unsupported height and speed
immediately before impact alongside final pose. This also distinguishes gentle closure
from a shutter that slams into the same end stop.

## 2026-12-29 — Check existing skills after adding a new payload

The wider shared clone fit the action labels more closely but delivered fewer boxes and
cylinders on the development split. The smaller clone still passed the filmed door example
while losing four other paired interceptions from the report. Replay the full paired set.
Score pickup, unsupported release, delivery and the second object's outcome separately.
An empty gripper can avoid a drop, and a successful transfer can still hit a passing object.

## 2026-12-29 — Replay quiet commands and perturb successful grasps

The box teacher kept the post upright in seven strong trials. Replaying the matching still
commands with the push restored saved it in six of them. Count those separately and exclude
them from rescue demonstrations. Also test the robustness of successful transfers. On the
cylinder teacher at seed 24005, changing one float32 pan target by 5.96e-8 rad at tick 600
flipped both still trials to unsafe at tick 613.5. A successful scripted example on a repeated
pickup pose is weak supervision for contact. Check nearby poses, control noise and support at
every physics step before expanding that dataset.

## 2026-12-29 — Check each initialization on the full manipulation task

The motion tracker completed all 16 still fixture trials yet missed all 16 still pickups. A zero
unsafe release count hid that failure. The reach actor opened the drawer on all eight still trials
but never finished the complete task. Compare pickup, safe delivery, withdrawal and protection on
matched starts before and after PPO. Keep strong disturbances separate from negative controls.
Our first shared actor got 113 combined successes during training, all on controls.

## 2026-12-29 — Score door opening by hinge angle

The door passed a 65 mm handle displacement test after opening just 32°. The handle travels in
an arc and even reverses its motion toward the base late in the swing. Check sustained hinge
angle after the arm lets go. A brief swing past the target or a gripper still supporting the
panel should fail.

## 2026-12-29 — Measure the resistance the arm actually encounters

Increasing drawer joint friction loss from 3.84 to 30.72 N left the frozen tracker's final
travel unchanged at 91.9 mm. On the exact start the dry-friction constraint peaked at 5.75 N
in the 50 Hz samples at the higher setting. Log the joint's own friction row separately from
damping, contacts and motor friction. A configured limit alone cannot establish the load tested.

## 2026-12-29 — Check whether a save requires a change of plan

On 16 box carries with a tipping post (composition probe, seed 1002), the ordinary servo tracker
steadied the post 12 times just by following the plan. All 16 still controls delivered the box.
Only four starts showed a need to change the plan. Pair each disturbed trial with clean playback
and the same disturbance under the unmodified tracker. Report which starts actually need a
correction before attributing successful contact to a learned reaction.

## 2026-12-29 — Verify fixture travel in the compiled scene

The first door reference tracked closely while the hinge barely moved. Its 0.6 limit compiled as
0.6 degrees because MJCF defaults to degrees. Set the angle unit explicitly and test actual handle
travel, release and sustained opening. A replay with the handle fixed must fail even with exact tracking.

## 2026-12-28 — Compare the first grasp with the regrasp

After focused PPO the arm delivered all 64 blocks upright following an early straight
stop, yet none of the 16 matched braking controls finished upright after cancellation.
The same actor reached the destination with very different block orientations depending
on whether it had regrasped. Score placement separately for each grasp history and
measure tilt before descent. A successful recovery can hide an unreliable initial grasp.

## 2026-12-28 — Separate a lost grasp from a block tipping after touchdown

On 16 early straight stops the guided PPO actor got the block to the table in the jaws
every time. All 16 then lost support for 2.5–7.5 ms in total and finished on their side.
PPO alone also delivered five blocks on their side in seven successful trials. Report
first support loss relative to touchdown and final orientation alongside the existing
delivery score. A stable block inside the target can be lying on another face.

## 2026-12-24 — Test a learned intervention decision throughout the transfer

Training on paired decisions at object launch missed a second source of triggers. The
network could interpret a cylinder bouncing in the far tray as a new threat. In six later
episodes this led to a set-down attempt after the object had left the table. Including
full-rate falling and bouncing examples in the negative set and using transverse speed
and axis deviation magnitudes removed these triggers on both evaluation seeds. Log the
first decision tick and compare it to launch, tray contact and delivery.

## 2026-12-24 — Check the grasp at disturbance onset

Changing the upright post to a stationary sideways cylinder broke pickup before any roll.
The payload head had seen a single object pose during pickup. A count of missed stops alone
hid that failure. Report the full episode from reset, then replay a successful pickup and
hand control back before launch. Check the block is actually airborne and gripped at onset.
Separate immediate loss of support from an unsafe final handoff. Replay the entire nominal
carry too, to check that an unattended fast object really reaches the tray.

## 2026-12-23 — Keep safe deliveries after a missed brace in the cloning data

Filtering carry demonstrations to successes on both objects removed every recovery after a
fallen cylinder. The first neural clone could pick up the block yet lose it well after contact.
Include safe deliveries even when the cylinder falls, and score delivery conditional on the
miss. Track pickup too. The unmodified reach actor recorded zero drops because it never lifted
the block.

## 2026-12-21 — Check the handoff at physics rate

The SO-101 block could finish on target even after the jaws opened early. In one replay a jaw lost
contact one 2.5 ms physics step before table contact registered. The 50 Hz trace missed the gap.
That contact sequence alone cannot prove free fall. Record jaw and table contacts independently
through withdrawal, check speed before impact and allow an overlap. Vary early opening requests
through the descent too. A gain that kept the block secure high above the desk failed near it.

## 2026-12-21 — Check recovery all the way to placement

The first SO-101 carry controller kept responding to a cylinder's residual wobble even when the
arm was well past it. Five of 32 deliveries failed on the first push set despite maintaining grip
through the carry. Compare the late gripper trajectory to the undisturbed motion, check both jaw
contacts until planned release and measure the block after withdrawal. Count a brace only alongside
the delivery result. A block can also slip gradually during a long physical grasp.

## 2026-12-21 — Score the clone before crediting RL with intervention

The goal-paired clone already made first contact on 127 of 128 threatened rolls and none
of the matched pass rolls on fresh CPU starts. Only 40 saves also finished the reach. On the
GPU comparison, both PPO variants made every intended contact. Fading demonstration guidance
improved completion and preserved ordinary motion. Check first contact, object outcome, reach
and paired goals separately. Compare the same starts on the same backend across checkpoints.

## 2026-12-20 — Test both goals from the very same handoff

Assisting only saves associates a distinctive incoming arm motion with one goal. The SO-101
actor improved at finishing saves but touched the same 33 of 128 cylinders under both goals
after 200 ms of help. On 12 of its successful saves the tracker demonstrated an untouched pass
from that same state. Pair opposite goals after an identical prefix and check that only the
intent input changes. Separate first-contact saves from objects that settle without any contact.

## 2026-12-20 — Match PPO's advantage horizon to the collected rollout

The intervention task collected 250-step episodes but inherited a 32-step PPO configuration.
The GAE loop ran backward from tick 31 using the final observation for bootstrapping, leaving
advantages at zero for ticks 32–249. A finite loss and a correct likelihood ratio both passed
our tests. Set `rollout_steps` from the task horizon and check it against the reward tensor.
Test a reward only at termination with a prefix longer than the default horizon. Verify the
advantage and return on every retained tick at the input to the PPO update.

## 2026-12-20 — Separate assisted contact from a learned catch

In the first SO-101 intervention batch about 80% of threatened rolls saw contact. That was
also the fraction selected for assistance. Even when PPO excludes the expert prefix, the
episode's contact flag can already be set at handoff. With both linear fades, contact reached
zero before assistance ended. Score deterministic unassisted episodes from reset and compare
the hand path with the same reach and a stationary cylinder. For reverse curricula, log whether
contact had already occurred at handoff and count first contacts under learner control separately.

## 2026-12-20: Repeat the same seed when comparing time-limited PPO runs

Two 180-second L4 runs of the same SO-101 tracker at seed 0 scored 82.2917 after imitation.
Their last logged PPO iterations were 700 and 520. The final policies scored 82.6209 and
81.1152, a larger difference than twice the sample standard deviation of the four-seed pilot.
A time budget measures throughput and learning together. Log update counts, compare matched
seeds at the same number of updates for algorithm changes, and repeat a proxy win before
attributing the gain to the proposed change.

## 2026-12-20: Check learning rate when fading imitation

The SO-101 token policy lost tracking before the expert weight reached zero at an actor learning rate
of 1.5e-6. With the same schedule and critic rate, an actor rate of 1e-7 preserved tracking over 240
outcome-only iterations on one seed. Compare physical errors with the saved warm start. Pass rate alone
missed the tradeoff between closer hand tracking and larger joint error. Check the last policy after
the fade, since a best checkpoint during supervision cannot demonstrate retention.

## 2026-12-20: Evaluate a cloned tracker before and throughout PPO

On SO-101, a motion follower cloned from servo feedforward still passed 127 of 128 nominal clips after
20 PPO iterations and passed none by iteration 80. Freezing observation statistics alone also failed.
Retaining expert labels on the PPO rollouts kept deterministic tracking near its starting success rate
in the matched pilot. Keep the imitation checkpoint and report held-out errors for it, the best policy
and the final policy. A checkpoint selected early can hide collapse. Exploration noise also makes a
300 ms low-velocity hold very unlikely in training, so measure it separately with deterministic actions.
For the reactive extension, test where the nominal imitation term can be removed without losing tracking.

## 2026-12-19: Keep optional vision imports out of the state-only training path

The first reactive execution Modal container exited before PPO initialized. Importing the recipe registry
loaded the tracking wrapper and the perception package, which imported OpenCV for a single silhouette
measurement. Import OpenCV inside that function. When testing the state-only path locally, block `cv2`
in a fresh interpreter before importing the recipes. The workspace installs the perception extra by default.

## 2026-12-19: Check the actual starts in paired delay evaluations

The first reactive execution delay comparison held the seed fixed but sampled delays before the reach and
launch. Those extra random draws changed the trials. Draw optional delays last for a single batch and test
that reference, object, scenario and launch match. For multiple batches, use separate random streams or
save the starts, since the next reset would still see a different generator state.

## 2026-12-17: Verify the entire transfer after changing a contact mesh

The SO-101 soft fins changed which part of the jaw loaded the brick. Our previous LEGO expert still established a lift on 15 of 20 known scenes, but only 12 ended in a verified placement. Track bilateral support through the opening command and check the final resting surface. Also inspect the lowest corner of the box during the approach and landing. A successful placement can still contain visible table penetration in MuJoCo.

## 2026-12-17: Compare Warp with the CPU backend by outcomes, after sizing its constraint budget

Catch-roll on Warp first ran with the default 64 constraint rows per world. It printed "nefc overflow" warnings
(easy to miss among Warp's start-up output) and dropped contacts. The CPU backend needed up to 76 rows per world
(MuJoCo's `d.nefc`, over 256 randomised episodes of v4 and random actions; a condim-6 cylinder's contact alone takes
up to 10 rows). The scene now asks for 128 (`SceneSpec.max_constraint_rows`). Measure `nefc` on the CPU backend
under the task's own motions before running a new scene on Warp.

Even with enough rows, single episodes diverge between the backends: 0.2 mm after one control step, up to centimetres
after a second, more when a roll clips the arm (Warp computes in float32, the CPU in float64). Compare statistics
instead: over 256 randomised starts, hold-still and v4 outcomes matched within a point or two (v4 83% at rest on
the CPU, 82% on Warp). Per-env physics is better checked with targeted tests, such as reading friction off a sliding
deceleration, run on both backends (`elbows_sim/tests/test_tasks_so101_catch_roll.py`).

Warp also turns a world's state non-finite now and then, from ordinary states (the object resting on the table,
joints under 2 rad/s): about one world in 500k control steps of catch-roll under random actions, after an
"EPA_HORIZON" overflow warning from its convex collision (the horizon size is a compile-time constant in
mujoco_warp 4.0.1). The object then counts as fallen, the reset hides the cause, and only a NaN reward is left, which
would ruin a PPO update. `TaskEnv` now ends such episodes as truncated with no reward and counts them as
`sim_failed`. Watch `ep_sim_failed` in training logs; if it grows, look at the colliding geoms.

## 2026-12-17: MuJoCo Warp constraint capacity at randomized starts

The original `so101_pose` was a quick test of basic learning. Its independent random joint starts
produced physically impossible poses. It now resets to the scene default. Check the task's initial
states before using solver warnings to set general backend defaults.

Warp's contact buffer is shared across worlds, but each world has its own constraint row budget
(`njmax`). In 65,536 old SO-101 pose starts sampled with seed 42 and the default range, 9,474 exceeded
64 rows, eight exceeded 256, and the maximum was 278. The worst poses put links through each
other and the floor. Finite rewards alone don't rule out dropped constraints.

Check both resets and steady motion before sizing a scene's buffers. A larger budget costs memory
and solver work even in worlds with few contacts. Over five batches of 256 worlds on Warp CPU,
eight control steps took a median 375 ms at 320 rows and 456 ms at 1,024 rows, with identical final
joint positions. GPU throughput needs separate measurement.

## 2026-12-10: Modal images that copy our source don't get our dependencies

Adding `jaxtyping` to `elbows_sim` (for tensor shape annotations) would have broken the LEGO latent-head jobs: their
images copy `elbows_sim`/`elbows_learn` source onto the FLUX upstream venv (`add_local_dir`,
`add_local_python_source`) instead of installing our packages, so a new import-time dependency isn't there.

- When adding a dependency to `elbows_sim` or `elbows_learn`, grep for `add_local_dir`/`add_local_python_source` and
  install it in those images too (`scripts/so101_latent_head/modal_app.py`, `rollout_modal.py`).
- Server images that load only single files (`g05/upstream.py`, `groot/policy_server.py`) must stay free of
  package imports; their inline imports are deliberate.

## 2026-12-09: resizing a MuJoCo geom at runtime needs more than `geom_size`

`so101_catch_roll` gives each env its own cylinder size and mass by writing them into the shared MjModel before
stepping that env. Setting `geom_size`, `geom_rbound`, `geom_aabb`, mass and inertia wasn't enough: a cylinder
enlarged from 3 to 4 cm radius rested 1 cm into the table. The body's bounding-volume node (`bvh_aabb`) still held
the old extent and gated collision. `dof_M0`, `dof_invweight0`, `body_invweight0` and `dof_length` were stale too.

- When changing compiled model fields at runtime, diff every numeric array against a model compiled with the new
  values. `test_resized_body_matches_a_model_compiled_at_that_size` does this for `FreeBody`.

## 2026-12-06: bringing up a second VLA (GR00T N1.7) on the SO-101

- **Read the training data before trusting a checkpoint's model card.** robocurve's GR00T card didn't
  state units or calibration. Each dataset's `meta/episodes_stats.jsonl` (LeRobot v2.1) did: they all
  use LeRobot's older convention (shoulder lift ~190 and elbow ~180 folded, gripper 0-100), the same as
  G0.5's, so the rig's G0.5 mapping carries over. Wrist roll's zero differs between datasets.
- **Check a mapping against recorded frames, not just formulas.** Posing the sim arm at a dataset's
  recorded states through our inverse mapping and comparing with its video checks signs and offsets
  without hardware. (Formula-only verification missed the 4° pan error on 2026-12-04.)
- **Zero-shot VLAs are very sensitive to the wrist view.** In sim, a wrist camera seeing the back of the
  gripper made GR00T raise the arm straight up; one beside the jaws (tips entering the image bottom,
  as in the datasets) made it reach the cube's area. Match the wrist camera's mount to the training
  data before judging a policy.
- **Gated dependencies hide behind the checkpoint.** The GR00T processor loads its tokenizer from
  `nvidia/Cosmos-Reason2-2B` (gated), and with the hub offline transformers still queries it for a
  Mistral check unless upstream's `GROOT_PATCH_MISTRAL=1` is set. Download everything at build time;
  serve offline.
- **Pick a community checkpoint by its loadability, not its data size.** The 1,209-dataset GR00T
  checkpoint needs an unpublished LeRobot fork; the 39-dataset one loads with upstream Isaac-GR00T.
- **Inference cost follows sequential passes.** GR00T (one VLM pass plus 4 flow steps, ~0.11 s) vs
  G0.5 (36 autoregressive action tokens plus 10 flow steps) at similar parameter counts.

## 2026-12-06: profile G0.5 before optimizing; upstream's torch.compile did nothing

G0.5 inference was ~2 s per chunk on an A100. Two guesses (a token decoder we thought was redundant,
a Python n-gram ban) were wrong; one profile showed ~85,000 kernel launches per chunk with only
~430 ms of GPU work. Upstream compiles the policy object, but inference calls `predict_action`,
which bypasses the compiled `forward`. Compiling the per-step modules made it slower (graph breaks
around fla's Triton kernels). Capturing each decode and flow-matching step as a CUDA graph over a
fixed-size cache cut a chunk to ~0.43 s with identical tokens.

- Profile (`smoke.py --profile`) before patching. Check that a compile wrapper is actually on the
  call path. Launch-bound models want CUDA graphs; graphs need fixed shapes, not traceable code.
- Timings vary up to ~60% between Modal containers: A/B within one container.
- Upstream's runtime overrides config (BAR was off despite `block_wise_autoregressive: true`):
  verify which code path runs (counters in the response) before optimizing it.

## 2026-12-04: an incomplete calibration sweep put shoulder_pan's zero ~4° off

G0.5 runs on the SO-101 consistently put the gripper slightly right of the target. Pointed straight forward
by hand (torque off), shoulder_pan read -3.96° in the policy's coordinates instead of 0. Our calibration
places pan's zero at the midpoint of the swept range, and LeRobot-style policies use the same convention.
The anticlockwise end of the original sweep was stopped early: forward sits ~123° from the clockwise end
of the recorded range but only ~115° from the anticlockwise end. Half of that ~8° shortfall moved the
zero clockwise. The policy mapping was marked verified because its formulas matched upstream's. Nobody
checked a physical reference pose, although the rig notes listed that check as outstanding.

- Midpoint zeros are only as good as the sweep. Drive each joint firmly into both stops. For joints
  with a natural reference, such as pan pointing straight forward, check the zero against that pose.
- Matching transform formulas does not verify a mapping; a reference-pose reading does.
- Workaround in place: a +3.96° pan offset in the rig's G0.5 mapping only. robotd's calibration
  (`sim_center`) still has the error, so robotview and the sim show pan ~4° off. The clean fix is to
  sweep pan again and recompute `sim_center`. That writes servo EEPROM, so it waits for the user.
  After it, set the G0.5 pan offset back to 0 to avoid double-correcting.

## 2026-12-04: G0.5 zero-shot on the SO-101 still misses its targets

Zero-shot G0.5 (`g05-so101`, Modal inference) reaches toward the object but misses it, usually to the
right. It grasped successfully once. Findings so far:

- **Pan zero** was ~4° off (entry above). Fixing it helped only a little.
- **Wrist roll looked suspect but isn't the cause.** In policy degrees our grasping orientation reads
  about -94°, against a training mean of -12°. Public LeRobot pick-and-place datasets show stock SO-100/101
  arms grasping the way ours does (pointing down, jaws closing horizontally). Yet their raw roll readings
  at grasp differ by ~140° between two datasets. The checkpoint's per-joint state spread is also very
  wide (std 53° on shoulder_lift, 68° on roll). The training data mixes calibration conventions, so a
  mismatch in absolute joint values is weak evidence. Compare physical poses in images, not numbers.
- **The scene camera didn't show the robot.** It looked straight down at the objects. Every stock
  exterior view shows the whole arm beside the objects, so the policy could not see the gripper relative
  to the target. The camera has been moved to a front view similar to the stock SO-101 dataset. The
  view is still cluttered and the arm fills only part of the frame. Lowering the camera toward the
  stock dataset's height helped a little.
- **Chunk length.** Latency (~2.5 s warm inference) forced stop-start execution, which played all 32
  predicted actions open-loop. Upstream's SO-101 integration predicts 32 and executes 16.
  `actions_per_chunk` now caps playback (16 on this rig) before observing again.
- Not yet tried: a plainer background and tighter scene-camera framing, the pan offset reset to 0 now
  that the camera sees the arm, fewer actions per chunk (8), and reducing latency enough for
  continuous replanning.
- Tooling: `latency.read_recording` fails on a recording robotlog is still writing
  (`RecordLengthLimitExceeded` on the open chunk), although it is meant to support live reads.

## 2026-12-04: preserve installed extras when rebuilding Python robot bindings

`uv sync --extra robot` rebuilt the bindings but removed `msgpack`, which was installed for G0.5.
Sync reconciles the environment against the selected extras. Restoring `--extra g05` brought it
back. In a shared development environment, use `uv sync --extra robot --inexact` when rebuilding
bindings, or explicitly retain all active extras; use `uv run --no-sync` for subsequent tests.

## 2026-12-03: account for Modal's message limit and per-action network round trips

G0.5 loaded correctly but sending three raw 640×480 RGB slots closed the socket:
the observation exceeds Modal's 2 MiB WebSocket message limit. WebSocket deflate
isn't supported by Modal. A negotiated application-level zlib envelope preserves
the original image bytes and fits our two-camera-plus-blank configuration. Test
with random physical-camera pixels as well as blank smoke-test images.

The upstream server caches a chunk but returns one action per request. Collecting
all 32 actions remotely took ~4.5 s despite warmed server recompute of ~1.67 s.
Measure model time separately from transport, and fetch whole chunks in one
exchange before pursuing networked robot execution. Even eliminating those
round trips does not meet our existing 450–500 ms observation-age limits.

## 2026-12-03: G0.5's full environment includes native simulation dependencies

Building the upstream frozen lockfile for inference failed on `egl-probe`,
pulled in by `robomimic`, because CMake was absent. The Modal image needs CMake
and EGL development headers even though the server runs no simulator. Keep the
upstream Python 3.10 environment isolated from our Python 3.11+ code and check
`scripts/serve_policy.py --help` during the image build before allocating a GPU.

## 2026-12-03: distinguish slow viewing from stalled camera capture

Both camera panels appeared delayed during SO-101 bring-up. There were two
separate issues:

- **Unoptimized capture/viewing:** debug robotd delivered about 9.2 FPS per camera;
  release delivered about 30 FPS. Debug robotview used ~90% of one CPU core;
  release used ~13%. BRIO frames reached an independent topic subscriber with
  median receipt-to-read age 3.7 ms and p95 6.6 ms while the display was reported
  delayed, so there was no large queue between driver publication and that reader.
- **Wrist capture stalled:** Innomaker remained enumerated but stopped publishing.
  A process sample showed its thread blocked waiting on the AVFoundation/nokhwa
  frame channel. The viewer kept showing the last image. Restarting capture
  initially recovered it only briefly; USB reconnect plus a fresh capture session
  recovered it again, and the user then confirmed both views were responsive.
  The underlying stall cause is still unknown. A blocked read also prevented
  graceful shutdown of the camera-only runtime.

Use release builds for live video. Robotview now explicitly follows the newest
`robot_time` data instead of depending on an unspecified/saved playback state.
We also reopened a fresh Rerun session. These viewer changes were combined, so
we did not isolate playback mode versus CPU cost as the cause of the perceived
lag. Rerun's growing history buffer is not by itself evidence of a delayed render
queue. Receipt timestamps exclude exposure/USB delay and screen presentation.

Check frame sequence progress and topic age independently of the viewer, then
verify visible responsiveness and sustained delivery. A detected camera, a
successful open, or a single displayed image does not prove a live stream.

Required stream failures were previously only logged by their worker threads,
allowing robotd to run without devices selected in `[robotd].devices`. Startup
now requires a first published sample from each stream; the supervisor monitors
errors, thread exits and sample freshness. Bound stream shutdown waits because
setting a stop flag cannot interrupt a backend blocked inside capture.

## 2026-12-03: UVC format negotiation must account for the host backend

The BRIO 301 and Innomaker U20CAM were discoverable on macOS but neither opened
with a forced MJPEG request. AVFoundation exposed YUYV instead. Try the RGB
decoder's supported codecs when opening. Do not use nokhwa 0.10.11's
`compatible_camera_formats()` on this backend to choose a mode: its
`compatible_list_by_resolution` filters with `!= fourcc`, excluding the requested
codec and yielding an empty list when only one codec is advertised. Both cameras
opened at 640x480/30 with direct YUYV negotiation. A successful device enumeration
alone does not establish that capture works; verify frames through the topics.

## 2026-12-03: policy adapters consume the rig setup

The first G0.5 adapter put camera roles, coordinate mapping and copied robot limits
in `elbows_learn/configs`, requiring a separate `--config`. This split one rig's
configuration across modules and allowed limits to diverge. Keep rig-specific
policy settings in `hardware/setups/<rig>/setup.toml`, load with `--setup`, and
reuse robotd's limits. Distinguish a tested local adapter from an operational GPU
policy server when reporting readiness.

## 2026-12-02: iceoryx2 samples die with their publisher

A test published from a short-lived thread and then read on another: the reader was woken but found nothing.
iceoryx2 keeps samples in the publisher's shared-memory segment, so when the publisher drops, its subscribers
lose what they hadn't read. Keep a publisher alive until its readers are done; in tests, hold it open until the
reader finishes.

## 2026-12-01: plain `uv sync` removes extras, and `uv run` syncs

`uv sync` (and `uv run` without `--no-sync`) makes the environment match exactly what is asked for, so it
uninstalls the `robot` extra's bindings, and a later `uv run --extra robot` rebuilds them. Twice the bindings
vanished between runs, and once a policy launch sat building Rust before starting the robot unexpectedly. On a
robot: `uv sync --extra robot` once after code changes, then `uv run --no-sync ...`; elbows-so101-pose (and elbows-g05 --execute) also ask for
Enter before moving.

## 2026-12-01: verify a system-ID model against the failure before training on it

Adding the servo's spec-sheet limits (speed, acceleration, torque) to the sim did not reproduce the arm's
oscillation; a response fitted to recorded command vs measured did. Check a model reproduces the hardware failure
with the old policy, joint by joint (the shared fit made the gripper and elbow wrong), before spending a training
run on it. Fit with least squares and hold out a run; adding effects that don't improve held-out error (gravity on
the joint's own angle, friction, deadband here) isn't worth it.

## 2026-12-01: rate limits after the policy turn a position policy into an integrator (sim-to-real)

**What happened.** The first SO-101 run of `so101_pose_ppo` (PPO, 50 Hz position targets, trained in MuJoCo)
oscillated about ±10° at ~1.2 Hz on shoulder_lift, wrist_flex and wrist_roll and never settled; the same run in
the sim preview converged. In an earlier run wrist_roll lagged its command by 15.5° and tripped robotd's
tracking-error fault.

**What the recording showed** (robotd state at 100 Hz: q_cmd, q_meas, qd_meas):
- The servos tracked their commands on average (command − measured mean < 1°) but lagged up to ~16° in
  each swing. No steady offset; joints the deadband held sat within 0.5° of goal.
- The commands themselves swung as widely as the arm, moving at the 1 rad/s speed cap 65% of the time, plus
  ~15 small reversals per second (the policy's chatter).

**Why.** The policy learned to aim its targets past the goal (bang-bang-like; ±15° step-to-step chatter even
in sim), which works when targets are applied directly. On the robot the targets are clipped every step: the
deploy runner keeps them within `--max-step` of q_cmd and robotd caps commanded speed at 1 rad/s (the servos also
cap speed and acceleration). With the target almost always beyond the clip, the command just slews at a fixed
rate toward the policy's side of the goal: an integrator of sign(target − command). An integrator plus loop lag
(the servo trailing the command, accel-capped at 50 ≈ 7.7 rad/s²; the policy reversing only after the measured
arm passes the goal) is a limit cycle: amplitude ≈ slew rate × lag, period ≈ 4 × amplitude / slew rate
(±10° at 57°/s ≈ 0.7–0.9 s).

**The missing piece, from system identification** (same recording, nonlinear least squares of robotd's q_cmd →
q_meas): the servos as configured (P gain 16, Torque_Limit 600, Acceleration 50) respond like an underdamped
second-order system, natural frequency 6.73 rad/s (1.07 Hz), damping ratio 0.43, with no dead time (RMSE 1.1°
vs 7.0° for "measured = command"). The sim servo was far stiffer. Speed and acceleration caps alone in the sim did
NOT reproduce the oscillation; adding the fitted response did (1.14 Hz in sim vs 1.1–1.3 Hz on the arm). So the
policy's slew-limited bang-bang command was exciting the servos' ~1 Hz resonance.

**Closing the loop (2026-12-01, later).** Fed the recorded command, the fitted servo model reproduced the arm's
shoulder oscillation; in closed loop the sim did not. Emulating robotd's command path in sim (100 Hz, plans anchored
at the observed state, interpolated, speed-capped) showed plan interpolation adds almost nothing, while ~20 ms of
state latency plus the servo's lagging velocity reading reproduce the arm's ~1.2 Hz swing. Measured since:
elbows-deploy's own timer added 0-10 ms of state age (now event-driven: ~1 ms); robotd applies a plan at its next
cycle (~9 ms at 100 Hz); the STS3215 speed register lags 20 ms vs 10 ms for a 40 Hz-filtered position difference.
Model the remaining latency in training.
Result: with those two fixes alone (no retraining) the policy stopped oscillating on the arm. Latency and
observation lag in the deploy loop matter as much as the actuator model; measure them (record with robotlog, then `elbows-learn latency`).

**What to do.**
- Anything between the policy and the actuators on the robot (rate limits, step limits, servo speed and
  acceleration caps, latency) must be in the sim during training, or the policy learns a strategy that only works
  without them. Model the deploy chain in the sim, not just the actuator.
- Fit the actuator response from a recording (least squares, no grid search) and check the sim reproduces the
  hardware behaviour with the old policy before retraining: a model that can't reproduce the failure won't fix it.
  The response stage is behavioural (stiff actuator underneath): fine for free motion, wrong for contact.
- Check a policy's step-to-step target change in sim before hardware: large chatter means it relies on targets
  being applied exactly.
- Record q_cmd and q_meas for every hardware run: "does the command oscillate, or only the measurement?"
  separates policy/loop problems from servo problems in one look.

- For bounded runtime data such as policy predictions, use the existing fixed-layout topic
  contract with capacity/count fields. Do not add domain-specific methods to Node or a new
  variable-length transport before checking whether the existing compiled bounds fit.

## 2026-12-04: rebuild runtime processes after topic-capacity changes

Updated Python bindings could not open `state` from an older release robotd:
`DoesNotSupportRequestedMinBufferSize`, even with `max_buffer=1`. The shared-memory
service capacity is part of the topic contract. Rebuild robotd and robotview and
stop old subscribers before restarting so the service can be recreated with the
new capacity. After restarting matching release builds, six live motor readings
were available with robotd disabled and plan sequence zero.

## 2026-12-04: allow Modal cold starts in the hardware policy client

The G0.5 smoke client allowed 600 seconds but the robot policy used PolicyClient's
30-second default, timing out during the WebSocket handshake while Modal loaded
the model. The policy now exposes `--server-timeout` (600 seconds by default) for
connection and responses, including first-inference compilation. This is a
transport timeout, not permission to execute stale predictions; observation-age
and robotd plan limits remain unchanged.

## 2026-12-04: G0.5 SO-101 mapping is not uniformly radians-to-degrees

The pinned upstream client applies an affine conversion to LeRobot observations,
not URDF joint angles. LeRobot 0.5.1 and 0.7.0 use range-midpoint arm zeros and
360/4095 degrees per tick; our runtime uses calibrated sim_center and 2*pi/4096.
The gripper stays RANGE_0_100 even with use_degrees=True. Compose both transforms
with rig calibration; do not copy the client's offsets straight onto robotd radians.
The upstream environment's 0.5.2 pin was unavailable, so these inspected versions
support a candidate mapping, not a claim of exact dependency-version verification.
Physical reference-pose and gripper-endpoint checks still matter. Rig derivation
and candidate coefficients are in hardware/setups/so101/notes.md.

## 2026-12-04: finish inference warm-up before asking to execute

A connected WebSocket is not a warmed policy. The previous execution prompt came
before first-inference compilation; confirming could lead to a long silent wait,
stale retries, and then unexpected delayed movement. Execution now performs two
no-motion inferences before confirmation, discards both outputs, checks the second
against the prediction-age budget, and resets server history. Progress is printed
during connection/warm-up. After confirmation, observations and Hold are checked
again. A late execution request aborts instead of retrying automatically. Tests
cover warm-up failure/cancellation, no publisher before confirmation, and no retry
following a missed execution deadline. No further hardware attempt was made for
this change.

## 2026-12-04: Hold at plan end does not mean the mechanism has settled

After G0.5 chunk 4, MCAP showed the gripper 4.08 degrees behind its target at
plan end, then moving another 3.6 degrees over roughly 0.3 seconds. The next
inference started immediately and tripped the two-degree stationary guard.
Stop-start now waits settle_seconds (default 0.5) after plan end and requires
state and camera samples from after the pause. The existing movement guard is
unchanged. A hardware-free two-chunk test checks post-settle observation stamps.

## 2026-12-07: sanitize credentials before an HTTP access check

A trailing newline in a Doppler credential caused the HTTP library's invalid-header exception to include the raw authorization value. Strip the credential before constructing the header and report only the response status or exception type. A readable SO-101 FLUX policy does not establish access to its separately gated base encoders. Check the two pinned weight files independently.

## 2026-12-08: check release binaries when launching from a checkout

A prebuilt release robotd rejected the SO-101 setup's `[robotd.collision]` after the schema changed.
The launch recipe now lets Cargo check all three binaries on startup. The device-free example alone
cannot catch this mismatch because it omits the collision section.

## 2026-12-09: sample movement explicitly when evaluating a short forecast

Four equally spaced forecast checks per held-out LEGO episode gave 16 samples, all below the
arm-motion threshold fitted on the training data. Check motion coverage when interpreting
uniformly spaced samples, and report a separately labeled motion-stratified diagnostic.
For Modal GPU runs, leave the `nonpreemptible` option unset. The service rejected it before
the first H100 pilot could start.

## 2026-12-09: shoulder-lift backlash affects SO-101 fingertip height

During a FLUX run, the operator observed the gripper touching the table at a pose where rigid
forward kinematics from the measured joint angles predicted about 13 mm of clearance. Lifting
the arm by hand produced noticeable movement at shoulder lift before the operator could feel the
servo turn. The operator attributed most of the play to servo backlash, with a smaller contribution
from link flex. The later camera and encoder sample was taken after the arm had moved.

At long reach, a small amount of shoulder play can produce a large vertical error at the fingertips.
When comparing a rollout with hardware, capture the image and encoder pose together under the same
load. Treat the 13 mm as an observation at that pose. Backlash angle and contact force were not measured.

## 2026-12-09: frozen FLUX frame encoding

The pinned FLUX `load_video_vae` returns an inference wrapper. Calling PyTorch's `.eval()` on it
raises `AttributeError`. Call its `encode_frame` method directly under inference mode. For overlapping
observation windows, cache one independently encoded spatial map per source frame.

## 2026-12-09: check joint units when deploying a head trained on FLUX features

The LEGO head inherits the demonstration dataset's command coordinates. The five measured arm
joints had different minimum increments (0.049–0.088 native units) and the recorded elbow
command reached exactly 100. For this evaluation we used each motor's calibrated range to
convert radians to normalized LeRobot units. The pretrained FLUX node's degree scales would
assign different values to the same pose. A numerical round trip tests the conversion arithmetic.
Physical alignment across two separately calibrated arms is a separate source of uncertainty.

## 2026-12-09: SO-101 LEGO grasp in simulation

The SO-101 tool reference lies on the fixed jaw. A waypoint at the brick center can look accurate while the brick slips on lift. For the axis-aligned 16 mm-wide brick in the LEGO evaluation, a lateral tool offset of 11 mm and a 22° angled approach allowed the two jaws to carry it. Check which bodies contact the brick at release and after the arm withdraws. A brick can clear the table and still land outside the basket.

## 2026-12-10: test feedback in a command-conditioned imitation head

For a head that predicts offsets from its previous target, score a one-second replay with the head's own targets fed back into the history. Keep the recorded camera frames and measured joints aligned, and compare with accumulating the same head's outputs while supplying demonstrator command history. A stationary segment makes drift immediately visible. Then allow the simulated arm to respond to the commands and check the physical outcome.

## 2026-12-10: verify contact before labeling a real-to-sim pickup

The minimum pinch height during a recorded jaw closure gives a candidate block position. The SO-100 recording mapped through our SO-101 calibration put that center about 25 mm above the expected resting height. Fit the shared work-surface offset on training recordings, then replay the motion with a free block. For converted action supervision, save the commands actually issued in simulation and require sustained airborne contact with the two jaws. Preserve source-episode splits even when a clip starts shortly before the grasp.

Score the first loss of jaw contact against the intended release, then replay until the arm withdraws and the brick settles. A brick can slip from closed jaws and bounce into the tray. In the 12 mm brick study, six converted clips ended in the tray that way or otherwise failed the controlled-release check. Keep the full ending in demonstration videos.

## 2026-12-10: LeRobot 0.7.0 training flags for Modal runs

`lerobot-train` in 0.7.0 needs the `training` extra (`accelerate`) as well as the policy extra, and it rejects
the older `--eval_freq` and `--wandb.*` flags: logging moved to `--trackio.*` (off by default) and environment
evaluation to `--env_eval_freq`. Both failures happen only after a GPU container starts, so fill weights and
datasets on CPU functions first and run training with `HF_HUB_OFFLINE=1`.

## 2026-12-10 — Record policy videos in the scored simulation runtime

For SO-101 validation scene 602010020, the same checkpoint and expert approach produced an established lift at tick 201 and jaw release at tick 215 on both Modal and the Mac. Only the Modal run passed the final settling check. Rendering, numerical inference and simulation can differ across runtimes. Capture the video in the scored runtime and verify the contact and settling outcome on that recording before labeling it a successful placement.

In a second Modal evaluation at 30 Hz, the original policy changed from three to four placements on the same 20 validation seeds. Scene 602030059 lifted one tick earlier and passed the placement check on the repeat. For small paired comparisons, run every checkpoint for a given scene on the same worker and capture video as part of the scored rollout. Count gains and losses on individual scenes alongside the totals.

For SO-101 placements, a settled brick, a controlled release, and physically plausible contact answer different questions. Report the first two outcomes separately when they disagree. To check apparent penetration in a replay, transform the brick corners and jaw mesh vertices using the recorded poses and compare their heights to the simulated table plane. One expert placement put a corner of the 12 mm brick 5.18 mm below the tabletop.

## 2026-12-17 — Check the rendering near plane on SO-101 wrist views

The LEGO pickup scene's 3.736 m MuJoCo model extent turns the default visual near-plane setting of 0.01 into 37.4 mm. At that distance the wrist view slices through both jaw bases. Rendering the identical recorded pose with the wrist near plane at 2 mm (`model.vis.map.znear = 0.002 / model.stat.extent` during that render) restores the surfaces. The physical wrist image in `hardware/outputs/camera-check/wrist_camera.png` shows black ribbed jaws and pads. It has no synchronized joint pose for calibrating the virtual mount. The real, original simulated and corrected views are together in `runs/so101-dagger-v1/grip-audit/videos/physical-vs-sim-wrist.png`.

## 2026-12-18 — Replaying demonstrations after a gripper change

Keep the complete issued command stream, the initial scene and the expert takeover tick when archiving a DAgger correction. The stock-jaw dataset kept 96 sampled windows per correction. Recovering the intervening motion for the soft-fin replay required the original checkpoint and expert revision. Comparing the reconstructed commands and measured joints at the archived windows distinguishes a replay from a newly generated correction. Render both views before applying each command and rescore the complete placement under the new contact geometry.

## 2026-12-18 — Test whether a grasp policy uses fresh vision

In the paired SO-101 scene, the reset mask and current joints alone predicted horizontal grasp correction with 1.8 mm median error on held-out static layouts. To measure visual reactivity, keep the initial mask and joint readings identical and change the brick pose between images. Compare the change in predicted correction to the imposed displacement and rotation, then execute the policy and score lift. This isolates an ability that static pose accuracy can conceal.

## 2026-12-18 — Modal entrypoint paths on workers

Modal imported the ACT launcher as `/root/act_modal.py`. Walking three parents from that file raised `IndexError` during worker startup, before the first optimizer step. Resolve the checkout from `__file__` on the client and use the image’s mounted scripts directory on the worker.

## 2026-12-18 — Camera calibration on the desk Mac

The SO-101 URDFs put the pan axis at x = 38.8353 mm in the base frame. Treating the pivot as the
base origin shifts every recovered table point by almost 4 cm while leaving the reprojection fit
unchanged. Use one explicit measurement reference for the screen, table and independent checks.

On the desk Mac, importing Tk succeeded but creating the first window failed because uv's Python
searched the venv for init.tcl. Its Tcl and Tk scripts are under sys.base_prefix/lib. Exercise the
actual preview window when testing the capture path.
- Anything the training CLI imports (recipes, wrappers and what they import) must not import MuJoCo at module level:
  on Modal's Linux CUDA image, MuJoCo loaded before Triton segfaults the Warp run at its first optimizer. The registry
  loads Triton first only if MuJoCo isn't loaded yet. `perception/camera.py` imports it inside `from_mujoco`.
- An observation that is constant in training (the tracker's zero vertical velocity) gets a normaliser variance of
  ~0, so at eval any nonzero value is scaled by ~1e4 and saturates: catch-roll v10 dropped from 83% to 30% on exact
  state for this alone. Before blaming a distribution shift, check the normaliser's variance for the inputs that differ.

## 2026-12-19 — PPO on much faster simulated actuators

Swapping the SO-101's servos for an ideal actuator (no setpoint limit or response stage, 20 rad/s) made the same
PPO learn nothing. Normalised actions are absolute targets with 0 at mid-range, so the untrained policy swung the arm
through the object on the first step. Gaussian action noise also kept the stiff arm moving at 4-18 rad/s, so no
episode met a stillness objective (< 0.2 rad/s). The stock servos' speed limit and response had been filtering both.
When an actuator gets faster, start the actor at the rest pose and filter or correlate exploration. Also, the
SO-101 URDF's effort limit (10 N m) silently caps joint torque in MuJoCo whatever the actuator file says.

## 2026-12-24 — Score the whole carry after a diversion

On the first unified carry policy, all five unsafe early straight stops lost support near final
placement, roughly nine seconds after the cylinder contact. Log the first unsupported physics
step and test the full delivery. Selecting on just five straight starts also missed frequent
unsafe releases on diagonal starts. Include those in the safety checks during training.

## 2026-12-29 — Check every world before a composed PPO update

The first SO-101 composition run from reset stopped with a non-finite PPO loss at
update 32 of 36. The run did not record enough information to identify the cause.
Warp also warned about its EPA horizon in a separate run that completed. A solver
warning alone cannot establish whether the training data is usable.

Check the substep motion, rollout telemetry, observations, samples, log probabilities
and values for each world. Exclude a corrupt world from both actor and critic updates,
report the count and retain the loss and gradient checks. Save the policy after each
cycle. For local Warp tests pin both MuJoCo and MuJoCo Warp to the same release as
the Modal image. Pairing Warp 4.0.1 with a different MuJoCo model layout failed in
model upload before the first physics step.
