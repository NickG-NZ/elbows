# Lessons learned

Things we learned the hard way. Newest first. Each: what happened, why, and what to do about it.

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
