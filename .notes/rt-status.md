# elbows_rt: status and open questions

From docs/middleware.md and docs/realtime-control.md, 2026-12-01.

## Status

Built in `elbows_rt/` and tested on macOS (no RT scheduling there), not yet on the robot:

- `rt-ipc`: typed topics over iceoryx2 (fan-out, history, drop-oldest, single publisher; tested).
- `rt-core`: messages and topic declarations, `ClockTrigger`, RT thread setup, cycle stats, plan
  validation and sampling.
- `rt-net`: generic Zenoh pub/sub, service server (one owner per service) and client, node
  presence, codecs (raw with layout versions, JSON).
- `rt-node`: `Node` over both, local and remote (tested both ways). Big messages (camera frames)
  are written and read in place in shared memory (`publish_with`, `latest_with`).
- `rt-devices`: setup files, serial-port discovery, calibration files (`<device>_calib.toml`), the
  device traits, and drivers chosen by each table's `driver`: `feetech` (cyclic; configures the
  servos and reads calibrated angles, read-only so far) and `uvc` (stream; webcams publishing RGB
  frames on `camera/<device>`, local only).
- `robotd`: supervisor (services incl. `describe`, node presence, bridge, stall detection,
  signals) plus the RT loop with modes, following plans; `[robotd] devices` runs motor buses in the
  loop and cameras on threads of their own. Read-only devices make it observe only (`enable`
  refused). `plan_demo` (an `rt-node` example) stands in for a policy, locally or remotely
  (`--remote`). `robotctl` sends commands; `robotview` shows the robot, joints and cameras in Rerun.
- Not tested on hardware yet: the Feetech driver and the webcam driver (unit-tested against a
  simulated servo bus; camera listing checked on macOS).
- Tested end to end: starts disabled and refuses plans; `enable` → Hold, then Running on plans;
  `hold`/`stop`; a remote policy over Zenoh drives it through the bridge and shows as a node; a
  local policy is refused while the remote one holds `plan`; killing the remote policy → Hold, the
  node disappears, `plan` is released; an unreachable robot gives a clear error.
- End to end at 500 Hz on a laptop: plans followed with none rejected; Hold when the policy is
  killed; a replacement policy takes over; a second `robotd` is refused. Wake-up latency p99
  < 0.5 ms, max ~2 ms, without RT scheduling.

2026-12-01: the Feetech driver commands positions (goal = present before torque on; goals clamped
to the calibrated range; torque off when commanding stops). robotd's `[robotd.safety]`: speed limit
on the commanded target, 0.4 s hold check at enable (plans refused meanwhile, PlanError::Settling),
tracking-error fault (hold, then torque off). Unit-tested against the fake bus only; NOT yet run on
the arm. Feetech `configure` key removed: start writes RAM settings (torque_limit 600, max_speed
1000 on the rig) and only checks EEPROM ones; `robotctl devices configure` writes those. First run on
the arm: run that once if robotd refuses (EEPROM differs), then power-cycle.
`setup::tests::each_setup_is_its_own_file` is flaky (~1 in 4 runs), pre-existing.

2026-12-01: robotd state estimator (estimator.rs): device velocity if measured (feetech Present_Speed,
verified 2026-12-01 by hand-moving the arm: reported/differentiated gain 0.99, corr 0.99 on all joints, ~20 ms lag, 0.006 rad/s noise at rest), else differentiated + 20 Hz low-pass.
JointState/3 adds qd_meas: rebuild every consumer (robotview, rt-py via `uv sync --extra robot`).

2026-12-01: FIRST HARDWARE RUN of a learned policy: so101_pose_ppo (cone goals) via elbows-deploy on the
SO-101, goal 0 -45 20 40 0 10, 2 deg per-joint deadband, 1 rad/s. Servo EEPROM P gain set to 16.
Fixes found on the way: read-timeout tolerance (3 in a row), plan limits allow returning from beyond them,
rejection reasons logged, deploy asks before moving.

2026-12-01 later: so101_pose_ppo retrained on the fitted servo model (actuators_robotd.toml; run
so101_pose_ppo-fitted-s0) holds the goal on the arm: settles in ~3.2 s, all joints within 0.4 deg and perfectly still
after (2 deg deadband). Arrival still rings (shoulder_lift ~±7 deg, ~1.2 Hz, 3 swings), as the sim predicts.
Action-rate penalty alone (0.5, 2) made policies stop short and dither: the observation lacks the previous action.

2026-12-01 night: with the event-driven deploy loop (measured 10.0 ms median / 12.2 ms max from measurement to
command, all 500 plans applied) and robotd differentiating positions for velocity (device_velocity = false, 40 Hz),
the penalty-2 / previous-action policy (so101_pose_ppo-fitted-prev-rate2-s0) did not visibly oscillate on the arm
and held the goal. Not recorded (no q_cmd/q_meas trace): confirm with a recorded run.

## Next steps (as of 2026-12-01)

Policies on the SO-101:
- **Does a policy without the action-change penalty now work?** The fitted no-penalty policy
  (so101_pose_ppo-fitted-s0) rang on arrival (run 3) under the old loop; rerun it, recorded, with the
  event-driven runner and position-differentiated velocity.
- **Attribute the fix:** A/B from the folded pose, recorded: new runner + device velocity, and old runner +
  differentiated velocity. Tells us whether loop latency or velocity lag mattered more.
- **Model the measured loop in training:** a 10 ms old state and 40 Hz-filtered differentiated velocity in the
  so101_pose sim (the "LatencyModel" below), so policies are trained for the loop they run in.
- **Precision:** the penalty-2 policy stops a few degrees short (shoulder in sim, gripper before the per-joint
  fit); the 2 deg deadband hides it. Try penalty 0.5 with the previous action observed and the latency model.
- **Recorder as a tool:** `robotctl record` or a Python command (state with q_cmd, q_meas, qd_meas, plan_seq at
  robotd's rate); every hardware run so far needed the scratch script.
- **Servo model:** a proper gravity term (k * MuJoCo gravity torque on the full pose) needs recordings at varied
  poses; contact tasks need compliance (soft actuator gains), not the behavioural response stage; mjx doesn't
  support setpoint profiles/responses yet.
- **robotd at 200 Hz:** halves the ~9 ms wait for robotd's next cycle; test the bus timing first.
- **READMEs/AGENTS.md:** still describe old commands (elbows-learn deploy); waiting on the user's OK to update for
  elbows-so101-pose, deploy-sim, `uv sync --extra robot`, `uv run --no-sync`.

Runtime: plan blending, the systemd watchdog, the device trigger.

## Open questions

- **Servo-side timeout.** Confirm whether the STS3215 firmware has any communication timeout.
- **Own MCU board** between the PC and the servo bus: when, and which host link (CAN, Ethernet,
  USB).
- **First target board** (Jetson Orin vs a Pi-class board), which sets the kernel and toolchain
  setup.
- **Control mode** for Feetech: position-only to start, or current/torque where the servo supports it.
- **Bring-up order:** whether we build the RT loop against the sim device before the Feetech driver.

## First prototype

Before this decision, `rt-ipc` was a hand-written latest-value triple buffer and SPSC ring in shared
memory, one writer and one reader each. It was replaced before being committed, because it had no
fan-out, discovery or dead-process cleanup.

## Next step: model this in simulation

LIBERO-style evaluation hides latency, because the simulator pauses while the policy thinks. Three
additions to `elbows_sim` would expose it before any hardware is involved:

- `Plan`: the timed action chunk above.
- `ChunkController`: samples the active plan at the current sim time, blends, applies limits, and
  holds position when the plan expires. It sits between `Policy` and `Sim`.
- `LatencyModel`: fixed or random delay between an observation and when its plan arrives, with the
  simulator running in real time while the policy computes.

Then measure π0.5 on LIBERO at 0, 50, 150 and 300 ms of delay, with and without blending.

## Not yet (removed from docs/middleware.md)

- Feeding the systemd watchdog only while the RT heartbeat advances.
- Tested: `robotd` restarting under a running policy.
- Access control (TLS, ACLs) for endpoints exposed beyond localhost; Python clients.

## so101 servos (2026-12-01)

- EEPROM P gain is the factory 32 (driver default 16): the rig's setup says p_gain = 32 until we decide.
- Writing Acceleration 254 reads back 50 on shoulder_lift: capped by the servo (likely Maximum_Acceleration, EEPROM 85, as LeRobot's table has). Rig set to acceleration = 50.
