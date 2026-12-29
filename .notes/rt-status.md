# elbows_rt: status and open questions

Updated 2026-12-08. Design: docs/middleware.md, docs/realtime-control.md, docs/logging.md.

## Status

Built in `elbows_rt/`, tested on macOS (no RT scheduling there), and running the SO-101 on the
desk Mac since 2026-12-01:

- `rt-ipc`: typed topics over iceoryx2 (fan-out, history, drop-oldest, single publisher).
- `rt-core`: messages and topic declarations, `ClockTrigger`, RT thread setup, cycle stats, plan
  validation and sampling. A `Plan` carries the commanded waypoints and, optionally, a separate
  desired-state trajectory (`has_reference`, `q_ref`: commands lead it by the servo feedforward).
  `JointState` carries `q_cmd`, `q_ref`, `q_meas`, `qd_meas`. Also a `policy_prediction` topic.
- `rt-net`: generic Zenoh pub/sub, services (one owner each) and clients, node presence, codecs.
- `rt-node`: `Node` over both, local and remote. Big messages (camera frames) are written and read
  in place in shared memory. `rt-py`: Python bindings for it (`elbows_rt`, `uv sync --extra robot`).
- `rt-devices`: setup files, serial-port discovery, calibration files, device traits, drivers by
  `driver`: `feetech` (position mode: goal = present before torque on, one SYNC WRITE of goals and
  one SYNC READ of position and speed per cycle, goals clamped inside the calibrated range, torque
  off when commanding stops; writes RAM settings at start, only checks EEPROM ones) and `uvc`
  (webcams on their own threads, `camera/<device>`; local only, not bridged);
  `ldrobot` (STL-19P lidar, `scan/<device>`, one message per turn; local only, no
  Python subscriber yet; robotlog records it when `[robotlog] lidars` names it). `hardware/setups/lidar` runs the lidar alone (`joints = []`).
- `rt-collision`: capsule shapes per link placed by URDF kinematics, a bounding capsule per link,
  and the `Guard` robotd uses. No allocation after startup.
- `robotd`: supervisor (services incl. `describe`, node presence, bridge, stall detection,
  signals) and the RT loop: modes, plan following, state estimator, safety checks (below).
  Read-only devices make it observe only. `robotctl` (status, enable, hold, stop, device tools),
  `robotview` (Rerun: robot, joints, cameras as JPEG), `robotlog` (MCAP recorder: state, plans,
  status, diagnostics). `uv run robot-launch --setup hardware/setups/so101` starts robotd, then
  robotlog and robotview, and stops all three together.

Safety in robotd (`[robotd.safety]`, `[robotd.collision]`):
- Plans: joint limits (a joint outside them may only come back), max jump from the current target,
  observation age, and collisions between links and with the desk (from 2026-12-08: pairs keep
  5 mm apart, or no closer than at enable less 2 mm; plans breaking it are refused).
- Every cycle: speed limit on the commanded target; collision check on it (the robot stops short
  and holds, no fault); 0.4 s hold check at enable; tracking error (10° for 0.3 s on the rig:
  Fault, hold; still lagging: torque off). `stop` works during a fault; clearing it needs a restart.
- The collision check hasn't run on the arm yet.

The rig (`hardware/setups/so101/setup.toml`): 200 Hz (the default; measured: robotlog's state is 5.0 ms
apart with the cycle counter +1 each, 2026-12-07 and -08; lessons.md's 2026-12-01 runs were at 100 Hz),
command speed limit 3 rad/s,
servo torque_limit 600, max_speed 2000 steps/s, acceleration 50 (the servos cap it), P gain 16
(driver default, in EEPROM; factory 32 is shakier). Estimator differentiates positions (40 Hz
low-pass) rather than reading Present_Speed (lags ~20 ms).

Known issue: the lidar's serial line went silent three times on the desk Mac (2026-12-29, 11 to 45 s into a run;
other runs lasted 5 to 10 min): read timeouts only, no bad packets, rotor at speed. Cause unknown. `ldrobot` now
reopens the port after 0.3 s of silence, before robotd's 2 s limit. Unit-tested; not yet seen to recover a real
dropout (its log says "silent for", then "streaming again after"). Keep the lidar off robots that move until it has.

Known issue: `setup::tests::each_setup_is_its_own_file` is flaky (~1 in 4 runs), pre-existing.

## On the arm

- 2026-12-01: first learned policy (so101_pose_ppo). Retrained on the fitted servo model it holds
  goals; arrival rang until the event-driven deploy loop (10 ms measurement to command) and
  position-differentiated velocity. Lessons in `.notes/lessons.md`.
- 2026-12-06/07: G0.5 and GR00T N1.7 through their robot nodes (`.notes/g05-runtime.md`,
  `.notes/groot-runtime.md`). GR00T pushed the gripper into the shoulder twice: no joint limit was
  broken and the 15° tracking fault never tripped. Fault lowered to 10°; collision checks added.
- 2026-12-08: joint speed tests and taught minimum-jerk moves with fitted feedforward
  (`hardware/src/hardware/so101/`), recorded with robotlog.

## Next steps

- **Collision check on the arm:** enable at rest, check robotd's startup line, then a GR00T run
  that heads for the tucked pose should stop short. Then: a sampling check of the shapes against
  the exact meshes to set the margin; the wrist camera's shape; whether the 5 mm desk margin stops
  low grasps.
- **Stall detection from servo load:** a collision the shapes miss shows as load, not position.
- **Sim at robotd's rate:** `chunk_sim.py` steps plans at 100 Hz (`decimation=2`); robotd runs at 200.
- **Policies on the SO-101:** rerun the no-penalty pose policy recorded with the new loop; A/B the
  loop-latency and velocity-lag fixes; train with the measured loop (latency model below).
- **Servo model:** a gravity term needs recordings at varied poses; contact tasks need compliance.
- **READMEs/AGENTS.md:** still describe old commands; waiting on the user's OK to update.

Runtime: plan blending, the systemd watchdog, the device trigger.

## Open questions

- **Servo-side timeout.** Does the STS3215 firmware have any communication timeout?
- **Own MCU board** between the PC and the servo bus: when, and which host link (CAN, Ethernet,
  USB).
- **First target board** (Jetson Orin vs a Pi-class board), which sets the kernel and toolchain.
- **Control mode** for Feetech: position-only so far, or current/torque where the servo supports it.

## Model latency in simulation

LIBERO-style evaluation hides latency, because the simulator pauses while the policy thinks.
`elbows_learn/deploy/chunk_sim.py` runs chunk policies on a simulated SO-101 the way their robot
node does, but holds the arm while the server infers. Still to add to `elbows_sim`:

- `ChunkController`: samples the active plan at the current sim time, blends, applies limits, and
  holds position when the plan expires, between `Policy` and `Sim`.
- `LatencyModel`: fixed or random delay between an observation and when its plan arrives, with the
  simulator running in real time while the policy computes.

Then measure π0.5 on LIBERO at 0, 50, 150 and 300 ms of delay, with and without blending.

## Not yet (removed from docs/middleware.md)

- Feeding the systemd watchdog only while the RT heartbeat advances.
- Tested: `robotd` restarting under a running policy.
- Access control (TLS, ACLs) for endpoints exposed beyond localhost.

## History

Before iceoryx2, `rt-ipc` was a hand-written latest-value triple buffer and SPSC ring in shared
memory, one writer and one reader each. It was replaced before being committed: no fan-out,
discovery or dead-process cleanup.
