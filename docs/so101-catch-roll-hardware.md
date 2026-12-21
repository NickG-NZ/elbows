# SO-101 catch-roll on hardware

How to bring up the SO-101 rig and run the catch-roll policy on it: servo system ID, scene camera calibration,
perception checks with the arm still, then closed-loop episodes. Each stage gates the next. Commands run from the
repository root on the Mac connected to the arm and cameras. The arm moves only in stages 2 and 5; someone stays at
the rig for those, and Ctrl-C holds the arm where it is.

## 0. Prerequisites

- The robot bindings and release binaries:
  ```sh
  uv sync --extra robot
  cargo build --manifest-path elbows_rt/Cargo.toml --release --locked
  ```
- The motor bus, the BRIO 301 scene camera and the wrist camera plugged in. `robotctl devices list` and
  `robotctl devices cameras` show them; `hardware/setups/so101/setup.toml` names them.
- Joint calibration (`hardware/setups/so101/calibration/motor_bus_calib.toml`). Redo it only after reassembling a
  joint or replacing a servo (`uv run so101-calibrate`).
- The table clear except for the object, and the arm's reach clear of people and cables.

## 1. Start robotd (no motion)

```sh
elbows_rt/target/release/robotd --setup hardware/setups/so101
```

It starts disabled (torque off) and streams both cameras. Its status line should show the motor bus with all six
joints, both cameras at 640x480 and 30 fps, and no missed cycles. `robotctl --robot so101 status` reads the mode.
Optionally start `robotlog --setup hardware/setups/so101` to record state, plans and status to MCAP.

## 2. Servo system ID (the arm moves, ~13 min)

Measures each servo's step response (natural frequency, damping ratio, delay) at several angles and step sizes,
against the simulator's servo model (`elbows_sim/src/elbows_sim/robots/so101/actuators_robotd.toml`). Redo it after
changing servo settings (torque limit, speed, acceleration, gains) or the payload.

```sh
uv run so101-system-id --setup hardware/setups/so101          # plan and check the steps (no motion)
uv run so101-system-id --setup hardware/setups/so101 --sim    # simulator baseline (no hardware)
elbows_rt/target/release/robotctl --robot so101 enable        # torque on; Hold once the joints are still
uv run --extra robot so101-system-id --setup hardware/setups/so101 --execute
```

The run and its fit go to `hardware/outputs/system_id/`; `--fit <run>.npz` refits a saved run. `--joints` limits
it (the gripper doesn't matter for rolling). Compare the fit with the model and with the training randomisation of
the servo response: a joint outside that range is a sim-to-real gap the policy never saw. Record the result in the
rig's `notes.md`. The arm stays in Hold afterwards; support it before disabling, as it drops when torque goes off.

## 3. Scene camera calibration (no motion)

Follow `docs/camera-calibration.md`. With robotd already streaming the camera, add `--use-running`:

```sh
uv run --extra robot so101-camera board
uv run --extra robot so101-camera all --use-running
```

It needs a tablet showing the board, a ruler, a straightedge and measurements from the point below the pan axis.
Success writes `hardware/setups/so101/calibration/scene_camera.toml`, which the tracker reads. Tape-mark each board
placement so `so101-camera moved --reuse-marks` can redo the pose after the camera is bumped. Recalibrate after any
change to the camera, its mount or the base's position on the table.

## 4. Perception checks (no motion)

The catch-roll node with `--dry-run` runs the camera, segmenter, tracker and policy and logs the plans it would
send, commanding nothing:

```sh
uv run --extra robot elbows-so101-catch-roll runs/catch_roll/<run>/<name> \
  --calibration hardware/setups/so101/calibration/scene_camera.toml \
  --segmenter runs/perception/segmenter_v1/segmenter.mlpackage \
  --object <diameter>,<length> --dry-run --record runs/hardware/<session>/dry
```

`--object` is the cylinder's diameter and length in mm. The trained class is radius 2–4 cm, half-length 3–7 cm,
30–300 g. Checks, in order:

1. **Static object.** Place it at taped, measured positions across the workspace. The tracked position should
   match the tape within ~1 cm with near-zero velocity; jitter here becomes velocity noise in the policy.
2. **Occlusion.** With robotd disabled, move the arm slowly between the camera and a static object by hand. The
   recorded visible fraction should fall and the position should stay put (widened or dropped measurements, not
   jumps).
3. **Rolls.** Roll the object off a small ramp at a few speeds (training: up to 0.5 m/s, 0.7–2 s to the table's
   edge). Compare the tracked speed and direction with the ramp's, and the tracking latency with the 20–60 ms the
   policy trained with. The plans logged should go toward the object's path.

`elbows_learn/scripts/so101_catch_roll/overlay.py` renders a recorded episode's detections, tracker state and
targets over its frames.

## 5. Closed loop (the arm moves)

Only after stages 2–4 pass. Start robotlog first, then:

```sh
uv run --extra robot elbows-so101-catch-roll runs/catch_roll/<run>/<name> \
  --calibration hardware/setups/so101/calibration/scene_camera.toml \
  --segmenter runs/perception/segmenter_v1/segmenter.mlpackage \
  --object <diameter>,<length> --enable --go-ready --episodes 10 --record runs/hardware/<session>/<policy>
```

Before each episode the node waits for Enter, and `--go-ready` moves the arm slowly to the trained ready pose. The
policy starts once the object rolls faster than `--start-speed` (0.1 m/s). It runs for `--episode-seconds` (4 s,
training's episode) or until the object is unseen for `--lost-seconds`, then robotd holds. Joint targets move at
most `--max-step` (0.08 rad per 20 ms, 4 rad/s); robotd's own speed, collision and tracking-error limits still
apply. Use the same ramp positions and speeds for every policy compared, and note each outcome (stopped and at rest,
fell, missed).

## Outputs

- `hardware/outputs/system_id/`: step-test runs and fits.
- `hardware/outputs/camera-calibration/`: calibration captures and fits.
- `hardware/setups/so101/recordings/`: robotlog MCAP files.
- `--record` directories: per episode, frames, detections (box, score, mask pixels, visible fraction, measured
  position), tracker states, targets, the object's size and the policy.
