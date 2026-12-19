# Handoff: calibrate the SO-101 rig's scene camera

Written 2026-12-18 for an agent taking over camera calibration. Read `AGENTS.md` (`CLAUDE.md`) first; its rules
apply. Ask Nick when something below needs a decision or a person at the rig.

## Why

The first real-robot test of the catch-roll policy (stop a cylinder rolling across the table) needs the object's
position in the robot's frame from the scene camera at 30 Hz. A tracker (built separately) will detect the object in
the image and intersect the camera ray with the plane at the object's height above the table. That needs:

1. the camera's intrinsics (focal lengths, principal point, distortion);
2. its extrinsics: the camera's pose in the robot base frame;
3. the same camera placed in the simulator, so we can render what the real camera sees (to test the tracker against
   ground truth, make synthetic detector data, and later train vision policies from this viewpoint).

Background: `.notes/research/rl-policies.md` (catch-roll results), `.notes/research/reactive-tasks.md`.

## The rig

- Setup: `hardware/setups/so101/setup.toml` (committed). Calibration data, notes and recordings in
  `hardware/setups/so101/` stay local (git ignores everything there but `setup.toml`); rig notes go in
  `hardware/setups/so101/notes.md`.
- Scene camera: Logitech BRIO 301, device `scene_camera`, 640x480 at 30 FPS, YUYV. It sits opposite the robot,
  looking down at the table at an angle. (Wrist camera: `wrist_camera`, not needed here.)
- robotd publishes frames on `camera/scene_camera`. From Python (`elbows_rt`, the `robot` extra):
  `Node(robot, "calibration").subscriber("camera/scene_camera")` returns an `ImageSubscriber`;
  `.latest()` gives an `ImageFrame` with `.rgb()` (HxWx3 uint8), `.stamp_ns` and `.seq`. Example consumer:
  `elbows_learn/src/elbows_learn/deploy/chunk_node.py`. Running robotd with cameras only (no motor bus): see the
  rig notes (2026-12-03/04 entries) and `.notes/rt-status.md`.
- Robot base frame, as in the simulator (`elbows_sim/src/elbows_sim/scenes/arm_tabletop_roll.xml`): origin at the
  arm's mount point (`robot_mount`) on the table surface, x forward (from the arm toward the camera side of the
  table), y to the arm's left, z up; the table top is z = 0. Confirm with Nick where the URDF's base origin sits on
  the physical base (the mounting face, centred under the shoulder-pan axis) and measure from there.

## No printer: use a screen

Nick has no printer. Show a ChArUco board full-screen on a tablet or laptop instead:
- Generate the board with OpenCV (`cv2.aruco`; e.g. 7x5 squares, a 5x5 dictionary), sized to fill the screen, and
  display it at 100% scale with brightness fixed and auto-brightness off.
- Measure one square's side on the screen with a ruler (mm) and use that, not a computed DPI value.
- Screens reflect: angle away from lights and windows, and check detections on every frame.

## Steps

1. **Fix the camera's optics first.** Intrinsics only hold for a fixed focus and field of view. The BRIO can switch
   field of view (Logi Tune) and autofocuses. Record the field-of-view setting, and turn autofocus off (Logi Tune or
   UVC controls) if robotd's UVC driver doesn't already; if focus can't be fixed, say so in the notes and measure how
   much the intrinsics drift between focus states.
2. **Intrinsics.** At 640x480 (the resolution robotd uses), capture 20-30 views of the board covering the whole image,
   corners included, at tilts up to about 45 degrees and several distances. `cv2.aruco` ChArUco calibration gives K
   and distortion. Target RMS reprojection error under 0.5 px; drop blurred or partial views.
3. **Extrinsics.** Lay the screen flat on the table at a measured position: board origin's (x, y) from the robot base
   origin with a tape, and one board edge aligned with the robot's x axis (use a straight edge or square). Board
   points sit at z = the screen's surface height (the device's thickness, about 7-10 mm: measure it). `solvePnP`
   gives the camera pose in the base frame. Repeat at 3-4 placements across the table and solve jointly; placements
   should agree within a few mm and under ~0.5 degrees. If they don't, the tape measurements are the likely cause.
4. **Verify.** (a) Overlay the table's edges and the robot base, projected with the calibration, on a live frame.
   (b) Place a small object at several measured table positions and compare the position recovered from its pixel
   (ray to plane) with the tape; target under 5 mm across the workspace. (c) Optionally, only with Nick present and
   asking: move the gripper to known poses (`so101-move`) and compare its projected and observed positions. Nothing
   moves the robot without Nick there and asking; never write servo EEPROM settings.
5. **Put the camera in the simulator.** Convert the pose and K to a MuJoCo camera (`pos`, `xyaxes`; `fovy` =
   2 atan(h / (2 fy)) in degrees, h = 480) and add it as a camera named `scene_camera` to
   `elbows_sim/src/elbows_sim/scenes/arm_tabletop_roll.xml`, with a comment giving the calibration date and file. Keep
   the existing `front` and `top` cameras. MuJoCo doesn't model distortion: compare renders with undistorted real
   frames. Deliver an overlay of a real undistorted frame and a sim render from the same pose (`MujocoSim.render`)
   showing the table and arm lining up, and note where they don't.
6. **Measure the table** (top's size, and the robot base origin's position on it) and record it in the rig notes.
   The simulated table is 0.52 x 0.64 m with the base origin 0.12 m from its back edge and centred across it
   (`TABLE_X`, `TABLE_Y` in `elbows_sim/src/elbows_sim/tasks/so101_catch_roll.py`). Catch-roll's task is defined by
   those edges, so report the real ones and ask Nick before changing the simulated table.

## Code and data

- Generic camera calibration (no SO-101 assumptions): `hardware/src/hardware/camera_calibration.py`, with a CLI in
  `hardware/pyproject.toml` (e.g. `camera-calibrate intrinsics|extrinsics|verify --setup hardware/setups/so101
  --camera scene_camera`), and a board generator for the screen.
- Output per camera: `hardware/setups/so101/calibration/scene_camera.toml` (local), in the format the object tracker
  reads (`elbows_learn/src/elbows_learn/perception/camera.py`, `CameraModel.from_toml`):
  ```toml
  width = 640
  height = 480
  K = [[fx, 0, cx], [0, fy, cy], [0, 0, 1]]      # pixels
  dist = [k1, k2, p1, p2, k3]                    # OpenCV's 5-term model
  # The camera in the robot base frame (m), OpenCV axes (x right, y down, z forward):
  # rotation's columns are the camera's x, y, z axes in base coordinates.
  position = [x, y, z]
  rotation = [[r00, r01, r02], [r10, r11, r12], [r20, r21, r22]]
  ```
  Add the rest (date, method, reprojection and verification errors, focus and field-of-view settings) as extra
  keys; the tracker ignores them. Keep raw captures in `hardware/outputs/` (ignored).
- A loader and a `pixel_to_plane(u, v, z)` function (undistort, cast the ray, intersect the plane z) for the tracker.
- Tests in `hardware/tests/` on synthetic data: project a known board with a known K and pose, recover them.
- Lint with ruff, test with pytest, commit to `main` as Nick (no agent trailers), rebase first, never force-push.
  Other agents are editing elsewhere: stage only your files. Don't change READMEs without asking.

## Out of scope

The object detector and tracker, the catch-roll policy node, and retraining belong to other work; don't change the
catch-roll task or recipes beyond adding the camera to the scene XML.

## Report back

K and distortion with the reprojection error; the camera pose (position in metres, viewing direction); agreement
between extrinsic placements; table-plane verification errors; the sim overlay image path; the table and base
measurements; anything about focus or field of view that limits accuracy. Add a dated entry to the rig notes, and to
`.notes/lessons.md` if something was learned the hard way.
