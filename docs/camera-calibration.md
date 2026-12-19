# Fixed scene camera calibration

Run from the repository root on the camera host. The SO-101 command selects the BRIO 301 and starts
a temporary camera-only `robotd`. It leaves the rig setup alone and never opens the motor bus.
If a local daemon is already streaming this device, add `--use-running` to subscribe to it.

## First calibration

Build the release daemon if it is missing. The preview uses Tk and the local robot bindings.

```sh
cargo build --manifest-path elbows_rt/Cargo.toml --release --locked -p robotd
uv run --extra robot so101-camera board
uv run --extra robot so101-camera all
```

1. Show `hardware/outputs/camera-calibration/board.png` full screen on a tablet, or open
   `board.html` and tap to fill the screen. Keep the white margin visible. Lock screen rotation,
   brightness and scale. Measure across the seven squares, excluding the margin, and enter that
   length divided by seven in mm. Keep the same scale throughout the run. Avoid glare.
2. **Lens.** Hold the screen still for about half a second at each of 20–30 viewpoints. Each chime
   records one distinct view with all 24 internal corners. Vary distance and tilt about both axes up
   to 45°. Cover all four corner boxes until they turn green. Return fits the lens. The fit needs at
   least 20 views after dropping views with reprojection RMS of 0.5 px or more.
3. **Pose.** Measure from the point on the table directly below the shoulder pan axis. The SO-101
   command adds the URDF's 38.8353 mm forward offset to obtain base coordinates. Positive x points
   forward from the base toward the camera, positive y to the arm's left and positive z up.
   Lay the screen flat, face up. With a straightedge, align the long edge so **from the red arrow
   toward the other end of the top row** points along +x. The next row runs toward −y. Press Space
   when ready. Enter signed x, y and z in mm for the outer corner of the black square indicated by
   the arrow. Include the height of the illuminated surface above the table. Repeat at 3–4 widely
   spaced positions, keeping this orientation. Return fits a joint pose. Individual estimates must
   agree within 5 mm and under 0.5°.
4. **Check.** Enter positive distances from the same pivot reference to the back, front, right
   and left table edges in that order. Compare gold edges, blue base cross and green pivot circle
   with the live image. Remove the board. Place a small object with a sharply defined mark at three
   or more independently measured locations across the workspace. Click the mark each time and enter
   its signed x, y and height in mm. A mark flush with the table has z = 0. Return saves the result
   only if all recovered positions are within 5 mm. Delete undoes the last sample. Esc cancels.

## After something moves

Keep tape marks for the original board locations and independent checks, numbered in capture order.
When only the camera mount moves, put the **same screen** back on each mark and confirm the prefilled
measurements. The command reuses the lens, captures fresh poses and repeats the checks.

```sh
uv run --extra robot so101-camera moved --reuse-marks
```

If the base or table moved relative to the marks, omit `--reuse-marks` and remeasure. Repeat `all` for
a different camera, resolution, focus, field of view or crop. To resume at a stage, run `intrinsics`,
`extrinsics` or `verify` separately. Each stage uses the previous stage's saved result. The active
file stays at its last verified version on failure. After a physical change, wait for successful
verification before using the tracker.

## Results and simulator

Raw PNGs, timestamps, measurements and fit results stay under `hardware/outputs/camera-calibration/`.
Successful verification appends the measurements and errors to local rig notes. Load the verified
file once and pass raw, distorted pixels and a base-frame height in metres.

```python
from hardware.camera_calibration import CameraCalibration

camera = CameraCalibration.load("hardware/setups/so101/calibration/scene_camera.toml")
x, y, z = camera.pixel_to_plane(u, v, z=0.03)
```

The SO-101 command renders a local copy of the catch-roll scene and writes `undistorted.png`,
`sim.png` and `overlay.png` beside the verification captures. The real image is rectified to
MuJoCo's centred, square-pixel camera with the fitted vertical field of view. The default render
uses the task's reference arm pose. Compare the table and base only in this mode. For arm alignment,
pass `--joints` followed by the six **measured** joint angles in radians matching the last check
frame, in setup order. Camera-only joint readings are synthetic.

```sh
uv run so101-camera sim
uv run so101-camera sim --write-scene
```

The second command installs or updates only `scene_camera` in `arm_tabletop_roll.xml`. It reports
the differences between measured and simulated table bounds and preserves the task geometry.

## Other fixed cameras

`uv run --extra robot camera-calibrate all --setup DIR --camera DEVICE --focus SETTING --fov SETTING`
uses the **base origin** as the measurement reference and skips the SO-101 simulator export.
Use the setup's UVC device name. Lock focus and field of view first. The fixed pose assumes the camera
is rigid relative to the base, so a wrist camera requires a separate link-relative calibration.
