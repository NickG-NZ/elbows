# Perception for the real-robot test (2026-12-18)

Pipeline (`elbows_learn/src/elbows_learn/perception/`): a calibrated `CameraModel` (calibration file format in
`.notes/handoff-camera-calibration.md`, or a MuJoCo camera), `locate_cylinder` (a detection's centroid cast onto the
plane z = radius; its footprint gives axis and size), and `RollTracker` (a Kalman filter on the table with impact
handling and rest detection, returning the 13-value body state). `So101CatchRoll.observation(sim, state)` builds the
policy's observation from it. Detector: permissively licensed (YOLOX or MIT YOLOv9; Nick), first trained on synthetic
renders, real footage after calibration.

`elbows_learn/scripts/so101_catch_roll/perception_sim.py` runs v9 with perception in the loop in simulation: frames
at 30 FPS from the `front` camera (until the calibrated one is in the scene), a perfect detector from MuJoCo's
segmentation, latency, pixel noise and dropped frames. Findings:
- Tracker and observation conversion are right: fed true positions with 40 ms latency, v9 does as well as with exact
  state (81% against 75% on 32 starts). Latency up to ~40 ms is within what v9 trained with.
- v9 is very sensitive to velocity noise, because 0.03 m/s counts as at rest: 1 px of centroid noise took it from 75%
  to 16% with a tracker expecting 2 m/s^2 accelerations. Expecting 0.2 m/s^2, catching impacts by their large
  innovation, and snapping velocity to zero when recent measurements stay within 6 mm brought it to ~60% (32 starts).
- Detection error: 3.6 mm median (18 mm p95) with the arm clear; 10 mm median (24 mm p95) with the gripper within
  6 cm, from occlusion.
- On 96 starts (1 px noise, 5% dropped frames, 40 ms): 79% with perception against 88.5% with exact state.
  Discounting or skipping detections the arm partly hides made it worse (65%): the arm hides the object exactly when
  it is stopping it, so coasting on the old velocity shows a stopped object as still rolling. Kept, off by default.
- Next: train with an observation-noise model matched to these errors (a wrapper in `elbows_learn`; `elbows_sim` is
  frozen for the reactive autoresearch lanes), and synthetic data for the detector.
- Detector choice (2026-12-18). Inference runs on the Mac that runs robotd, within a 33 ms frame. Timings per
  640x480 frame unless noted (benchmarked in isolated environments, nothing added to the project):
  - RF-DETR-Seg Nano (Roboflow's default recommendation; Apache-2.0 for its instance segmentation sizes): too slow
    here. `predict()` 104 ms on the Mac's GPU (MPS), 149 ms on CPU; the network alone 63 ms on MPS at its 312x312
    input; ONNX Runtime 161 ms on CPU and 320 ms with CoreML (851 of 1,005 nodes supported, split into 108
    partitions). Its speed claims are for NVIDIA GPUs.
  - torchvision LR-ASPP MobileNetV3 (BSD-3, 3.2M parameters, binary object mask): 42 ms in PyTorch on MPS, but
    converted to CoreML 3.4 ms on the Neural Engine (0.9 ms at 320x240; 13 ms on CPU and GPU only). Chosen: one
    "rolling object" mask per frame, split into connected blobs. coremltools is tested with PyTorch up to 2.7, so the
    conversion runs in its own pinned environment.
- Segmenter v1 (2026-12-19): LR-ASPP MobileNetV3 from ImageNet, 3,000 steps (batch 16, 320 px crops) on the Mac's
  GPU in 41 min, on 8,000 synthetic renders (`perception/synthetic.py`: random cylinder sizes and materials, some
  translucent; random table, floor, distractors, arm pose, lights; camera anywhere opposite the arm). Held-out renders:
  centroid error 2.3 px median, IoU 0.74, finds the object in 92% of frames with one, 5% false positives on empty
  frames (validation swung widely mid-training and settled in the last third). CoreML export agrees with PyTorch on
  99.997% of mask pixels; 3.4 ms per 640x480 frame on the Neural Engine, ~4.8 ms with blob extraction in the project.
  Run: `runs/perception/segmenter_v1/`.
- The real-robot controller end to end (`deploy/so101_catch_roll/controller.py`, `controller_sim.py`: rendered frames
  from the `front` camera at 30 FPS, 40 ms latency, true object size), v9, the same 30 starts: 73% success (7% fell)
  with a perfect segmenter (MuJoCo's segmentation), 53% (13% fell) with segmenter v1. Paired by episode, the loss is
  mostly settling: 8 of the perfect segmenter's 22 successes ended "not at rest" with v1 (2 fell), while 4 of its 6
  unsettled episodes succeeded. Segmentation jitter reads as object velocity, the same weakness as before.

- v10 (2026-12-19): v9 trained on what the robot's tracker reports, through `rl/wrappers/tracked_object.py`: a
  batched torch twin of `RollTracker` (checked against it measurement by measurement) fed simulated detections at 30
  FPS, with per-frame error (2-8 mm per axis, log-uniform per episode), a per-episode bias (3 mm), 3% outliers, 0-15%
  missed frames, and detections shifted up to 15 mm away from a near gripper and missed more often; object delay
  20-60 ms plus each frame's age. 16k worlds on Warp, 40 min. Same 512 starts, CPU:

  | Policy | exact delayed state | simulated tracker |
  |---|---|---|
  | v9 | 86% (fell 7%) | 48% (fell 12%) |
  | v10 | 30% (fell 33%) | 79% (fell 10%) |

  v9's drop under the simulated tracker (48%) matches its rendered-frame result with segmenter v1 (53%), so the noise
  model reproduces the real pipeline's damage. End to end on the 30 rendered starts: v10 57% (fell 20%) with
  segmenter v1 (v9 53%), but 33% with a perfect segmenter (v9 73%), mostly "not at rest". v10 fits the trained noise
  rather than the object: it fails on clean observations. Run: `runs/catch_roll/warp_v10/`.
- v11: observation mixing in the spirit of classifier-free guidance's condition dropout (Nick): every detection error
  (jitter, bias, misses, outliers, occlusion, axis) scaled by 0.25-1.5 per episode; the policy isn't told which. v10
  held outliers, occlusion and axis error fixed and never saw jitter under 2 mm. No exact-state episodes: the arm
  always observes through the tracker, so its lag and gating stay in every episode (a first draft gave a quarter of
  episodes exact state; stopped before training).
  Results (`runs/catch_roll/warp_v11/`): training best eval 78.9%. 512 starts, success (fell): exact state 25% (39%),
  v10 noise 71% (15%), v11 noise range 70% (15%); v10 81%/77% on the same, so v11 is no better in the tracker sim.
  Fixed noise scale through the tracker (`eval_scale.txt`), v10 vs v11: 0x 83/81%, 0.25x 85/78%, 0.5x 84/79%,
  1x 80/68%, 1.5x 61/45%. So v10 did not overfit to noisy detections: it is fine with clean ones through the tracker.
  Its exact-state failure is the missing tracker, and its 33% end to end with the oracle segmenter comes from
  something the noise model lacks (to trace). End to end, 30 starts: segmenter v1 70% (fell 20%), oracle 47%
  (v9 53/73%, v10 57/33%); 30 starts is about +-9 points.
- Why v10/v11 fail on exact state (traced): not the noise. The tracker gives exactly zero vertical velocity, vertical
  spin and axis tilt, so the observation normaliser's variance for those inputs is ~1e-17 and its floor (eps 1e-8)
  scales them by ~1e4: the exact state's small vertical parts (bounces, spin about z, 99th percentile axis tilt 0.005)
  saturate them at the +-10 clamp. Exact state with only those three zeroed: v10 83%, v11 75%, as through the tracker.
  Swapping exact components into clean tracked observations one at a time showed it: horizontal velocity, spin,
  position and axis direction each change nothing. No effect on the arm (`RollTracker` also gives zeros), but any
  input constant in training is a trap for a later observation source: floor the normaliser variance or drop them.
- End to end, 200 starts each (+-3.5 points), success (fell): segmenter v1 v9 47% (20%), v10 56% (22%), v11 57% (21%);
  oracle segmenter v9 76% (10%), v10 48% (17%), v11 50% (17%) (`runs/perception/e2e_200/`). v11's 70% at 30 starts
  was luck; v11 = v10. The oracle used to render its mask when a frame arrived, 40 ms after it was taken; fixed
  (`OracleSegmenter.capture`), results unchanged.
- Why the oracle does worse than segmenter v1 for v10 (traced, 60 starts each): the arm hides the object from the
  front camera, and a perfect mask of the visible part locates the cylinder centimetres off. Error vs the mask's area
  relative to the episode's first frame: >=0.8: 12 mm median; 0.6-0.8: 24 mm; 0.4-0.6: 49 mm; <0.4: 50-67 mm (90th
  percentile ~95 mm). 44% of oracle measurements have under 60% of the area. Segmenter v1 misses most such frames
  (45% missed far from the gripper), so the tracker coasts instead of following a wrong position. Training's
  occlusion model (15 mm shift near the gripper) is far too mild, and the occluder is the whole arm along the line
  of sight, not only the gripper. On the real rig this depends on where the camera sits.
- Occlusion weighting in the controller (`occlusion_std`, default 0.12 m): a detection's visible fraction is its mask
  area over the cylinder's projected silhouette at the tracker's prediction (unhidden frames read 0.84-1.0; 1 -
  visible correlates 0.8 with position error); its measurement std widens to 0.12 m x the hidden fraction, and under
  20% visible it is dropped and the tracker coasts. Not dropped outright, since a caught object stays hidden under
  the gripper. 200 starts, same seeds, success before -> after: segmenter v1 v9 47 -> 57%, v10 56 -> 63%, v11 57 ->
  60%; oracle v9 76 -> 74%, v10 48 -> 50%, v11 50 -> 52% (`runs/perception/e2e_200_occlusion/`). It helps the real
  segmenter but leaves most of v10's oracle gap (50% vs 83% through the simulated tracker): still to explain.
  Recordings now save each detection's visible fraction and measured position, the object's size and the policy.
- Robot node (`deploy/so101_catch_roll/robotd.py`, `elbows-so101-catch-roll`): robotd's scene-camera frames and
  states in, plans out. Each episode the arm must start near the trained ready pose (`--go-ready` moves it there
  slowly); the policy starts once the tracked object rolls faster than 0.1 m/s, runs 4 s (training's episode) or
  until the object is unseen for 0.5 s, then robotd holds; Enter before each episode. 4 rad/s step limit (0.08 rad
  per 20 ms). `--dry-run` runs camera, tracker and policy without commanding; `--record DIR` saves frames,
  detections, tracker states and targets per episode, and `scripts/so101_catch_roll/overlay.py` renders them.
  Untested on hardware: no simulated robotd exists, so its episode logic is covered by unit tests only.
