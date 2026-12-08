# GR00T N1.7 bring-up — 2026-12-06

Goal: compare a second, widely used VLA against G0.5 on the follower-only SO-101 without
collecting our own demonstrations.

Checkpoint choice (checked 2026-12-06):
- `robocurve/gr00t-n1.7-so101-molmoact2@c75cdab`: full fine-tune of `nvidia/GR00T-N1.7-3B` on
  39 SO-101 community datasets (2,242 episodes, from the MolmoAct2 SO-100/101 mixture). It loads
  with NVIDIA's own Isaac-GR00T code. No real-robot results published; only offline loss.
- Rejected `hqfang/groot-so100_101` (1,209 datasets): needs an unpublished LeRobot GR00T
  implementation. Rejected `nvidia/SO_ARM_Starter_Gr00tN17`: no model card, no data description.
- GR00T 2 (a world-action model, announced at CoRL 2026) was not on Hugging Face as of this date.

Model contract (from the checkpoint's experiment_cfg and upstream examples/SO100):
- Cameras `front` (third person) and `wrist`, uint8 HWC, resized upstream to 256x256.
- State and actions use LeRobot `so101_follower` order: shoulder_pan, shoulder_lift,
  elbow_flex, wrist_flex, wrist_roll, gripper. Units are LeRobot degrees; training means are
  roughly [2, 121, 117, 56, 20] for the arm, and 0–87 for the gripper. These conventions vary by
  community calibration and must be mapped from our URDF radians before any motion.
- 16-step chunk (`delta_indices` 0–15; config `action_horizon` 40 is the padded maximum), 4
  flow-matching steps. Arm actions are trained relative and gripper absolute; upstream
  `Gr00tPolicy` returns absolute targets for both.

Implemented (`elbows_learn/deploy/groot/`):
- `server.py`: Modal app `elbows-groot`, Isaac-GR00T pinned at `708617f` (frozen uv lock, Python
  3.12), L40S, one container, proxy auth, volume `elbows-groot-checkpoints`.
- `policy_server.py`: in-process WebSocket wrapper around `Gr00tPolicy`, using the G0.5 msgpack
  ndarray encoding and zlib envelope; one full `[16, 6]` chunk per observation.
- `smoke.py`: synthetic observations only, no robotd.

Live inference verified on 2026-12-06 (synthetic observations, no robot):
- The user granted `nvidia/Cosmos-Reason2-2B` access; resolved backbone commit `9ce19a1`.
- Startup runs with the hub offline. Upstream's `GROOT_PATCH_MISTRAL=1` is required, or
  transformers' Mistral-tokenizer check calls the Hub and the processor fails to load.
- Five `[16, 6]` finite chunks through the authenticated endpoint
  `wss://nick-3--elbows-groot-serve.us-east.modal.run`. Cold: 4.3 s total / 1.9 s server
  (container was already up; excludes model load). Warm: ~0.11 s server, 0.49–0.79 s total.
  Versus G0.5's ~2.3 s server time warm.
- The ~0.38 s gap between server and total time is transport from the Mac. Synthetic
  observations used two random-noise 640x480 frames, which zlib cannot compress (~1.8 MB per
  request); real frames should be smaller. Measure with real cameras before tuning.
- At 30 Hz (the usual rate for LeRobot SO-101 datasets; not confirmed for every training
  dataset), 16 steps last ~0.53 s, so warm total latency is just inside one chunk.

Robot node — 2026-12-06 (hardware-free; nothing ran on the rig):
- The G0.5 node's machinery moved to `deploy/chunk_node.py`; each model supplies a
  `ChunkPolicy` (joints, camera slots, default rate, request format, client). The wire protocol
  and zlib envelope moved to `deploy/protocol.py` and `deploy/transport.py`. G0.5 behavior is
  unchanged; its tests now patch `chunk_node`. `elbows-groot` is the GR00T node.
- Coordinates: 10 of robocurve's 39 training datasets sampled (meta/episodes_stats.jsonl). All
  are LeRobot v2.1, 30 fps, `main_*` joint names: LeRobot's older calibration convention.
  Shoulder lift peaks ~190-197 and elbow ~170-185 (folded), shoulder pan centred near 0, gripper
  about -4..83 (0..100 linear). G0.5's SO-101 mapping (offsets [0, 90, 90, 0, 0, 0], shoulder lift
  negated) converts current LeRobot degrees to that same convention, so the rig's verified G0.5
  mapping is copied to `[policies.groot.mapping]`, `verified = false` until confirmed on the rig.
  Wrist roll is inconsistent across datasets (means from -95 to +105): expect poor wrist roll.
- Rig config: 30 Hz, stop-start, settle 0.5 s. Continuous mode needs a chunk to outlast 1.5x
  the warm round trip (~0.5 s), but 16 actions at 30 Hz last 0.53 s.
- Live smoke through the new `GrootClient` after redeploying: warm 0.11 s server,
  0.42-0.58 s total (synthetic noise frames, so transport is an upper bound).

Simulation check — 2026-12-06 (`deploy/chunk_sim.py`, real server, rig mapping and limits):
- Mapping cross-check against a training dataset (samsitol/so101_cube, episode 0): states at rest,
  reaching and grasping, put through our inverse mapping, give the same arm configurations in the
  sim as in the dataset's video (folded; forward-down to the table; grasping low). Wrist roll excluded
  (~90-145 in that dataset, ~0 in others).
- First sim run (wrist camera behind the jaw, seeing mostly the gripper's back): the policy unfolded
  the arm straight up. With the wrist camera beside the jaws (tips entering the image bottom, like
  the datasets), it brought the arm forward and down to the cube's area within ~10 s, ending inside
  its training ranges, but kept the gripper nearly closed (0-19) and didn't grasp in 16 s.
- Warm requests from the Mac: ~0.3 s total, ~0.16-0.18 s server with 640x480 rendered frames.
- The model's behavior is sensitive to the wrist view. On the rig, compare the wrist camera's mount
  and image with the datasets' (tips at the bottom, looking along the jaws).

Rig dry run — 2026-12-07 (robotd disabled, torque off; no plans published):
- Wrist camera view matches the training datasets' (both jaw tips entering the image bottom).
  The scene camera shows the arm small at the back, with a laptop and the operator in view.
- Rest pose maps to shoulder_lift 191.3, elbow 187.3 (training rest ~189.5 / 178.6), pan -3.8,
  wrist_flex 58.5, wrist_roll -84, gripper 0.2.
- Raw frames made requests ~577 KB after zlib (real frames barely compress): 1.1-2.5 s round trips
  against ~0.17 s on the server, and 4 of 12 predictions exceeded the 1.8 s age limit. Requests now
  carry JPEG (quality 90, ~35 KB per camera); the server decodes before upstream's unchanged
  preprocessing. Warm round trips with rig frames: 0.42-0.58 s isolated, 0.35-1.27 s in a 30 s run.
- From rest with no object to pick (task "Pick up the bowl and move it to the left"), every chunk
  planned to stay folded (a few degrees deeper; shoulder_lift targets up to 199, clipped to the
  plan bound 189). A disabled arm restarts each chunk from rest, so a dry run shows only the first
  chunk's intent.

Next (needs the user at the rig): a dry run with real cameras to check the observed state
against the training ranges and measure real round trips; then confirm the mapping and set
`verified = true`; then a supervised `--execute --chunks 1`.

Rig runs — 2026-12-07 (`--execute`, task "Pick up the black cylinder and place it in the bowl"):
- Twice the arm went toward the folded pose, closed the gripper and pushed the gripper into the
  shoulder link (measured pose 0.179, -1.617, 1.522, 1.27, -1.634, -0.201 rad). Every joint was inside
  its limits; robotd has no self-collision check, and the 15° tracking-error fault never tripped.
  Lowered to 10° in setup.toml. The community checkpoint doesn't look usable zero-shot on this rig.
- Self-collision shapes for the stock SO-101: `elbows_sim/src/elbows_sim/robots/so101/collision_shapes.toml`
  (fit_collision_shapes.py, render_collision_shapes.py; `core/collision.py`). 137 thin capsules
  (radius ~6-12 mm) within ~2 mm of the meshes, yokes left out, plus one bounding capsule per link
  as a first pass (~5400 shape pairs per pose otherwise).
- At rest the forearm and wrist nearly touch the shoulder (exact meshes: 0.6 mm), so shapes overlap
  there (-5 mm). Decision (user): accept contact that is already there at the start, and refuse only
  motion that makes it worse. Shoulder/gripper is +14 mm at rest and -5 mm in GR00T's pose.

- robotd checks them (crate rt-collision; `[robotd.collision]` in setup.toml): every plan waypoint
  at offer, and every commanded target each cycle (the robot stops short and holds, no fault).
  Floors are armed at enable: min(margin 5 mm, distance at enable - 2 mm). Cost on the Mac
  (release): 7.6 µs per pose at rest, 1.5 µs stretched out, 41 µs with no pruning at all.
  The desk counts as a link (ground_z_m = 0): the gripper's shapes stay 5 mm above it, which may
  be too much for grasps low on the table. Not run on the rig yet.

Next: try it on the rig (enable at rest, then GR00T); a sampling check of shapes against exact
meshes to set the margin; the wrist camera's shape; stall detection from servo load.
