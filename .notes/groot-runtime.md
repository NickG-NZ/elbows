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

Next: a robotd node with a verified joint mapping from our URDF radians to the checkpoint's
degrees, sharing the G0.5 node's chunk execution, freshness checks and plan publication.
