# GR00T N1.7 runtime

`elbows-groot` runs NVIDIA's GR00T N1.7 on the robot's host. Like `elbows-g05`, it reads
`state` and two camera topics through an `elbows_rt.Node`, sends images, measured joint state
and a language instruction to a GPU inference server, and optionally publishes `Plan`
messages. It is a `ChunkPolicy` for the shared node in `deploy/chunk_node.py`, so observation
freshness, warm-up, dry run versus `--execute`, stop-start and continuous modes, limits and
prediction recording behave as described in docs/g05-runtime.md. Only robotd accesses hardware.

## Checkpoint

The server runs `robocurve/gr00t-n1.7-so101-molmoact2`, a community fine-tune of
`nvidia/GR00T-N1.7-3B` on 39 SO-101 LeRobot datasets from the MolmoAct2 SO-100/101 mixture.
Code, checkpoint and source revisions are pinned in `deploy/groot/server.py`. Its contract:

- **Cameras:** `front` (third-person) and `wrist`, RGB uint8. Upstream resizes them to 256×256.
- **State and actions:** six values in LeRobot `so101_follower` order (`shoulder_pan`,
  `shoulder_lift`, `elbow_flex`, `wrist_flex`, `wrist_roll`, `gripper`). The training datasets
  are LeRobot v2.1 recordings (30 fps) in its older calibration convention: arm joints in
  degrees (shoulder lift and elbow near 190° and 180° when folded), gripper 0–100 between its
  calibrated endpoints. This is the same convention as the G0.5 SO-101 checkpoint's. Wrist roll
  conventions differ between the training datasets.
- **Chunks:** 16 absolute joint targets per observation at 30 Hz, generated with four
  flow-matching steps. The arm was trained on actions relative to the current state; upstream
  converts them back to absolute targets.
- **Instruction:** free text, for example `Pick up the red cube and put it in the bowl`.

The checkpoint's processor loads its tokenizer from `nvidia/Cosmos-Reason2-2B`, a gated model:
accept its terms with the account whose `HF_TOKEN` is in Doppler before downloading.

## Server

`deploy/groot/server.py` builds Isaac-GR00T's frozen environment (Python 3.12, CUDA 12.8) on
Modal, caches the checkpoint and backbone in the `elbows-groot-checkpoints` volume and serves
`policy_server.py` on one L40S behind Modal proxy authentication. `policy_server.py` wraps
upstream `Gr00tPolicy` in the shared chunk protocol (docs/policy-deployment.md): one
observation in, one `{"action": {"joints": [16, 6]}}` chunk out, with the handshake naming the
joint order and cameras so the client can refuse a different model.

```sh
cd elbows_learn
doppler run -- uv run --extra modal modal run src/elbows_learn/deploy/groot/server.py --check-only
doppler run -- uv run --extra modal modal run src/elbows_learn/deploy/groot/server.py --download-only
doppler run -- uv run --extra modal modal deploy src/elbows_learn/deploy/groot/server.py
doppler run -- uv run --extra g05 python -m elbows_learn.deploy.groot.smoke --server wss://YOUR_ENDPOINT.modal.run
```

The server starts with the Hugging Face hub offline and sets upstream's `GROOT_PATCH_MISTRAL`,
which skips a Hub lookup transformers otherwise makes while loading the tokenizer. Inference is
eager PyTorch; upstream also offers `torch.compile` and TensorRT paths
(`scripts/deployment/` in Isaac-GR00T), not used here.

## Robot node

Settings come from `[policies.groot]` in the rig's `setup.toml`; the template is
`hardware/setups/example/setup.toml`. Map `front` and `wrist` to robotd camera devices and
give the per-joint mapping `model = robot_radians * scale + offset`. Because the checkpoint's
coordinates match G0.5's, a rig's verified G0.5 mapping is the starting point; confirm it on
the rig before setting `mapping.verified = true`: `elbows-groot --setup hardware/setups/so101
--show-mapping` shows the measured joints in model coordinates live (docs/g05-runtime.md).
`frequency` defaults to 30 Hz.

```sh
uv run --extra g05 elbows-groot --setup hardware/setups/so101 \
  --server wss://YOUR_ENDPOINT.modal.run --task 'Pick up the cube and place it in the bowl'
```

Without `--execute` it records observations, predictions and the plans it would publish,
and never creates a plan publisher.

## Simulation

`deploy/chunk_sim.py` runs a chunk policy (`--policy groot` or `g05`) on a simulated SO-101 with the real
inference server, through the same pieces as the robot node: the rig's `[policies.<name>]` mapping and
cameras, `[robotd.plan]` bounds and speed, the model's request format and client, `constrain_actions` and
plan interpolation. MuJoCo stands in for robotd and the cameras. The scene is elbows_sim's
`ARM_TABLETOP_PICK` (a red cube and a blue plate, a `front` camera facing the arm) with the SO-101's
`wrist` camera. Rig camera devices `scene_camera` and `wrist_camera` map to `front` and `wrist`.

```sh
doppler run -- uv run --extra g05 python -m elbows_learn.deploy.chunk_sim --policy groot \
  --setup hardware/setups/so101 --server wss://YOUR_ENDPOINT.modal.run \
  --task 'Pick up the red cube and put it on the blue plate' --chunks 15 --out runs/groot_sim
```

It runs stop-start: the arm holds during inference, plays each chunk, settles and is observed again, so
inference latency doesn't move it and the node's timing checks are not exercised. It writes `video.mp4`
(front and wrist views as the model saw them) and `chunks.jsonl` (model state and actions, measured
joints, limit clipping and the cube's position per chunk). Rendered images differ from real cameras; a
policy's behavior here checks the mapping and playback, not its real-world task success.
