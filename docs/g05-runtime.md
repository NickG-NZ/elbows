# G0.5 runtime

`elbows-g05` runs on the robot's host. It reads `state`, `camera/scene_camera`, and
`camera/wrist_camera` through an `elbows_rt.Node`, sends RGB images and measured
joint state to an upstream G0.5 WebSocket server, and optionally publishes `Plan`
messages on `plan`. Only `robotd` accesses hardware. Camera subscriptions are
local shared-memory topics; the GPU server can be remote. Python consumers use
`node.subscriber("camera/<device>")`, which returns an `ImageSubscriber` with
`latest()` returning an owned RGB frame or `None`.

## Install and configure

```sh
uv sync --extra g05
```

The adapter loads `setup.toml` from `--setup`. Its `[policies.g05]` tables map
model camera slots to robotd device names and define the joint-coordinate mapping.
The template is `hardware/setups/example/setup.toml`; copy its policy tables into
your local rig setup. Joint bounds, commanded speed and observation-age limits
are read from `[robotd.plan]` and `[robotd.safety]`, not duplicated.

Configure the UVC devices in the rig's `setup.toml` and add both names to `[robotd].devices:

```toml
[scene_camera]
driver = "uvc"
camera = "<Logitech unique ID from robotctl devices cameras>"
width = 640
height = 480
fps = 30

[wrist_camera]
driver = "uvc"
camera = "<Innomaker unique ID from robotctl devices cameras>"
width = 640
height = 480
fps = 30
```

Use `robotctl devices cameras` to identify devices. The UVC driver publishes RGB8
frames with host receipt timestamps; these are not sensor exposure timestamps.
Missing or stale physical cameras cause the adapter to stop. Only explicitly
configured absent model slots (default `wrist_left`) receive black images.

## Model server contract

Use the official `OpenGalaxea/G05` SO-101 checkpoint and its processor, tokenizer,
normalization statistics and configuration. The client implements the protocol
in `OpenGalaxea/GalaxeaVLA` revision
`89f2322b4ad016e192437adc1a2c253b05bab246`, specifically
`scripts/serve_policy.py` and `src/g05/utils/websocket/msgpack.py`.

The upstream GPU entrypoint is `scripts/serve_policy.py`, with
`--ckpt_path <g05-so101>/checkpoints/model_state_dict.pt --action_steps 16
 eval_embodiment=so100`. GPU workloads belong on Modal. This local client does not
install the upstream training stack or launch a GPU server; supply its WebSocket
URL using `--server`. Gated checkpoint access must already be granted.

The server handshake supplies `action_steps`. The client sends CHW uint8 RGB,
`state.right_arm`, the language task, `embodiment_type = so100`, and frequency.
It drains the cached replies with empty requests until the chunk ends, requiring
six finite absolute `right_arm` targets at every step. It does not accept missing
action components or silently reinterpret a different server protocol.

## Joint mapping and execution

The mapping is affine, per joint: `model = robot_radians * scale + offset`.
The example contains upstream LeRobot conversion values, **not a calibrated
mapping for this rig**. Robot joint zeros are URDF-aligned; the model uses its own
training coordinates. Verify each sign and offset against paired physical poses,
and independently verify the gripper's scale and endpoints. Set `policies.g05.mapping.verified = true` only after that check.

```sh
uv run --no-sync elbows-g05 \
  --setup hardware/setups/so101 \
  --server wss://YOUR_POLICY_SERVER \
  --task 'Pick up the cube and place it in the bowl' --duration 30
```

Default mode records observations/predictions and constructs plans without
creating a publisher or issuing commands. `--execute` creates the publisher after
an Enter confirmation, requires verified mapping and robotd already in Hold, and
requests Hold on exit. The adapter never enables robotd. Hardware execution needs
the user present and requesting motion.

Each chunk starts at the latest commanded pose with bounded per-joint steps. Its
`obs_stamp_ns` remains the oldest timestamp among the inference's joint state and
camera frames, even though the plan starts at a newer state. Stale predictions are
dropped; out-of-range targets and rejected plans stop execution. Robotd applies
its own independent limits. Current execution finishes a chunk before requesting
the next, so inference latency produces a hold between chunks. There is no
asynchronous chunk blending or latency compensation.

JSONL logs under `runs/g05/` contain configuration, sampled commanded/measured
state, predictions, camera timestamps and constructed/published plans. State is
polled while inference runs, but this latest-value subscriber is not a lossless
cycle recorder. Images are not saved. `--log` selects a new file; existing logs
are never overwritten.
