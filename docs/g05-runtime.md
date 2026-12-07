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

Configure the UVC devices in the rig's `setup.toml` and add both names to `[robotd].devices`:

```toml
[devices.scene_camera]
driver = "uvc"
name = "<camera name from robotctl devices cameras>"
width = 640
height = 480
fps = 30

[devices.wrist_camera]
driver = "uvc"
name = "<camera name from robotctl devices cameras>"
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

The Modal service definition is `elbows_learn/src/elbows_learn/deploy/g05/server.py`.
It builds the pinned upstream environment, isolates its required Python 3.10 from
Modal's Python 3.11, and caches the SO-101 weights and shared processor/tokenizer
in the `elbows-g05-checkpoints` volume. Both source and checkpoint revisions are
pinned in that file. The GPU entrypoint is upstream `scripts/serve_policy.py`,
using `--action_steps 32 eval_embodiment=so100`, bf16, torch compilation and SDPA,
matching the upstream SO-101 launcher.

Upstream's `torch.compile` wraps the policy's `forward`, but inference enters through
`predict_action`, so the model runs eagerly and is bound by kernel-launch overhead.
`g05/cuda_graphs.py` replays each one-token decode step and each flow-matching
action-expert step from a captured CUDA graph instead. Decode runs over a fixed-size
cache (keys and values written at a position index, unused slots masked, linear-attention
states in static buffers), and the cache upstream would have produced is rebuilt for flow
matching. A first chunk at a new prefix length runs one eager step per stage and captures;
a failed capture falls back to eager execution and is logged. Only single-observation
requests are graphed.

`g05/upstream.py` adds a negotiated lossless zlib request envelope around the
upstream MessagePack protocol. Modal limits WebSocket messages to 2 MiB; three
raw 640×480 RGB slots exceed that. The wrapper restores the original bytes before
upstream preprocessing, with an 8 MiB decoded limit. Two physical 640×480 cameras
plus the blank slot fit even with incompressible physical-camera pixels.
Oversized compressed requests fail locally with a clear error. The client keeps
using plain MessagePack when connecting to an upstream server without the envelope.

Accept access to `OpenGalaxea/G05` on Hugging Face and store a read token as
`HF_TOKEN` in Doppler project `elbows`, config `dev`. Then:

```sh
doppler run -- uv run modal run elbows_learn/src/elbows_learn/deploy/g05/server.py --check-only
doppler run -- uv run modal run elbows_learn/src/elbows_learn/deploy/g05/server.py --download-only
doppler run -- uv run modal deploy elbows_learn/src/elbows_learn/deploy/g05/server.py
```

The service uses one A100-80GB container, scales to zero after `G05_IDLE_MINUTES` idle
minutes (read at deploy time, default 20; idle time is billed, a cold start costs about a minute),
and requires Modal proxy authentication. Store the proxy token pair as
`MODAL_KEY` and `MODAL_SECRET` in Doppler; these differ from Modal SDK credentials
(`MODAL_TOKEN_ID` / `MODAL_TOKEN_SECRET`). The client sends them only to secure
`wss://*.modal.run` endpoints. Use the deployed URL with `https://` changed to
`wss://` for `--server`.

Check model loading and full action chunks with synthetic observations before
connecting the robot adapter:

```sh
doppler run -- uv run python -m elbows_learn.deploy.g05.smoke --server wss://YOUR_ENDPOINT.modal.run --require-chunks
```

This check reports chunk shape, finite values and timing; it does not validate
task success or physical calibration. Its longer timeout accommodates cold
loading and compilation. The robot adapter retains its observation-age limits.

The server handshake supplies `action_steps`, `action_format = chunk-v1`, and the
request encoding. The client sends CHW uint8 RGB, `state.right_arm`, the language
task, `embodiment_type = so100`, and frequency. Our server wrapper runs upstream
inference once, collects its cached actions in-process, and returns the whole
`[action_steps, 6]` array in one response. Each response requires a fresh
observation for the next chunk and includes server processing time. The client
rejects incomplete or nonfinite chunks. It retains per-step compatibility when
connected directly to the original upstream server; `--require-chunks` makes the
smoke check reject that older protocol. Smoke checks default to the working
15 Hz execution assumption, adjustable with `--frequency`.

Each response also carries upstream's per-stage timing (`timing_ms`, including CUDA-graph
replay counts) and the generated token text. The smoke check can send saved frames
(`--exterior`, `--wrist`) and a model-space `--state`, seed the server's sampling
(`--seed`), print actions (`--print-actions`), alternate CUDA graphs with eager inference
per chunk (`--alternate-cuda-graphs`) and profile one more chunk (`--profile FILE`).
Compare versions within one container: timings vary between containers.

## Joint mapping and execution

The mapping is affine, per joint: `model = robot_radians * scale + offset`.
`JointMapping.to_model` selects measured positions in the policy's expected joint
order before conversion. `to_robot` converts the predicted chunk and returns it
in robotd's joint order, copying current commanded positions for joints outside
this policy. `constrain_actions` then clips each mapped target to its robot-order joint bounds and limits
per-step changes, prepending the current command clipped to those bounds. It performs no joint mapping.
The example contains upstream LeRobot conversion values, **not a calibrated
mapping for this rig**. Robot joint zeros are URDF-aligned; the model uses its own
training coordinates. Verify each sign and offset against paired physical poses,
and independently verify the gripper's scale and endpoints. Set `policies.g05.mapping.verified = true` only after that check.

`--show-mapping` shows each measured joint live in robotd degrees and in the model's units, with the
change in each since it started and the minimum and maximum model values seen. It needs no server or task, subscribes only
to robotd's state and never publishes. Run it with robotd Disabled and move each joint by hand; every
chunk policy command (`elbows-g05`, `elbows-groot`, `elbows-flux`) accepts it:

```sh
uv run --no-sync elbows-g05 --setup hardware/setups/so101 --show-mapping
```

```sh
uv run --no-sync elbows-g05 \
  --setup hardware/setups/so101 \
  --server wss://YOUR_POLICY_SERVER \
  --task 'Pick up the cube and place it in the bowl' --duration 30
```

`--server-timeout` defaults to 600 seconds for connection and response waits,
allowing Modal cold startup and first-inference compilation. This does not relax
observation freshness or robotd plan-age limits.

Default mode records observations/predictions and constructs plans without
creating a plan publisher or issuing commands. Before offering its Enter prompt,
`--execute` runs two no-motion inferences on live observations: one to compile/warm
the model and another to check warm latency against the prediction-age budget.
Both outputs are discarded, and the server's observation/action history is reset.
Connection and warm-up progress is printed every five seconds. Warm-up failure
never creates a plan publisher or offers execution confirmation.

After confirmation, the client reads fresh observations and checks that robotd is
still in Hold before creating its plan publisher. If an execution inference
exceeds the prediction-age budget, the run aborts and requests Hold; it does not
automatically retry and move later. A new run requires warm-up and confirmation
again. Warm-up is excluded from `--duration`.

Execution requires verified mapping and robotd already in Hold, and
requests Hold on exit. The adapter never enables robotd. Hardware execution needs
the user present and requesting motion.

Each chunk starts at the latest commanded pose clipped to the joint bounds, then advances in bounded per-joint steps. Its
`obs_stamp_ns` remains the oldest timestamp among the inference's joint state and
camera frames, even though the plan starts at a newer state. Stale predictions are
dropped in dry-run mode and abort execution. Rejected plans stop execution. Robotd applies
its own independent limits.

Set `[policies.g05].execution_mode = "stop_start"` for sequential observation,
inference, and chunk playback. The arm must remain in Hold during inference;
measured drift over two degrees aborts the run. Each returned chunk plays from
its beginning at the configured frequency. The next observation waits for the
plan to finish in Hold, waits `settle_seconds` (default 0.5), then requires state
and both camera samples from after that pause. The movement guard during inference
still applies. The final chunk of a `--chunks` run exits in Hold without waiting
for another observation.
Dry-run mode waits the same chunk duration without publishing a plan.
`actions_per_chunk` plays at most the chunk's first N actions, counted from the chunk's start
(in continuous mode the actions that elapsed during inference count too); the full predicted
chunk is still recorded. Unset plays the whole chunk.
Use `--chunks 1` to play exactly one accepted chunk and exit after completion in
Hold, without requesting a second chunk. This option requires stop-start mode.
`--duration` remains an overall time limit and can interrupt playback earlier.

In both modes the prediction-age budget is 90% of `robotd.plan.max_obs_age_ms`; a
5000 ms runtime limit allows predictions up to 4.5 seconds old. Camera/state
freshness checks when a request is sent remain capped at 450 ms. Original
observation timestamps are retained. Changing robotd's limit requires restarting
robotd and applies to all plans on that runtime. Stop-start mode assumes a static scene
during inference; it does not validate that objects stayed still.

In the default `continuous` mode, inference overlaps execution and replans as fast as the server allows. One
request is in flight at a time. When a chunk returns, the next request uses the
newest state and the first camera frames newer than those already sent, so no frame
is sent twice. The replan rate is therefore 1 / inference latency. When
a chunk arrives, the adapter skips actions whose time passed during inference
(action k is for `obs_stamp + (k + 1) * dt`). The plan starts at the latest
commanded pose clipped to the joint bounds and continues from the action for the current time. The new plan
replaces the old one when robotd accepts it. Robotd does not blend chunks, so
without blending a disagreement between consecutive chunks appears as a step,
limited by the per-step speed bound. `blend_steps` (continuous mode, default 0)
eases each new plan off the previous one: its first N targets mix where the previous
plan commands the joints at that time with the new chunk, shifting linearly to the
new chunk, so a replan continues the old motion before following the new plan. With `actions_per_chunk`, a late next chunk leaves the arm in Hold
at the end of the cap rather than continuing open-loop to the end of the chunk.
Execution refuses to start if the cap lasts less than 1.5× the warm inference's
observation age (the error names the smallest workable value), and a run stops after
three consecutive predictions arrive with no actions left to play.

The policy sends structured diagnostics through its `g05-policy` node and mirrors
messages to stderr using Python logging. Events cover startup/shutdown, inference
timing, stale or elapsed predictions, plan publication, failures and the exit Hold
request. Run `robotlog --setup hardware/setups/so101` with diagnostics enabled to
capture these alongside runtime telemetry in MCAP. Diagnostics stay on the node's
creating thread; the inference worker owns only the policy connection.

G0.5 publishes a `PolicyPrediction` on `policy_prediction` for
each completed, decoded inference, including stale/discarded predictions and dry
runs. Each fixed-capacity record contains the original model-coordinate actions,
timestep, input joint state and camera timestamps, robot-coordinate targets,
and the processing outcome. Valid-count fields delimit the populated array entries.
Joint names, camera slot order, mapping and task context are in the `policy_configured`
diagnostic, linked by the prediction run ID. When a plan is constructed,
the record includes its full waypoints and sequence, even in dry-run mode.
The prediction `seq` matches diagnostic `prediction_seq` within the policy run;
the constructed plan sequence links to the published `plan` stream.

The setup's `[robotlog].topics` must include `policy_prediction`; it is enabled in
the default configuration and the example setup. Start the recorder before the
policy. G0.5 no longer writes JSONL or accepts `--log`: MCAP is the recording
output. Continuous commanded/measured state comes from the recorder's `state`
subscription. Camera images are not recorded yet. An inference abandoned during
shutdown, or a malformed response rejected by the protocol decoder, has diagnostic
events but no decoded prediction payload. Transport buffers are bounded, so
recording statistics must be checked for losses.
