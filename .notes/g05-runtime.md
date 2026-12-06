# G0.5 runtime bring-up — 2026-12-03

Implemented the robot-host adapter, `elbows-g05`, with a G0.5 WebSocket client,
local camera subscriptions in rt-py, plan publication, and JSONL telemetry.
Usage and contracts: `docs/g05-runtime.md`. Config: `[policies.g05]` in the rig’s `setup.toml`; example in
`hardware/setups/example/setup.toml`. `elbows-g05 --setup` loads it and derives
limits from the same robotd configuration.

Hardware-free checks cover wire serialization, server chunk boundaries, joint
mapping, freshness, bounded plans, dry-run versus execution, and owned camera
pixels after the publisher drops. No hardware was enabled or moved.

Modal server implementation:
- `elbows_learn/deploy/g05_server.py` builds upstream revision
  `89f2322b4ad016e192437adc1a2c253b05bab246` with its frozen uv lockfile in an
  isolated Python 3.10.16 environment (Modal host Python 3.11). CUDA 12.8.1.
  The image build and upstream CLI import check passed. Native dependencies
  include CMake and EGL headers needed by the lockfile's simulation packages.
- Model revision: `OpenGalaxea/G05@e312be81e90c56a55bcb26b57429bd39a335b449`.
  Download only `g05-so101`, shared action tokenizer and processor into the
  `elbows-g05-checkpoints` Modal volume. Upstream SO-101 launcher settings:
  32 served actions, bf16, torch.compile, SDPA, embodiment `so100`.
- Service configured for one A100-80GB, one active WebSocket, five-minute idle
  scale-down, Modal proxy authentication. Proxy credentials created and stored
  directly in Doppler `elbows/dev` as `MODAL_KEY` / `MODAL_SECRET`.
- `g05_smoke.py` checks full action chunks with synthetic observations through
  our PolicyClient. No robot connection or motion. Local protocol suite: 28 tests
  passed, including secure endpoint credential scoping, lossless full-size image
  transport, decompression bounds, legacy/compressed protocols and one-request
  whole chunks through the actual server handler and client.

Live inference verified on 2026-12-03:
- The user granted Hugging Face access and added `HF_TOKEN`. All 12 selected files
  downloaded into the volume. Model log: 946/946 entries loaded, no partial loads.
- Three synthetic chunks each returned finite `[32, 6]` actions through the
  authenticated deployed WebSocket endpoint. Client times: 47.437 s cold,
  4.555 s and 4.507 s warm. Server recompute: 44.540 s cold, 1.675 s and 1.665 s
  warm. These timings exclude initial model loading / connection setup.
- That initial per-step baseline added ~2.9 s per chunk through 32 sequential
  request/response exchanges. It is superseded by the whole-chunk deployment below.
- Modal's 2 MiB message limit initially closed the connection on a raw three-camera
  request. `g05_upstream.py` now advertises a lossless zlib envelope; the client
  compresses only when negotiated. Original observations reach upstream unchanged.
  A retry immediately after rolling deployment reached the previous container;
  confirm `request_encoding=zlib-v1` in the handshake when diagnosing deployment.

Whole-chunk deployment verified on 2026-12-03:
- Handshake now advertises `action_format=chunk-v1`. The wrapper calls upstream
  inference once and drains its cache in-process; one observation produces one
  full `[32, 6]` response. Original model and preprocessing are unchanged. Legacy
  per-step servers remain supported by the client.
- Synthetic test at the agreed working frequency of 15 Hz returned four finite
  chunks. Cold request: 57.096 s total / 56.807 s server. Warm requests:
  2.569 / 2.346 s, 2.511 / 2.328 s, 2.495 / 2.311 s (total / server).
  Connection setup and model loading are excluded. Request compression and
  round-trip overhead totalled 0.18–0.22 s, versus ~2.9 s in the prior protocol.
- The server was slower in this run than the earlier 30 Hz baseline; do not
  attribute that difference to the frequency change without a controlled test.
  Total warm latency still exceeds the ~2.13 s chunk duration at 15 Hz. Continuous
  movement needs further inference/timing work; no hardware execution was tested.
- `g05_smoke --require-chunks` rejects old per-step instances during rolling
  deployment. The smoke frequency defaults to 15 Hz and each result includes
  server processing time, allowing transport to be measured separately.

Outstanding live validation:
- Cameras are configured by stable IDs and both feeds were verified responsive.
- Calibrate model coordinates against our URDF-aligned radians, including
  gripper scaling. The example mapping is illustrative and verified=false.
- Measure real-camera inference and reduce latency against the 450 ms client and
  500 ms robotd age limits. Do not relabel timestamps to hide slow inference.
- Evaluate chunk duration / replanning cadence before continuous manipulation.
  Inference now replans back to back on fresh frames. Elapsed actions are skipped by
  timestamp. Chunk switches are unblended until robotd implements plan blending.
  Consider real-time chunking (conditioning the new chunk on the committed prefix)
  if switches are jerky.

Deployment: `elbows-g05` in Modal workspace `nick-3`, environment `main`.
WebSocket URL: `wss://nick-3--elbows-g05-serve.us-east.modal.run`.
Deployment, checkpoint download and synthetic inference passed. Unauthenticated
requests return HTTP 401. The service scales down after five idle minutes.

Deployment organization — 2026-12-04:
- G0.5 serving, transport and smoke modules moved from `vla/` to `deploy/`,
  alongside the concrete G0.5/SO-101 node. Modal application name and URL remain
  unchanged; deployment from the new entrypoint was verified.
- Then regrouped into `deploy/g05/` (`robotd.py` node, `server.py`, `upstream.py`,
  `protocol.py`, `transport.py`, `smoke.py`, `diagnostics.py`). The Modal image now
  mounts `transport.py`/`upstream.py` under those names in `/opt/elbows/`;
  not yet redeployed from the new path.
- Removed the task-dispatched deployment registry and pose-specific generic
  `TaskController`. Pose code now lives in `So101PoseController`, loaded explicitly
  by `load_so101_pose`. New pose recipes save an explicit deployment contract;
  existing pose checkpoints have a guarded legacy metadata fallback.
- Deployment tests cover unrelated/missing training-task provenance, incompatible
  adapter/dimensions, observation/action equivalence and simulator-free loading.
  Existing recipe, pose deployment and G0.5 tests: 42 passed.
- This refactor does not add dataset/task-mixture training or a universal robot
  adaptation interface. Training mixtures remain separate work.

Inference time breakdown — 2026-12-06:
- The server now returns upstream's per-stage timing (`timing_ms`) and the generated "CoT" text with
  each chunk; elbows-g05 records them in policy predictions and `g05/smoke.py` prints them. The
  smoke test accepts saved camera frames (`--exterior`, `--wrist`) and a model-space `--state`.
- Warm A100 chunk with real rig frames: prefill ~80 ms; CoT stage ~1190 ms; flow matching (10
  steps) ~330 ms; token action decode ~10 ms; server ~1.63 s; client total ~1.9 s (~0.25 s transport).
  Cold first chunk: ~44 s, almost all in prefill (torch.compile).
- For this checkpoint the "CoT" is not reasoning text: it is 36 action tokens
  (`<right_control_0><action3168>…|`). Flow matching attends to them (`action_attend_cot`), so they
  are part of the action prediction, not optional commentary. The separate token action decoder
  finds them already generated and costs ~10 ms; disabling it isn't worth deviating from upstream.
- ~33 ms per generated token and per flow-matching step is far above what a 2B model needs on an
  A100, so decoding is dominated by per-step overhead, not GPU bandwidth or compute. A cheaper GPU
  (L40S, A10G) may be nearly as fast; reducing per-step overhead (CUDA graphs, static KV cache) is
  the larger latency lever. Neither tried yet.
- Tried (2026-12-06): computing upstream's no-repeat-ngram ban on the GPU instead of rebuilding it in
  Python each token. Results matched upstream exactly, but the CoT stage got slower (~1190 → ~1450–1600
  ms), so the ban is not the bottleneck. Reverted. Next: profile one chunk (torch profiler) before
  patching anything else in the decode loop.
- Profiled one warm chunk (2026-12-06; `g05/smoke.py --profile FILE` asks the server to profile the
  next chunk): ~85,400 CUDA kernel launches but only ~433 ms of GPU kernel time. `cudaLaunchKernel` is
  the top CPU cost; Qwen3.5's linear-attention Triton ops (FusedRecurrent, LayerNormGated) and
  ~2,700 `aten::nonzero` calls (each a GPU→CPU sync) follow. No dynamo activity: upstream's
  `torch.compile(policy)` only wraps `forward()`, but inference calls `policy.predict_action`, which
  calls the uncompiled module's `forward`, so the whole model runs eagerly. Decoding is launch-bound:
  ~1,800 kernels per generated token or flow-matching step.
- Speed-up path: capture the per-token decode step (and the flow-matching step) in CUDA graphs. That
  needs fixed shapes: a static KV cache for the full-attention layers (the linear-attention state is
  already fixed-size) and no data-dependent `nonzero` in the step. Expected: GPU-bound at roughly
  433 ms/46 steps ≈ 5–10 ms per step, so a chunk of ~0.4–0.6 s instead of ~1.6 s. Not started.
- Tried (2026-12-06): compiling `model.vlm.forward` and `model.action_expert.forward` (default mode,
  dynamic shapes) in place of upstream's ineffective policy compile. Tokens stayed identical, but it
  was slower: CoT ~1190 → ~1500 ms, flow matching ~330 → ~555 ms, plus ~57 s more at cold start. Likely
  graph breaks at the fla linear-attention ops in every layer, leaving small compiled pieces whose
  guard overhead outweighs fusion. Reverted. Next: capture the decode and flow-matching steps
  directly with torch.cuda.CUDAGraph (no dynamo), which needs a static KV cache and no `nonzero`.
- CUDA-graph decoding (2026-12-06, `deploy/g05/decode_graphs.py`, installed by `upstream.py`):
  upstream's batched decode loop runs (G05Policy turns BAR off at runtime). Each one-token decode step
  is captured once as a CUDA graph over a fixed-size cache (full-attention K/V written at a position
  index, unused slots masked; GatedDeltaNet states in static buffers) and replayed; the end of
  decoding rebuilds upstream's extended cache for flow matching. Per-step snapshot/restore of
  finished rows is skipped when the batch is 1 (exact: nothing is ever finished mid-decode).
  Same container, same frames, alternating chunks: tokens ~1490 → ~265 ms, server total ~2.13 →
  ~0.89 s, first graphed chunk +~0.4 s for capture. Generated tokens identical. With a fixed seed,
  actions differ from upstream's by mean 0.004–0.045° per joint, ≤0.02° over the first 16 steps,
  rising to 0.35° (wrist_flex) by step 32: bf16 rounding, not a cache error.
- Timings vary a lot between containers (the same eager code measured CoT ~930–1500 ms on
  different deployments), so compare versions within one container: `smoke.py
  --alternate-decode-graphs` switches per request; `--seed` and `--print-actions` compare actions.
- Next: the same capture for the 10 flow-matching steps (~330–470 ms now).
- Flow-matching CUDA graphs (2026-12-06): the action-expert forward is captured once per prefix
  length over static copies of the prefix K/V and replayed for the 10 Euler steps. Same container:
  ~460 → ~68 ms. Seeded actions are unchanged relative to decode-only graphs. Module renamed to
  `cuda_graphs.py`; request switch `__cuda_graphs__`, smoke `--alternate-cuda-graphs`.
- Result: warm chunk ~0.43 s on the server (prefill ~100 ms, tokens ~250 ms, flow matching ~68 ms),
  ~0.73 s at the client, down from ~1.6–2.1 s / ~1.9–2.4 s. Cold first chunk ~44 s. The ~0.3 s
  between client and server is now the largest remaining non-model cost (compression, Modal proxy
  round trip). Remaining token time is ~7 ms/step, partly the Python sampling, stop check and mask
  building around each replay. Not yet run on the arm.
- Idle window (2026-12-06): `G05_IDLE_MINUTES` (deploy-time env, default 20, was 5) so a testing
  session doesn't hit cold starts between runs. Cold start is ~1 min: container boot + model load
  before the handshake, then ~44 s first prefill (CUDA library init, fla Triton JIT/autotune). Not
  yet tried: persisting the Triton cache in a Modal volume to shorten the cold start itself.
- GPU trial (2026-12-06): `G05_GPU` (deploy-time env, default A100-80GB). L40S with CUDA graphs:
  server ~0.49 s per warm chunk (A100 ~0.43 s), client ~0.73 s either way; peak GPU memory 11.3 GB
  (mostly weights); actions within 0.05° of the A100's over the played steps. Kept A100 for now.
  Responses now include `peak_gpu_memory_mb`.
- Continuous execution (2026-12-06): continuous mode used to require predictions within the 0.45 s
  observation-age limit, which ~0.73 s inference always exceeded. Both modes now use the prediction
  budget from robotd's plan-age limit (requests still need ≤0.45 s observations), and
  `actions_per_chunk` also caps continuous chunks, counted from the chunk start. Rig switched to
  continuous, actions_per_chunk 24 (1.6 s at 15 Hz), robotd max_obs_age_ms 5000 → 2000 (needs a
  robotd restart). Expect ~11 elapsed actions skipped per chunk and a replan every ~0.75 s. Chunk
  switches are still unblended. Tested hardware-free only; not yet run on the arm.
- First continuous run on the arm (2026-12-06, `so101-1796598582142148000-84591.mcap`): 74 chunks
  over ~47 s, all published; observation age on arrival median 0.65 s (max 0.77), replan every
  ~0.63 s; plans held 12–15 actions, ~10 played before replacement. Chunk switches stepped the
  commanded velocity by median 24–55°/s (max ~74°/s; gripper 115°/s) against a 57°/s limit;
  tracking error p99 9–11° (servos lagging the lurches). G0.5 takes no previous actions
  (`past_action_size: 0`), so consecutive chunks disagree.
- Crossfade (`blend_steps`, continuous only): replaying that run's switches, 3/5/8 steps cut the
  median velocity change to 3–14 / 2–9 / 1–6°/s (max 29 / 19 / 13°/s) at a mean deviation from the
  new chunk of 0.7 / 1.4 / 2.7°. Rig set to 4. If chunks still disagree too much, next is
  RTC-style inpainting of the committed prefix in the flow-matching loop.
