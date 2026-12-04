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
- `elbows_learn/vla/g05_server.py` builds upstream revision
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
  our PolicyClient. No robot connection or motion. Local protocol suite: 20 tests
  passed, including secure endpoint credential scoping, lossless full-size image
  transport, decompression bounds and both legacy/compressed chunk protocols.

Live inference verified on 2026-12-03:
- The user granted Hugging Face access and added `HF_TOKEN`. All 12 selected files
  downloaded into the volume. Model log: 946/946 entries loaded, no partial loads.
- Three synthetic chunks each returned finite `[32, 6]` actions through the
  authenticated deployed WebSocket endpoint. Client times: 47.437 s cold,
  4.555 s and 4.507 s warm. Server recompute: 44.540 s cold, 1.675 s and 1.665 s
  warm. These timings exclude initial model loading / connection setup.
- Warm model inference alone exceeds the 450 ms client / 500 ms robotd age limits.
  The remaining ~2.9 s per chunk includes 32 sequential request/response exchanges
  across the network. Do not enable robot execution with this latency. Future
  work should return an entire chunk in one exchange and address model latency /
  deployment timing without hiding old observation timestamps.
- Modal's 2 MiB message limit initially closed the connection on a raw three-camera
  request. `g05_upstream.py` now advertises a lossless zlib envelope; the client
  compresses only when negotiated. Original observations reach upstream unchanged.
  A retry immediately after rolling deployment reached the previous container;
  confirm `request_encoding=zlib-v1` in the handshake when diagnosing deployment.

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
