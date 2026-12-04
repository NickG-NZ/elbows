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
  our PolicyClient. No robot connection or motion. Local protocol suite: 16 tests
  passed, including secure endpoint credential scoping.

Outstanding live validation:
- Cameras are configured by stable IDs and both feeds were verified responsive.
- Checkpoint access is blocked: anonymous download returned HTTP 401; no
  `HF_TOKEN` was available in Doppler and no existing Modal secret held it.
  User was asked to accept Hugging Face access and add the token to Doppler.
  Weights have not been loaded and inference has not been validated yet.
- Calibrate model coordinates against our URDF-aligned radians, including
  gripper scaling. The example mapping is illustrative and verified=false.
- Measure warmed inference plus network latency against the 450 ms client and
  500 ms robotd age limits. Do not relabel timestamps to hide slow inference.
- Evaluate chunk duration / replanning cadence before continuous manipulation.
  Inference now overlaps execution (`replan_lead`). Elapsed actions are skipped by
  timestamp. Chunk switches are unblended until robotd implements plan blending.
  Consider real-time chunking (conditioning the new chunk on the committed prefix)
  if switches are jerky.

Deployment: `elbows-g05` in Modal workspace `nick-3`, environment `main`.
WebSocket URL: `wss://nick-3--elbows-g05-serve.us-east.modal.run`.
Deployment succeeded and unauthenticated requests return HTTP 401. It is not
inference-ready until `--download-only` succeeds and `g05_smoke` passes.
