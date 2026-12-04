# G0.5 runtime bring-up — 2026-12-03

Implemented the robot-host adapter, `elbows-g05`, with a G0.5 WebSocket client,
local camera subscriptions in rt-py, plan publication, and JSONL telemetry.
Usage and contracts: `docs/g05-runtime.md`. Config: `[policies.g05]` in the rig’s `setup.toml`; example in
`hardware/setups/example/setup.toml`. `elbows-g05 --setup` loads it and derives
limits from the same robotd configuration.

Hardware-free checks cover wire serialization, server chunk boundaries, joint
mapping, freshness, bounded plans, dry-run versus execution, and owned camera
pixels after the publisher drops. No hardware was enabled or moved.

Outstanding live validation:
- User is mounting Logitech scene and Innomaker wrist cameras. Select stable
  device IDs, add UVC tables and robotd.devices entries, then inspect both feeds.
- Confirm gated OpenGalaxea/G05 access and run the upstream GPU server on Modal.
  Upstream revision inspected: 89f2322b4ad016e192437adc1a2c253b05bab246. Its full
  training package currently requires Python 3.10, unlike this repo's >=3.11;
  the client deliberately does not import or install that package. No Modal
  server recipe/build has been validated yet.
- Calibrate model coordinates against our URDF-aligned radians, including
  gripper scaling. The example mapping is illustrative and verified=false.
- Measure warmed inference plus network latency against the 450 ms client and
  500 ms robotd age limits. Do not relabel timestamps to hide slow inference.
- Evaluate chunk duration / replanning cadence before continuous manipulation.
  Current implementation holds between chunks while requesting the next one.
