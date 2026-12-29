# Node diagnostics and recordings

`robotlog` records a robot's joint state, plans, status and node diagnostics into one MCAP file.
It runs on the robot host as a separate `rt-node` process; its background writer performs JSON
serialization, Zstd compression, indexing and file I/O. Robotd and policies never wait for its disk.

Hardware runs of `so101-joint-speed --execute` launch this recorder with the move's
setup and print the MCAP path before publishing the plan.

To start a local SO-101 session from the repository root, run

```sh
uv run robot-launch --setup hardware/setups/so101
```

The launcher waits for robotd to start disabled, then starts robotlog and robotview. Ctrl-C
stops all three and lets robotlog finish the MCAP file. If a process exits, the launcher stops
the others. In a checkout, the launcher builds the three release binaries before startup. Cargo
reuses up-to-date builds. Outside a checkout it uses the shell's PATH. Install the viewer with
`uv tool install rerun-sdk==0.43.2`. The viewer uses the setup's collision URDF by default.
Pass `--urdf PATH` to select a model explicitly.

To record from an already running robotd, launch the recorder separately with the same setup directory.

```sh
cargo run --release --manifest-path elbows_rt/Cargo.toml -p robotlog -- \
  --setup hardware/setups/so101
```

`--setup` accepts a directory or its `setup.toml` and reads `[robotlog]`. The robot's name, which
namespaces its topics, comes from `[robotd] name`; `--robot` overrides it. The recorder generates a unique filename in
`robotlog.output_dir`, resolved relative to the setup directory, and creates the directory if needed.
`--save FILE.mcap` overrides the generated path (relative to the working directory). Without
`--setup`, defaults apply and `--robot` is required. `--check-config` validates settings and exits
without connecting to robotd, creating recording directories, or accessing hardware.

The setup section controls the settings below; the example rig shows every field:

```toml
[robotlog]
output_dir = "recordings"
endpoint = "tcp/127.0.0.1:7447"
topics = ["state", "plan", "status", "policy_prediction"]
diagnostics = true
cameras = []
lidars = []
writer_queue_capacity = 4096
diagnostic_queue_capacity = 1024
poll_interval_ms = 1
flush_interval_ms = 1000
chunk_size_bytes = 1048576
compression = "zstd"

[robotlog.buffers]
state = 256
plan = 64
status = 64
policy_prediction = 64
scan = 32
```

`endpoint` selects the local robotd control plane while telemetry remains on shared memory.
`topics` can select any subset of state, plan, status and policy_prediction; diagnostics can be toggled independently.
`lidars` lists the lidars to record by device name (default: none); one that robotd isn't running is an error.
`compression` accepts `zstd` or `none`. Queue capacities, intervals and chunk size must be positive;
per-topic depths cannot exceed their reserved maxima. Unknown settings, duplicate/unsupported topics,
and nonempty `cameras` lists are errors. Camera recording is not yet implemented. These settings
configure an explicitly launched recorder; robotd does not start it automatically.

Ctrl-C or SIGTERM finishes the recording, drains the writer queue, writes indexes, flushes and syncs
the file. `--duration 30` stops after 30 seconds. An existing output file is never overwritten.
The recorder calls `describe` to capture robot metadata; it never enables or commands hardware.
It reports disk failures and prints capture/loss statistics on exit. An abrupt process termination
can leave an incomplete file; completed chunks are flushed at the configured interval (one second by default) while the writer
is making progress, but only normal shutdown writes the final summary and syncs the file.

## Emit diagnostics

Rust, from a non-RT thread:

```rust,ignore
use rt_node::Severity;
use serde_json::json;

node.log(
    Severity::Warn,
    "policy.inference",
    "Inference completed late",
    json!({"duration_ms": 182, "prediction_seq": 42}).as_object().unwrap().clone(),
)?;
```

Python:

```python
node.log(
    "warn", "Inference completed late", target="policy.inference", fields={"duration_ms": 182, "prediction_seq": 42}
)
```

For Python's standard logging API:

```python
import logging
from elbows_rt.logging import NodeHandler

logger = logging.getLogger("policy.inference")
logger.addHandler(NodeHandler(node))
logger.setLevel(logging.INFO)
logger.info("Inference completed", extra={"fields": {"duration_ms": 182}})
```

`NodeHandler` must run on the node's creating thread, like the other Python node APIs. It preserves
formatted messages, source location and exception text; it does not install a global handler or
change existing stderr output. Rust callers use `Node::log` directly; there is no global tracing
subscriber installed by `Node`. Diagnostic APIs allocate and serialize and must not run on the RT
thread. Robotd's supervisor converts its RT events to diagnostics and retains its terminal output.

Each version-1 diagnostic contains:

- Robot name, node name, and node instance (the Zenoh session ID used in presence announcements).
- A sequence starting at one and increasing for every attempted publication.
- Unix nanoseconds and the emitting host's monotonic nanoseconds.
- Severity (`trace`, `debug`, `info`, `warn`, `error`), target/module, message and a JSON fields object.

Events use `elbows/<robot>/diagnostics/<node>/<instance>` over Zenoh. The recorder subscribes to the
namespace wildcard, including nodes that start later. Both local and remote nodes use this path;
robotd's fixed-layout topic bridge is not involved. Events are limited to 64 KiB encoded. Diagnostics
are best-effort: publishing success means transport acceptance, not durable storage. Transport
congestion can drop events, and events emitted before a recorder subscribes are not replayed.
Do not put credentials or other secrets in messages or fields.

## Buffering and loss

State, plan and status topics reserve maximum subscriber capacities of 256, 64 and 64 messages.
Normal subscribers still have a one-message queue. In Rust, use `node.subscriber(&STATE, None)`
for the default or `node.subscriber(&STATE, Some(256))` for an explicit capacity. Python uses
`node.subscriber("state", max_buffer=256)`; omitting `max_buffer` preserves the default.
An explicit capacity makes `wait()` return the oldest unread sample. `latest()` still selects the
newest and `drain()` reads in order. Recording subscribers request the deeper buffers
and drain in order; a full transport buffer drops its oldest message without stalling the publisher.
Rebuild and restart processes together after changes to topic service capacities; an already-running
older shared-memory service may reject the new requested capacity.

By default the recorder has a 1024-event diagnostic input queue and a 4096-message disk-writer queue;
both capacities are configurable in the setup. Full
recorder queues drop new entries and count them. Capture iterations are bounded even if publishers
continue sending. Each recording stores exact local queue losses, invalid diagnostic counts, and
observed sequence gaps/resets. A gap is not necessarily a transport loss (a publisher can skip a
sequence); initial/trailing transport losses cannot always be observed. Status uses decimated robot
cycle numbers, so its sequence jumps are not counted as losses. Gap and queue counters can overlap
and must not be summed into a total loss count. RT-to-supervisor drops are not counted here.

The recorder must run locally: the existing latest-value network bridge can already discard samples
before they reach a remote subscriber. Remote policy diagnostics are still captured through Zenoh.

## File contents and clocks

Channels are `state`, `plan`, `status`, `diagnostics/<node>/<instance>`,
`policy_prediction` and `scan/<device>` for each selected lidar (one message per turn, only the points in use;
a `null` range is a point with no return). Messages are JSON with
embedded JSON Schemas, readable independently of elbows' Rust memory layouts. Joint and waypoint
arrays retain all fixed slots, with `n_joints`/`n` identifying active entries. Non-finite floating-point
values are encoded as `null`. The MCAP sequence field contains the low 32 bits; the JSON retains the
full 64-bit source sequence or cycle.

MCAP `log_time` is the recorder's Unix receipt time. For diagnostics, `publish_time` is the emitting
host's Unix event time. Telemetry does not carry Unix publication time, so its `publish_time` equals
receipt time; measurement/scheduling times remain in the payload in the robot's monotonic domain.
In particular, a plan's `t0_ns` is a scheduled execution time, not its publication time. Run metadata
includes a Unix/monotonic clock anchor on the recorder host. Remote diagnostic monotonic clocks cannot
be compared directly to the robot's clock; cross-host Unix alignment depends on clock synchronization.

`elbows.run` metadata includes the run ID, robot description, effective recorder settings, start clocks and format version.
`elbows.recording_stats` contains final counters and the number of messages written. The current
recorder covers diagnostics, state, plans, status, policy predictions and lidar scans. Cameras are not
recorded yet; Rerun recordings remain separate. G0.5 uses the MCAP streams rather than JSONL.
`elbows-learn latency FILE.mcap` reports each plan's latency from these streams
(see `docs/policy-deployment.md`).

## Policy predictions

`policy_prediction` is a normal fixed-layout topic, with one publisher per robot, like `plan`.
Rust uses `node.publisher(&POLICY_PREDICTION)` and `node.subscriber(&POLICY_PREDICTION, Some(64))`.
Python uses `node.publisher("policy_prediction")` and
`node.subscriber("policy_prediction", max_buffer=64)`. There are no policy-specific Node methods.

`PolicyPrediction` reserves `MAX_WAYPOINTS` (64) rows and `MAX_JOINTS` (64) columns for raw
model actions and mapped robot targets. Explicit counts select the valid entries; unused slots
are zero. It also stores input joint state, up to eight camera timestamps, a run ID, sequence,
observation/receipt timestamps, timestep and outcome. The embedded `Plan` has `n = 0` when absent;
a dry-run plan is recorded here without publishing a command. Python publication rejects oversized,
ragged or nonfinite input rather than truncating it. Outcome codes are 0 invalid, 1 stale,
2 elapsed, 3 dry-run, and 4 published (publication does not imply robotd accepted it).

G0.5's `policy_configured` diagnostic supplies model/robot joint order, camera slot order,
affine mapping and task text, linked by `prediction_run_id`. Camera timestamp slots use sorted
model camera-slot names. Numeric prediction arrays remain data, not diagnostics.

`robotlog.buffers.policy_prediction` defaults to 64. As with other shared-memory topics, overflow
drops the oldest unread sample. The recorder tracks observed sequence gaps per run and disk-writer
drops; initial/trailing loss is not always observable. Record locally and start the recorder before
the policy. MCAP uses receipt time; the prediction's payload timestamps use the robot monotonic clock.
