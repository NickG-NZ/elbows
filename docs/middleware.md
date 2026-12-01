# Robot middleware

Design for our own real-time robot runtime, which will replace lerobot's control loop. It targets
embedded Linux (PREEMPT_RT). The first slice is built in `elbows_rt/` (see Status). It builds on
[`realtime-control.md`](realtime-control.md), which defines the plan format, validation and watchdog.
This doc covers the processes, threads, shared memory, pub/sub and drivers that carry it.

Language: **Rust.** It is memory-safe in a long-running real-time process, cross-compiles to aarch64
with cargo, catches more agent mistakes at compile time, and can be called from Python through PyO3.
Model inference stays in a separate process (Python first, then ONNX Runtime/TensorRT), so the
language choice does not limit which models we can run.

## Processes

```
┌─────────────────────────── robotd (owns all hardware) ───────────────────────────┐
│                                                                                  │
│  driver threads (one per blocking fd)          RT thread (SCHED_FIFO, own core)  │
│  ┌──────────────┐                              every tick:                       │
│  │ camera (later)│──publish──▶ [topics] ──────▶ 1. read inputs (latest / drain)  │
│  │ IMU (later)   │──publish──▶ [topics] ──────▶ 2. state estimation              │
│  └──────────────┘                              3. sample active plan at now      │
│                                                4. low-level control + limits     │
│  cyclic devices (exchanged inside the tick) ◀─▶ 5. bus I/O: servos read/write    │
│  Feetech bus                                   6. publish state, timing          │
│                                                                                  │
│  supervisor thread: setup, health, logging, bridges to other processes           │
└──────────────▲──────────────────────────────────────────────────┬────────────────┘
               │ plan topic (iceoryx2)                            │ state, frames (iceoryx2)
┌──────────────┴──────────────────────────────────────────────────▼────────────────┐
│ policy process (non-RT): obs → action chunk → Plan.  Python first; may be remote. │
└──────────────────────────────────────────────────────────────────────────────────┘
```

- **`robotd` is the only process that touches hardware.** If the policy crashes, restarts or stalls,
  the RT thread holds position and then stops, as `realtime-control.md` describes.
- **The policy process can be replaced.** It reads state and frames and writes plans. It may be
  Python (via bindings to the topic API), Rust with `ort`, or a bridge to a remote GPU.
- Later, drivers we don't trust (vendor camera SDKs) can move to their own processes behind the same
  topic API, without changing the controller.

## The RT thread

### Trigger

```rust
trait Trigger {
    /// Block until the next cycle. Returns the cycle's monotonic timestamp and whether we were late.
    fn wait(&mut self) -> Tick;
}
```

- **`ClockTrigger` is the default.** It uses `clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME)` on an
  absolute deadline (`t_next += period`), so error never accumulates. It never uses wall-clock time.
- **`DeviceTrigger` comes later.** It blocks on an fd such as an INS data-ready GPIO line
  (`gpio-cdev` line events) or a sensor's sample stream, with a timeout of about 1.5 periods. A
  missed trigger is counted, and the cycle falls back to the clock, so a dead sensor can't freeze
  the controller.
- The loop only sees `Tick`. Changing the trigger changes nothing else.

### One cycle

1. **Read inputs** from in-process topics. It takes the latest value for most data and drains every
   queued sample for sensors such as the IMU, because the estimator needs all of them.
2. **State estimation.** This starts as joint positions/velocities from the servos. IMU fusion comes later.
3. **Sample the plan** at the tick time (`t0 + k·dt` interpolation, blending, expiry).
4. **Low-level control**, then limits, then the safety check (watchdog, joint/velocity limits).
5. **Cyclic bus I/O:** write commands and read servo state.
6. **Publish** state, commands and cycle timing (start, end, overrun) without blocking.

### Real-time rules

- PREEMPT_RT kernel (mainline since 6.12), `isolcpus`/`nohz_full` on the RT core, `SCHED_FIFO`,
  `mlockall(MCL_CURRENT | MCL_FUTURE)`, and a prefaulted stack.
- **The RT thread does not allocate, take locks, make syscalls other than the bus fd and the
  trigger, or log.** Enforce this in debug builds with an allocator that panics on allocation in the
  RT thread (e.g. `assert_no_alloc`).
- Overruns are counted and published. N consecutive overruns trigger a protective stop.
- The rate is set in config. USB serial limits us to about 100–500 Hz to start (see Drivers).
- On macOS/dev machines, the same code runs with normal scheduling, for testing and simulation.

## The supervisor thread

The supervisor is `robotd`'s non-RT side and **its only external interface**. It is one
normal-priority thread (the main thread). Its loop waits up to 1 ms for a command, then handles
status, nodes, the bridge and health. Anything that blocks for a long time (disk) gets its own
thread, which the supervisor starts and watches.

```
robotctl / policies / remote tools
        │ Zenoh: services (queries), node presence (liveliness), bridged topics
        ▼
supervisor ── in-process command queue ──▶ RT thread (decides, applies at a cycle boundary)
           ◀── outcomes, status ───────────
```

- **Bring-up, in order:** load the setup, find devices, open transports, ping and configure them
  (limits, gains, servo return delay, torque off), create topics, start driver threads, set up
  the RT thread, then start the loop.
- **Modes:** robotd starts **Disabled** (torque off, once there are drivers). `enable` → Hold at
  the measured pose; a valid plan → Running; the plan ending or `hold` → Hold; `stop` → Disabled.
  Fault (repeated overruns, device error) is latched until restart. Commands arrive as Zenoh
  service requests; the supervisor forwards them in-process, the RT thread applies or refuses them at a cycle
  boundary, and its verdict is the reply.
- **Nodes:** every node that takes part in topics or services over the network announces itself
  (a Zenoh liveliness token). The supervisor lists them in `status` and logs the moment one
  disappears (clean exit, crash or network loss).
- **Health:** heartbeats from each driver thread, device status flags (overtemperature, overload,
  voltage), cycle timing, queue drop counters, USB unplug events, board temperature and throttling.
  It escalates in stages: warn, then degrade, then fault.
- **Driver lifecycle:** it restarts failed `StreamDevice`s with backoff. A failed `CyclicDevice`
  means Fault, because it can't be swapped out under the running loop.
- **Recording:** a logger thread drains the telemetry and state queues to disk (MCAP, which
  Foxglove can open). This is also the source of episodes for `elbows_learn`.
- **Bridge:** `state` and `status` out to Zenoh; `plan` in from a remote policy (see Messaging).
- **Shutdown:** on `SIGINT`/`SIGTERM` it requests a stop, waits for Hold, turns torque off, joins
  threads and releases its topics.
- **systemd watchdog:** it sends `WATCHDOG=1` only while the RT heartbeat is advancing, so systemd
  restarts a hung `robotd`.
- **Operator CLI:** `robotctl --robot NAME status|enable|hold|stop`, over Zenoh like any other
  client. Without Zenoh, `SIGTERM` (or `systemctl stop`) still stops robotd cleanly; real safety
  is the RT watchdog and the hardware e-stop, not any command path.
- **RT stall:** if the RT heartbeat stops, the supervisor logs it and refuses commands. Not yet:
  feeding the systemd watchdog only while the heartbeat advances.

**The supervisor requests and the RT thread decides.** Safety never depends on the supervisor. If it
hangs or dies, the RT thread still enforces limits and holds, then stops when plans go stale. The
RT thread can always enter Stop by itself.

## Messaging

**Decision: iceoryx2 carries all messaging on the robot's host, including in the RT loop.** These
are research robots, so a well-designed dependency in the RT path is acceptable. In exchange we get
zero-copy pub/sub with fan-out to several subscribers, discovery, events and dead-process cleanup,
instead of writing them ourselves.

- **Between processes:** the `ipc` service variant (shared memory).
- **Between threads in `robotd`:** also `ipc` for now, so tools like `robotctl` can read the same
  topics. iceoryx2's `local` variant (process memory, same API) is there if we need it.
- **Off the host, and the control plane:** Zenoh (see below).

### Our layer on top

Topics and services are declared in `rt-core`; every process uses them through a `Node` (`rt-node`,
below). Nothing outside the backends imports iceoryx2 or Zenoh.

```rust
// Declared once in code, next to the message types. Name, type and pattern travel together.
pub const PLAN:   Topic<Plan>     = Topic::latest("plan");
pub const STATE:  Topic<JointState> = Topic::latest("state");
pub const EVENTS: Topic<Event>    = Topic::queue("events", 64);

let pub_ = node.publisher(&STATE)?;           // created at setup: all memory allocated here
pub_.publish(&state)?;                        // in the loop: no allocation, never blocks
let plans = node.subscriber(&PLAN)?;
if let Some(p) = plans.latest()? { ... }      // RT side: poll once per cycle
sub.drain(|sample| est.update(sample))?;      // queues: every unread sample, in order
```

- **Topics are defined in code** (a `topics` module beside the messages), so a wrong name or type
  is a compile error. The Python bindings expose the same constants.
- **The setup file holds the deployment:**
  - the robot namespace (`so101/plan`), so two robots on one host never collide;
  - device instance names (`[imu_wrist]` gives `imu_wrist/sample`; the type is fixed by the driver);
  - rates and buffer depths;
  - which topics are bridged off the host and which are recorded.
- No runtime remapping: we control both ends.
- If a language other than Rust or Python ever needs the messages, move them to a schema file and
  generate code per language (as PX4 does with `.msg` files).

### Patterns

| Data | Pattern | Why |
|---|---|---|
| Plan (policy → RT) | Latest | Only the newest matters; it is time-indexed |
| Robot state (RT → policy, logger, viewer) | Latest | Each subscriber wants the current state |
| IMU / INS samples (driver → RT) | Queue (oldest dropped when full) | The estimator needs every sample in order |
| Camera frames | Latest, zero-copy | Large; stale frames are worthless |
| Commands/events (enable, mode, stop request) | Queue, never silently dropped | Each one must be handled |
| Telemetry, logs, cycle timing | Queue, overflow counted | Must never block the RT thread |

How `rt-ipc` maps these onto iceoryx2 (0.10), checked against its source and tested:

- Every topic: safe overflow on (a full subscriber buffer drops its oldest sample), publisher
  backpressure `DiscardData`, so **publishing never blocks** on a stalled subscriber. One publisher
  (`max_publishers(1)` enforces single writer), up to 8 subscribers, each with its own buffer.
- "Latest": subscriber buffer of 1 plus history of 1, so a late subscriber gets the last value.
- "Queue": subscriber buffer of `depth`, no history. Drops are not counted yet.
- Ports on the `ipc` variant use no locks (single-threaded policy), so they are `!Send`: each thread
  creates its own node and ports during setup. The RT thread creates its own before the loop.
- `publish` and `receive` don't allocate. They may make syscalls when a peer connects or
  disconnects. Accepted for research robots; measure on the target.

### Plans are latest-value, not a queue

A queue is the wrong shape for plans. It delivers every chunk in order, but a newer plan always
supersedes an older one. If the policy produces two plans while the controller is busy, we want the
second, not both.

- **Plans expire by time, not because a buffer fills up.** Each plan covers `[t0, t0 + n·dt]`. Past
  waypoints are skipped. Past the end, the controller holds. A plan is also rejected if its
  `obs_stamp_ns` is too old, because it was computed from stale state.
- **Plan contents are untrusted input.** The RT side copies each plan out and validates it
  (`n ≤ MAX_WAYPOINTS`, the robot's joint count, finite values, limits, jumps) before using it, as `realtime-control.md` describes.
- Messages are `#[repr(C)]` with fixed-size arrays and no pointers, `Vec` or `String`, and
  implement iceoryx2's zero-copy marker trait.
- **No robot is built in.** Joint arrays have a fixed capacity (`MAX_JOINTS` = 64) and each message
  carries `n_joints`; unused slots are zero. The robot's joints, their order and limits come from
  its setup file (`[robotd] joints`), so another robot is a new setup, not new code.

### Liveness

- **Message timestamps decide safety.** Every message carries a `CLOCK_MONOTONIC` stamp. The RT
  thread judges the policy only by whether fresh, valid plans arrive. It doesn't care whether the
  policy crashed, hung or is slow: it holds either way.
- **iceoryx2 cleans up dead nodes** when another node is created or a topic is opened. Tested: after
  a policy is SIGKILLed, a new one can take the single plan-publisher slot. A second `robotd` for the
  same robot is refused (the state topic already has its publisher). Zenoh liveliness gives prompt
  disconnect events for clients connected through it. Not yet tested: `robotd` restarting under a
  running policy.
- **The RT thread creates its ports and locks memory before the loop starts.** Nothing is created or
  connected inside the loop.

### Nodes: one API on the robot and off it (`rt-node`)

A `Node` is one participant in a robot's messaging: it publishes and subscribes to topics and calls
or serves services. Its `Link` picks the transport; the code using it is the same either way.

```rust
let node = Node::new("so101", "policy", Link::Remote("tcp/10.0.0.5:7447".into()))?; // or Link::Local
let plans = node.publisher(&PLAN)?;
let state = node.subscriber(&STATE)?;
node.call(&ENABLE, &())?;
```

| | topics | services |
|---|---|---|
| `Link::Local` (on the robot) | iceoryx2 (`rt-ipc`), zero-copy | Zenoh to robotd on this host |
| `Link::Remote` (another machine) | Zenoh (`rt-net`), bridged to local topics by robotd | Zenoh to robotd at the endpoint |

- `Publisher<T>`/`Subscriber<T>` are enums over the two backends: one branch per call. A local
  node's ports are always the iceoryx2 variant, which never allocates or blocks, so the RT thread
  uses a local node like any other process.
- The network opens on first use: a local node that only uses topics (the RT thread) never touches
  it. Taking part in topics or services over the network announces the node (`robotctl status`
  lists it); only calling services doesn't.
- `node.server()` gives a `Server` for services this node provides; robotd's supervisor serves
  `status`, `enable`, `hold` and `stop`. **Each service has one owner:** registering claims the
  service's key and fails if another live node holds it, so a call always reaches exactly one
  node. The claim lapses when its owner dies.
- The backends' own types (`IpcNode`, `NetPublisher`, …) are for bridges and tests.

### Zenoh: the control plane and off-host topics (`rt-net`)

**Decision: Zenoh is robotd's control plane, locally and remotely, and carries every topic that
leaves the host.** One mechanism serves `robotctl`, local policies and remote ones. robotd listens
on explicit endpoints (`[robotd.net] listen`, default `tcp/127.0.0.1:7447`; `tcp/0.0.0.0:7447` to
accept other machines). Multicast discovery is off. Zenoh's synchronous API only; no async runtime
in our code.

**The transport is generic; message-specific behaviour is declared and registered.**

- **Declarations** live in `rt-core`: topics (`Topic<T>`, name + type + pattern) and services
  (`Service<Req, Resp>`, name + request + response types). `topics::visit_all` lists every topic
  with its type, so code can act on topics chosen by name at runtime.
- **`rt-net`** knows no particular message: `NetPublisher<T>`/`NetSubscriber<T>` for any topic, a
  `Server<Ctx>` (`server.rs`) that serves the services it has handlers for (`server.handle(&ENABLE,
  |ctx, req| …)`), one key each, and `call(&service, &req)` (`client.rs`) for callers.
- **Encoding is a per-topic `Codec`.** Topics default to `Raw`: the message's own `#[repr(C)]`
  bytes, prefixed by its versioned type name (`elbows.Plan/1`), little-endian. A peer built from a
  different layout is refused, not misread; a test snapshots every message's layout so a change
  forces a version bump. Services use `Json` (readable; easy from Python and the shell). A topic
  that must reach clients in other languages can switch to a schema codec (protobuf) on its own.
- **Nothing blocks Zenoh.** Each subscriber has a ring buffer sized by the topic's pattern (1 for
  `Latest`, `depth` for `Queue`) that drops its oldest when full, as iceoryx2 does. A subscriber that
  stops reading loses messages; it never stalls the session. Node presence events and pending
  service requests are bounded the same way. Unlike iceoryx2, a late subscriber doesn't yet get the
  last value, and one publisher per topic isn't enforced over Zenoh.
- **The bridge** (in robotd's supervisor) is a list of generic routes. The setup file picks the
  topics: `[robotd.net] out = ["state", "status"]`, `in = ["plan"]` (the defaults); unknown names
  or a topic in both lists are refused at startup. Local topics have one publisher, so an inbound
  route claims it only while remote messages arrive and releases it after 1 s idle: exactly one
  publisher (local or remote) drives a topic at a time.
- **The RT thread is the exception:** it polls its topics at a fixed point in each cycle rather than
  having handlers called on it, so its timing stays deterministic. Handlers are for non-RT code.

```text
elbows/<robot>/topic/<name>        topics, encoded by their Codec
elbows/<robot>/srv/<name>          services: JSON request → JSON response; the owner's liveliness token
elbows/<robot>/node/<name>/<id>    liveliness token of each node on the network
```

A remote policy's plan times are on the robot's clock: it estimates "now" as the last state's stamp
plus the time since it arrived. **Not yet:** access control (TLS, ACLs) for endpoints exposed beyond
localhost; Python clients.

### First prototype

Before this decision, `rt-ipc` was a hand-written latest-value triple buffer and SPSC ring in shared
memory, one writer and one reader each. It was replaced before being committed, because it had no
fan-out, discovery or dead-process cleanup.

## Drivers

Two kinds of device, because they relate to the loop differently:

```rust
/// On the control bus; exchanged inside the RT cycle, at a fixed phase each tick. Only the
/// schedule: what it exchanges, it declares.
trait CyclicDevice {
    fn joints(&self) -> &[JointInterfaces];  // per joint: quantities measured, command modes accepted
    fn sensors(&self) -> &[Sensor];          // non-joint readings (IMU, wrench), default none
    fn read(&mut self, tick: &Tick, out: &mut Readings) -> Result<(), DeviceError>;
    fn write(&mut self, tick: &Tick, commands: &[JointCommand]) -> Result<(), DeviceError>;
}

/// Streams on its own; owns a thread blocking on its fd and publishes to topics.
trait StreamDevice: Send {
    fn run(&mut self, node: &Node, stop: &AtomicBool) -> Result<(), DeviceError>;
}
```

- **What a cyclic device exchanges is declared, not assumed** (`rt_devices::interfaces`, after
  ros2_control's hardware interfaces). Per joint it lists the quantities it measures (position,
  velocity, effort) and the command modes it accepts (position, velocity, effort, impedance:
  position + velocity + feedforward effort with kp/kd). A servo bus measures and takes position; a
  BLDC drive might take impedance; a read-only device takes nothing; a force-torque sensor has no
  joints, only a `Sensor`. robotd sizes the read and command buffers from these declarations up
  front, requires position to be measured for every joint, and enables only if every joint accepts
  the mode its controller runs (position, for now). It commands only between `enable` and `stop`.
  Messages (`JointState`, `Plan`) still carry positions only; velocity, effort and other command
  modes reach them when the first such actuator does.
- **Transports are separate from protocols.** Use a `Transport` trait (USB serial now, SocketCAN,
  RS-485 or EtherCAT later) beneath a protocol driver (Feetech now). Swapping the bus adapter then
  doesn't mean rewriting the servo driver.
- **Feetech servos (first driver)** are a `CyclicDevice`. Each tick does one sync-read of every
  position (read-only so far: it measures position and accepts no command); writing will add one
  sync-write of all goal positions. See First hardware below.
- **Cameras and IMUs (later)** are `StreamDevice`s. Each gets one thread per blocking fd at a
  priority set in config. They stamp each sample with `CLOCK_MONOTONIC` at capture (or with the
  device's hardware timestamp, mapped to it) and publish. An INS can also provide the
  `DeviceTrigger`.
- **Configuration** comes from the robot's `hardware/setups/<setup>/setup.toml` (one table per device),
  shared by `robotd`, `robotctl` and calibration tools. `rt-devices` finds a device's port from its
  USB serial number (`robotctl devices list/port`).
- **A sim device** (later) implements `CyclicDevice` by stepping MuJoCo. The same loop, timing and
  policy interface can then run against `elbows_sim` before touching hardware.

## First hardware: SO-101 on the Waveshare bus adapter

The SO-101 uses Feetech STS3215 servos on a Waveshare Bus Servo Adapter (A). These specs come from
memory and must be checked on the hardware.

- **The adapter is a plain bridge with no MCU.** It has a WCH CH343 USB-serial chip (USB-C, the
  `cdc_acm` driver, `/dev/ttyACM*`) and a half-duplex TTL line driver, at up to 1 Mbaud. All
  control runs in `robotd`.
- **Timing:** on the wire, a 6-servo sync-write plus a sync-read takes well under 1 ms at 1 Mbaud.
  USB full-speed transfers dominate, at roughly 1 ms or more each way, which puts a realistic
  ceiling around 200–300 Hz. lerobot runs at 30 Hz. Measure the round trip on the target board
  before fixing the rate.
- **Bring-up sets the STS return delay to 0.** The default is about 500 µs per reply.
- **No safety below `robotd`.** As far as we know, neither the adapter nor the STS3215 has a
  communication timeout, so if `robotd` dies the servos hold their last goal with torque on. **The
  e-stop must cut servo power** (a switch or relay on the adapter's DC input). Longer term, put our
  own MCU board between the PC and the bus. It can run a comms watchdog and a deterministic inner
  loop, and talk to the host over CAN or Ethernet.

## Proposed layout

```
elbows_rt/                 Cargo workspace
  crates/
    rt-core/               Tick, Trigger, RT thread setup, timing stats
    rt-node/               Node: topics and services on the robot or off it (the API everyone uses)
    rt-ipc/                backend: topics over iceoryx2 (declared in rt-core)
    rt-net/                backend: Zenoh services, node presence, off-host topics
    rt-devices/            setup files, discovery, calibration; device traits; drivers per device
    robotd/                the main binary: config → devices → RT loop → supervisor
    robotctl/              operator CLI
    rt-py/                 (planned) Python bindings over rt-node
```

## Status

Built in `elbows_rt/` and tested on macOS (no RT scheduling there), not yet on the robot:

- `rt-ipc`: typed topics over iceoryx2 (fan-out, history, drop-oldest, single publisher; tested).
- `rt-core`: messages and topic declarations, `ClockTrigger`, RT thread setup, cycle stats, plan
  validation and sampling.
- `rt-net`: generic Zenoh pub/sub, service server (one owner per service) and client, node
  presence, codecs (raw with layout versions, JSON).
- `rt-node`: `Node` over both, local and remote (tested both ways). Big messages (camera frames)
  are written and read in place in shared memory (`publish_with`, `latest_with`).
- `rt-devices`: setup files, serial-port discovery, calibration files (`<device>_calib.toml`), the
  device traits, and drivers chosen by each table's `driver`: `feetech` (cyclic; configures the
  servos and reads calibrated angles, read-only so far) and `uvc` (stream; webcams publishing RGB
  frames on `camera/<device>`, local only).
- `robotd`: supervisor (services incl. `describe`, node presence, bridge, stall detection,
  signals) plus the RT loop with modes, following plans; `[robotd] devices` runs motor buses in the
  loop and cameras on threads of their own. Read-only devices make it observe only (`enable`
  refused). `plan_demo` (an `rt-node` example) stands in for a policy, locally or remotely
  (`--remote`). `robotctl` sends commands; `robotview` shows the robot, joints and cameras in Rerun.
- Not tested on hardware yet: the Feetech driver and the webcam driver (unit-tested against a
  simulated servo bus; camera listing checked on macOS).
- Tested end to end: starts disabled and refuses plans; `enable` → Hold, then Running on plans;
  `hold`/`stop`; a remote policy over Zenoh drives it through the bridge and shows as a node; a
  local policy is refused while the remote one holds `plan`; killing the remote policy → Hold, the
  node disappears, `plan` is released; an unreachable robot gives a clear error.
- End to end at 500 Hz on a laptop: plans followed with none rejected; Hold when the policy is
  killed; a replacement policy takes over; a second `robotd` is refused. Wake-up latency p99
  < 0.5 ms, max ~2 ms, without RT scheduling.

Next: the Feetech driver, Python clients (topics and Zenoh commands), plan blending, recording, the
systemd watchdog, and the device trigger.

## Open questions

- **Servo-side timeout.** Confirm whether the STS3215 firmware has any communication timeout.
- **Own MCU board** between the PC and the servo bus: when, and which host link (CAN, Ethernet,
  USB).
- **First target board** (Jetson Orin vs a Pi-class board), which sets the kernel and toolchain
  setup.
- **Control mode** for Feetech: position-only to start, or current/torque where the servo supports it.
- **Bring-up order:** whether we build the RT loop against the sim device before the Feetech driver.
