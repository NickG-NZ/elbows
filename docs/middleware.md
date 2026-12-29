# Robot middleware

Design of `elbows_rt`, the real-time robot runtime. It targets embedded Linux (PREEMPT_RT) and runs
on macOS for development, without RT scheduling. It builds on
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
│  │ camera        │──publish──▶ [topics] ──────▶ 1. read inputs (latest / drain)  │
│  │ IMU           │──publish──▶ [topics] ──────▶ 2. state estimation              │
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
- Drivers we don't trust (vendor camera SDKs) can move to their own processes behind the same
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
- **`DeviceTrigger` is the alternative.** It blocks on an fd such as an INS data-ready GPIO line
  (`gpio-cdev` line events) or a sensor's sample stream, with a timeout of about 1.5 periods. A
  missed trigger is counted, and the cycle falls back to the clock, so a dead sensor can't freeze
  the controller.
- The loop only sees `Tick`. Changing the trigger changes nothing else.

### One cycle

1. **Read inputs** from in-process topics. It takes the latest value for most data and drains every
   queued sample for sensors such as the IMU, because the estimator needs all of them.
2. **State estimation.** Joint positions/velocities from the devices, fused with IMUs where there are any.
3. **Sample the plan** at the tick time (`t0 + k·dt` interpolation, blending, expiry).
4. **Low-level control**, then limits, then the safety checks: the plan watchdog, joint limits, a
   speed limit on the commanded target, a collision check on the commanded target (capsules per
   link, placed from the URDF), a hold check at `enable` (joints told to stay put must not drift),
   and tracking supervision against the desired joint state. A sustained error holds the
   measured pose, then disables torque if it persists.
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
- **RT–supervisor transport:** five preallocated SPSC rings in `rt-core::spsc` carry commands,
  outcomes, status, faults and plan rejections. Single-item push/pop operations use atomic
  acquire/release handoffs without locks, allocation or wakeups; payloads must be `Copy`.
  A full ring rejects the new message. Commands report busy; outgoing RT messages are currently
  best-effort. The supervisor polls command outcomes at up to 1 ms intervals with a 250 ms
  deadline. Endpoint destruction happens outside the RT cycle because it can free storage.
- **Nodes:** every node that takes part in topics or services over the network announces itself
  (a Zenoh liveliness token). The supervisor lists them in `status` and logs the moment one
  disappears (clean exit, crash or network loss).
- **Health:** heartbeats from each driver thread, device status flags (overtemperature, overload,
  voltage), cycle timing, queue drop counters, USB unplug events, board temperature and throttling.
  It escalates in stages: warn, then degrade, then fault.
- **Required devices:** `[robotd].devices` selects the configured devices to start; other tables
  are inactive. Every selected device must start successfully. Stream startup waits up to 35 s
  for every device to publish a first sample (including camera permission time). A stream error,
  unexpected thread exit, or 2 s without a sample shuts down robotd and returns a failure status.
  RT shutdown stops cyclic devices before stream cleanup; stream cleanup waits at most 1 s so a
  backend blocked in capture cannot prevent process exit. There is no automatic stream restart.
  Cyclic exchange failures use the RT loop's existing fault handling.
- **Recording:** `robotlog` is a separate node on the robot host. It captures state, plans, status
  node diagnostics and policy predictions, with a bounded background writer producing MCAP. See [logging.md](logging.md).
- **Bridge:** `state` and `status` out to Zenoh; `plan` in from a remote policy (see Messaging).
- **Shutdown:** on `SIGINT`/`SIGTERM` it requests a stop, waits for Hold, turns torque off, joins
  threads and releases its topics.
- **systemd watchdog:** it sends `WATCHDOG=1` only while the RT heartbeat is advancing, so systemd
  restarts a hung `robotd`.
- **Operator CLI:** `robotctl --robot NAME status|enable|hold|stop`, over Zenoh like any other
  client. Without Zenoh, `SIGTERM` (or `systemctl stop`) still stops robotd cleanly; real safety
  is the RT watchdog and the hardware e-stop, not any command path.
- **RT stall:** if the RT heartbeat stops, the supervisor logs it and refuses commands.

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
| Robot state (RT → policy, logger, viewer) | Latest by default | Policies/viewers take the newest; recorders request buffered delivery |
| IMU / INS samples (driver → RT) | Queue (oldest dropped when full) | The estimator needs every sample in order |
| Lidar scans (one message per turn) | Latest | Local only, like camera frames |
| Camera frames | Latest, zero-copy | Large; stale frames are worthless |
| Commands/events (enable, mode, stop request) | Queue, never silently dropped | Each one must be handled |
| Telemetry, logs, cycle timing | Queue, overflow counted | Must never block the RT thread |

How `rt-ipc` maps these onto iceoryx2 (0.10), checked against its source and tested:

- Every topic: safe overflow on (a full subscriber buffer drops its oldest sample), publisher
  backpressure `DiscardData`, so **publishing never blocks** on a stalled subscriber. One publisher
  (`max_publishers(1)` enforces single writer), up to 8 subscribers, each with its own buffer.
- "Latest": default subscriber buffer of 1 plus history of 1, so a late subscriber gets the last value.
  `Node::subscriber(topic, Some(capacity))` requests a deeper private buffer, up to `Topic::max_buffer`; it does
  not change other subscribers. State reserves up to 256 samples, plans and status up to 64.
  Both `latest()` and `drain()` read the same queue; the former discards all but its newest value.
- "Queue": subscriber buffer of `depth`, no history. Drops are not counted yet.
- Ports on the `ipc` variant use no locks (single-threaded policy), so they are `!Send`: each thread
  creates its own node and ports during setup. The RT thread creates its own before the loop.
- `publish` and `receive` don't allocate. They may make syscalls when a peer connects or
  disconnects. Accepted for research robots; measure on the target.
- **Waiting:** each topic has a companion iceoryx2 event service under the same name (iceoryx2 keys
  services by name and messaging pattern). Each publisher holds a notifier and notifies after every
  send; each subscriber holds its own listener, so every subscriber waiting on the topic wakes.
  iceoryx2 coalesces: a listener gets one datagram, then nothing more until it clears, so a
  subscriber that never waits costs one datagram ever, and the RT thread sends at most one
  non-blocking datagram per waiting subscriber per publish. A failed notification doesn't fail the
  publish; the waiting subscriber sleeps until its timeout.
- **Samples live in their publisher's shared memory.** When a publisher drops, its subscribers lose
  the samples they hadn't read yet.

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
  disconnect events for clients connected through it.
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

**Waiting, callbacks, or reading when you choose.** The same on either link:

```rust
node.subscribe(&STATE, move |s| { /* plans.publish(…) */ })?;  // callback subscription
node.spin(&stop)?;                                              // run callbacks until `stop` is set

let states = node.subscriber(&STATE)?;                          // or a subscriber of your own:
let state = states.wait(Duration::from_millis(500))?;           // sleeps until the next arrives
let state = states.latest()?;                                   // newest unread, or None at once
```

- `subscriber.wait(timeout)` sleeps until the next message arrives: on a `Latest` topic the newest
  unread, on a `Queue` topic the oldest unread, so repeated calls see each in order. `None` after
  the timeout. Each subscriber wakes on its own, so any number, in any processes, can wait on one
  topic at once. Each transport's own blocking wait does it: a local subscriber sleeps on its
  iceoryx2 listener (above), a network one on its Zenoh ring buffer, which Zenoh's receive thread
  fills. Python's `wait(timeout)` releases the GIL while it sleeps and wakes every 100 ms to check
  for Ctrl-C.

- `node.subscribe` registers a callback. `node.spin` checks every subscription with a non-blocking
  read and runs the callbacks of those with something new: a `Latest` topic's with the newest
  message, a `Queue` topic's with each in order. When none had anything it sleeps `SPIN_PERIOD`
  (1 ms), the most a callback lags its message. `spin_once` does one pass without sleeping, for
  callers with their own loop.
- Each node keeps its subscriptions inside it, and its callbacks run one at a time on the spinning
  thread (nodes are per-thread). A callback can't subscribe or spin on its own node
  (`NodeError::InCallback`); service calls from it are fine, because Zenoh delivers the reply on
  its own threads.
- **Why `spin` polls when `wait` doesn't:** one subscriber waits on its own transport, but a node's
  subscriptions can span both, and neither transport can wake a thread waiting on the other.
  Bridging them would take a wait primitive of our own over both; sleep-polling at 1 ms costs a
  fraction of a percent of a core per spinning thread and no latency a policy notices.
- Python has the same `node.subscribe(topic, callback)`, `node.spin()` and `node.spin_once()`.
  `spin` releases the GIL while it sleeps and stops on Ctrl-C or when a callback raises, re-raising
  its exception.
- The RT thread neither waits nor spins: it reads its topics once per cycle, as below.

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
  `Latest`, `depth` for `Queue`, or an explicit recording capacity) that drops its oldest when full, as iceoryx2 does. A subscriber that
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
plus the time since it arrived.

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
  the mode its controller runs (position). It commands only between `enable` and `stop`.
  Messages (`JointState`, `Plan`) still carry positions only; velocity, effort and other command
  modes reach them when the first such actuator does.
- **Transports are separate from protocols.** Use a `Transport` trait (USB serial, SocketCAN,
  RS-485, EtherCAT) beneath a protocol driver (e.g. Feetech). Swapping the bus adapter then
  doesn't mean rewriting the servo driver.
- **Serial servo buses** (`feetech`) are `CyclicDevice`s. Each tick does one sync-read of every
  position, and commanding adds one sync-write of all goal positions.
- **Cameras (`uvc`) and IMUs** are `StreamDevice`s. Each gets one thread per blocking fd at a
  priority set in config. They stamp each sample with `CLOCK_MONOTONIC` at capture (or with the
  device's hardware timestamp, mapped to it) and publish. An INS can also provide the
  `DeviceTrigger`.
- **Lidars (`ldrobot`)** are `StreamDevice`s on a serial port. Each turn is one `LaserScan` on
  `scan/<device>`: angle, range and intensity per point, the rotation rate, and the time of the first
  point, in the sensor's right-handed frame. Packets with a bad checksum are dropped, and so is the turn
  they were part of. A rig with only sensors sets `joints = []`; robotd then refuses `enable`.
- **Configuration** comes from the robot's `hardware/setups/<setup>/setup.toml` (one
  `[devices.<name>]` table per device), shared by `robotd`, `robotctl` and calibration tools. `rt-devices` finds a device's port from its
  USB serial number (`robotctl devices list/port`).
- **A sim device** can implement `CyclicDevice` by stepping MuJoCo. The same loop, timing and
  policy interface can then run against `elbows_sim` before touching hardware.

## Layout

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
    robotview/             viewer node (Rerun)
```

