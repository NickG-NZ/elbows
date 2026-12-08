//! The RT thread's cycle. Everything it touches is created before `run` starts, on the RT thread
//! itself (iceoryx2 ports can't move between threads).
//!
//! Talks to the supervisor in-process only, never through the network or topics: mode commands in,
//! outcomes and status out, over SPSC rings allocated up front (`try_pop`/`try_push` never
//! block or allocate).

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use rt_core::msgs::{JointState, Joints, MAX_JOINTS, Mode, Plan, PlanError, Status};
use rt_core::spsc::{SpscConsumer, SpscProducer};
use rt_core::stats::CycleStats;
use rt_core::time::monotonic_ns;
use rt_core::topics::{PLAN, STATE, STATUS};
use rt_core::trigger::Trigger;
use rt_node::{Link, Node, NodeError, Publisher, Subscriber};

use crate::controller::{Controller, ModeCommand, Trip};
use crate::devices::{CONTROL_MODE, Mapped};
use crate::estimator::StateEstimator;
use rt_devices::{DeviceError, JointCommand, Readings};

const STATUS_PERIOD_NS: u64 = 100_000_000;
/// Commands applied per cycle at most, so a flood can't stretch a cycle.
const MAX_COMMANDS_PER_CYCLE: usize = 4;

#[derive(Clone, Copy)]
pub struct CommandRequest {
    pub id: u64,
    pub cmd: ModeCommand,
}

#[derive(Clone, Copy)]
pub struct CommandOutcome {
    pub id: u64,
    pub result: Result<(), &'static str>,
    pub mode: Mode,
}

/// Why the RT loop latched Fault. Built without allocating, on the RT thread.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum FaultCause {
    /// This many cycles in a row started late.
    Overruns { consecutive: u32 },
    /// A safety check on the joints (hold check, tracking error).
    Safety(Trip),
    /// A device's read or write failed. `device` indexes the RT loop's devices.
    Device {
        device: usize,
        op: DeviceOp,
        error: ErrorDetail,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeviceOp {
    Read,
    Write,
}

/// The parts of a `DeviceError` that can be copied out without allocating.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ErrorDetail {
    Reply {
        id: u8,
        problem: &'static str,
    },
    Status {
        id: u8,
        flags: u8,
    },
    Io(std::io::ErrorKind),
    Timeout,
    /// An error with a message (not expected on the RT path).
    Other,
}

impl From<&DeviceError> for ErrorDetail {
    fn from(e: &DeviceError) -> Self {
        match e {
            DeviceError::Reply { id, problem } => Self::Reply { id: *id, problem },
            DeviceError::Status { id, flags } => Self::Status {
                id: *id,
                flags: *flags,
            },
            DeviceError::Io(e) => Self::Io(e.kind()),
            DeviceError::Timeout => Self::Timeout,
            DeviceError::Protocol(_) | DeviceError::Fault(_) => Self::Other,
        }
    }
}

/// The moment the RT loop latched Fault, and why. Sent once per fault.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FaultEvent {
    pub cycle: u64,
    pub cause: FaultCause,
}

impl FaultEvent {
    /// For people: `devices` are the RT loop's device names, `joints` the robot's, in order.
    pub fn describe(&self, devices: &[String], joints: &[String]) -> String {
        let joint = |j: usize| joints.get(j).map_or("?", String::as_str);
        let deg = f32::to_degrees;
        let why = match self.cause {
            FaultCause::Safety(Trip::HoldCheck { joint: j, drift }) => format!(
                "{} drifted {:.1}° while told to hold at enable; torque off. The servo is chasing \
                 a stale target: power-cycle the servos (unplug their supply)",
                joint(j),
                deg(drift)
            ),
            FaultCause::Safety(Trip::Tracking { joint: j, error }) => format!(
                "{} is {:.1}° from its target (collision, too little torque, or ignoring its \
                 goal); entered protective hold",
                joint(j),
                deg(error)
            ),
            FaultCause::Safety(Trip::TrackingLost { joint: j, error }) => format!(
                "{} still {:.1}° from where it was told to hold; torque off: support the robot",
                joint(j),
                deg(error)
            ),
            FaultCause::Overruns { consecutive } => format!(
                "{consecutive} late cycle{} in a row (CPU starved: no RT scheduling, or another \
                 heavy process)",
                if consecutive == 1 { "" } else { "s" }
            ),
            FaultCause::Device { device, op, error } => {
                let name = devices.get(device).map_or("?", String::as_str);
                let op = match op {
                    DeviceOp::Read => "read",
                    DeviceOp::Write => "write",
                };
                let detail = match error {
                    ErrorDetail::Reply { id, problem } => format!("motor {id}: {problem}"),
                    ErrorDetail::Status { id, flags } => {
                        format!("motor {id} reported status 0x{flags:02x}")
                    }
                    ErrorDetail::Io(kind) => format!("I/O error: {kind}"),
                    ErrorDetail::Timeout => "timed out".into(),
                    ErrorDetail::Other => "error".into(),
                };
                format!("[{name}] {op} failed: {detail}")
            }
        };
        format!("cycle {}: {why}", self.cycle)
    }
}

/// Why a plan was rejected, or stopped short. `blocked`: for collisions, the link pair and
/// distance (the supervisor names them).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Rejection {
    pub error: PlanError,
    pub blocked: Option<rt_collision::Blocked>,
}

/// The RT thread's ends of its in-process links to the supervisor.
pub struct SupervisorLink {
    pub commands: SpscConsumer<CommandRequest>,
    pub outcomes: SpscProducer<CommandOutcome>,
    pub status: SpscProducer<Status>,
    /// Why the loop faulted, once per fault.
    pub faults: SpscProducer<FaultEvent>,
    /// Why each plan was rejected or stopped (dropped when the supervisor falls behind).
    pub rejections: SpscProducer<Rejection>,
    /// Last tick index; the supervisor checks that it advances.
    pub heartbeat: Arc<AtomicU64>,
}

pub struct RtLoop {
    trigger: Box<dyn Trigger>,
    devices: Vec<Mapped>,
    /// Measured joint positions, assembled from the devices each cycle.
    measured: Joints,
    /// Measured joint velocities; NaN where no device measures them.
    measured_velocity: Joints,
    estimator: StateEstimator,
    controller: Controller,
    plans: Subscriber<Plan>,
    state: Publisher<JointState>,
    status: Publisher<Status>,
    link: SupervisorLink,
    limits: FaultLimits,
    _node: Node,
}

/// How much trouble the loop rides out before latching Fault.
#[derive(Debug, Clone, Copy)]
pub struct FaultLimits {
    pub max_consecutive_overruns: u32,
    pub max_consecutive_read_errors: u32,
}

impl RtLoop {
    /// Create the RT thread's node and ports. Call on the RT thread, before `run`.
    pub fn new(
        robot: &str,
        trigger: Box<dyn Trigger>,
        devices: Vec<Mapped>,
        estimator: StateEstimator,
        controller: Controller,
        link: SupervisorLink,
        limits: FaultLimits,
    ) -> Result<Self, NodeError> {
        // Local: topics in shared memory. The RT node never opens the network.
        let node = Node::new(robot, "robotd-rt", Link::Local)?;
        Ok(Self {
            plans: node.subscriber(&PLAN, None)?,
            state: node.publisher(&STATE)?,
            status: node.publisher(&STATUS)?,
            trigger,
            devices,
            measured: [0.0; MAX_JOINTS],
            measured_velocity: [f32::NAN; MAX_JOINTS],
            estimator,
            controller,
            link,
            limits,
            _node: node,
        })
    }

    pub fn run(mut self, stop: &AtomicBool) {
        let mut stats = CycleStats::default();
        let mut consecutive_overruns = 0;
        let mut last_status_ns = 0;
        let mut q_prev = self.controller.step(0);
        while !stop.load(Ordering::Relaxed) {
            let tick = self.trigger.wait();
            let now = tick.now_ns;

            // 1. Read inputs. A device whose reads keep failing is the fault's cause.
            let mut failure = None;
            for (i, d) in self.devices.iter_mut().enumerate() {
                let mut out = Readings {
                    joints: &mut d.readings,
                    sensors: &mut d.sensor_values,
                };
                match d.device.read(&tick, &mut out) {
                    Ok(()) => {
                        d.failed_reads = 0;
                        for (&j, r) in d.joints.iter().zip(&d.readings) {
                            self.measured[j] = r.position;
                            self.measured_velocity[j] = r.velocity;
                        }
                    }
                    // A failed read keeps the last good values; too many in a row fault.
                    Err(e) => {
                        d.failed_reads += 1;
                        if d.failed_reads >= self.limits.max_consecutive_read_errors {
                            failure.get_or_insert(FaultCause::Device {
                                device: i,
                                op: DeviceOp::Read,
                                error: ErrorDetail::from(&e),
                            });
                        }
                    }
                }
            }
            // 2. State estimation. No devices: measured = commanded (an ideal servo).
            let positions = if self.devices.is_empty() {
                q_prev
            } else {
                self.measured
            };
            let estimate = self
                .estimator
                .update(now, &positions, &self.measured_velocity);
            let q_meas = estimate.positions;
            self.controller.observe(&q_meas);
            if let Some(trip) = self.controller.supervise(&q_meas, now) {
                let _ = self.link.faults.try_push(FaultEvent {
                    cycle: tick.index,
                    cause: FaultCause::Safety(trip),
                });
            }

            // Mode commands from the supervisor, applied at the cycle boundary. We decide.
            for req in std::iter::from_fn(|| self.link.commands.try_pop().ok())
                .take(MAX_COMMANDS_PER_CYCLE)
            {
                let result = self.controller.command(req.cmd, &q_meas, now);
                let mode = self.controller.mode();
                let _ = self.link.outcomes.try_push(CommandOutcome {
                    id: req.id,
                    result,
                    mode,
                });
            }

            // 3. Take the newest plan, if any, and sample the active one at `now`.
            match self.plans.latest() {
                Ok(Some(plan)) => {
                    if let Err(error) = self.controller.offer(&plan, now) {
                        let blocked = self.controller.take_blocked();
                        let _ = self.link.rejections.try_push(Rejection { error, blocked });
                    }
                }
                Ok(None) => {}
                Err(_) => self.controller.reject(),
            }
            // 4. Low-level control: position targets straight through for now.
            let q_cmd = self.controller.step(now);
            if let Some(blocked) = self.controller.take_blocked() {
                let _ = self.link.rejections.try_push(Rejection {
                    error: PlanError::CollisionStop,
                    blocked: Some(blocked),
                });
            }
            let q_ref = self.controller.reference_at(now);
            q_prev = q_cmd;

            // 5. Bus I/O: position targets while enabled (every joint accepts that mode, or enable
            // was refused); otherwise no command, and devices leave their joints as they are.
            let mode = self.controller.commanding().then_some(CONTROL_MODE);
            for (i, d) in self.devices.iter_mut().enumerate() {
                for (c, &j) in d.commands.iter_mut().zip(&d.joints) {
                    *c = JointCommand {
                        mode,
                        position: q_cmd[j],
                        ..JointCommand::default()
                    };
                }
                if let Err(e) = d.device.write(&tick, &d.commands) {
                    failure.get_or_insert(FaultCause::Device {
                        device: i,
                        op: DeviceOp::Write,
                        error: ErrorDetail::from(&e),
                    });
                }
            }

            // Safety: latched faults.
            consecutive_overruns = if tick.missed > 0 {
                consecutive_overruns + 1
            } else {
                0
            };
            if failure.is_none() && consecutive_overruns >= self.limits.max_consecutive_overruns {
                failure = Some(FaultCause::Overruns {
                    consecutive: consecutive_overruns,
                });
            }
            if let Some(cause) = failure {
                if self.controller.mode() != Mode::Fault {
                    let event = FaultEvent {
                        cycle: tick.index,
                        cause,
                    };
                    let _ = self.link.faults.try_push(event);
                }
                self.controller.fault();
            }

            // 6. Publish.
            let state = JointState {
                stamp_ns: now,
                cycle: tick.index,
                plan_seq: self.controller.plan_seq(),
                mode: self.controller.mode() as u32,
                plans_rejected: self.controller.rejected(),
                n_joints: self.controller.n_joints() as u32,
                _reserved: 0,
                q_cmd,
                q_ref,
                q_meas,
                qd_meas: estimate.velocities,
            };
            let _ = self.state.publish(&state);
            stats.record(tick.latency_ns(), monotonic_ns() - now, tick.missed);
            self.link.heartbeat.store(tick.index, Ordering::Release);
            if now - last_status_ns >= STATUS_PERIOD_NS {
                let status = Status { stats, last: state };
                let _ = self.status.publish(&status);
                let _ = self.link.status.try_push(status);
                last_status_ns = now;
            }
        }
        // Off the clock now: bring the devices to a safe state.
        for d in &mut self.devices {
            let _ = d.device.stop();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn faults_say_why() {
        let names = ["motor_bus".to_string()];
        let read = FaultEvent {
            cycle: 7,
            cause: FaultCause::Device {
                device: 0,
                op: DeviceOp::Read,
                error: ErrorDetail::from(&DeviceError::Reply {
                    id: 3,
                    problem: "no reply (timed out)",
                }),
            },
        };
        assert_eq!(
            read.describe(&names, &[]),
            "cycle 7: [motor_bus] read failed: motor 3: no reply (timed out)"
        );
        let late = FaultEvent {
            cycle: 9,
            cause: FaultCause::Overruns { consecutive: 10 },
        };
        assert!(
            late.describe(&names, &[])
                .starts_with("cycle 9: 10 late cycles in a row")
        );
    }

    #[test]
    fn safety_faults_name_the_joint() {
        let joints = ["pan".to_string(), "lift".to_string()];
        let drift = FaultEvent {
            cycle: 3,
            cause: FaultCause::Safety(Trip::HoldCheck {
                joint: 1,
                drift: 0.1,
            }),
        };
        let why = drift.describe(&[], &joints);
        assert!(why.starts_with("cycle 3: lift drifted 5.7°"), "{why}");
        assert!(why.contains("power-cycle"), "{why}");
    }
}
