//! What a cyclic device exchanges with the RT loop, separate from when (every cycle). Modelled on
//! ros2_control's hardware interfaces:
//!
//! - **Joints.** Per joint, the quantities the device measures ([`JointInterfaces::state`]) and the
//!   command modes it accepts ([`JointInterfaces::command`]). A Feetech servo measures position and
//!   takes position; a BLDC drive might measure position, velocity and effort and take any mode,
//!   including impedance (position + velocity + feedforward effort with gains). A read-only device
//!   accepts none.
//! - **Sensors.** Readings that aren't joints (an IMU, a force-torque sensor), declared with a
//!   [`SensorKind`] that fixes their layout.
//!
//! Data moves through buffers the RT loop owns and sizes from these declarations up front, so
//! `read` and `write` never allocate.

/// A quantity measured at a joint. Units: rad, rad/s, N·m for revolute joints (m, m/s, N for
/// prismatic ones).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Quantity {
    Position,
    Velocity,
    Effort,
}

/// How a joint can be commanded.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CommandMode {
    Position,
    Velocity,
    Effort,
    /// Effort = kp·(position − q) + kd·(velocity − q̇) + effort, run by the drive ("MIT mode").
    Impedance,
}

/// One joint a device drives, and what it offers for it. Fixed once the device is open.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JointInterfaces {
    /// As named in the setup's `[robotd] joints`.
    pub joint: String,
    pub state: Vec<Quantity>,
    pub command: Vec<CommandMode>,
}

impl JointInterfaces {
    pub fn measures(&self, q: Quantity) -> bool {
        self.state.contains(&q)
    }

    pub fn accepts(&self, mode: CommandMode) -> bool {
        self.command.contains(&mode)
    }
}

/// One joint's measured state this cycle. Quantities the device doesn't measure are NaN.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JointReading {
    pub position: f32,
    pub velocity: f32,
    pub effort: f32,
}

impl Default for JointReading {
    fn default() -> Self {
        Self {
            position: f32::NAN,
            velocity: f32::NAN,
            effort: f32::NAN,
        }
    }
}

/// One joint's command this cycle. Which fields matter depends on `mode`; `None` means robotd isn't
/// commanding the joint (disabled): leave it as it is.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct JointCommand {
    pub mode: Option<CommandMode>,
    pub position: f32,
    pub velocity: f32,
    pub effort: f32,
    /// Impedance gains.
    pub kp: f32,
    pub kd: f32,
}

/// A kind of non-joint reading; it fixes how many values a reading has and their order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SensorKind {
    /// Orientation quaternion x, y, z, w; angular velocity x, y, z (rad/s); linear acceleration x,
    /// y, z (m/s²), in the sensor's frame.
    Imu,
    /// Force x, y, z (N); torque x, y, z (N·m), in the sensor's frame.
    Wrench,
}

impl SensorKind {
    pub const fn values(self) -> usize {
        match self {
            Self::Imu => 10,
            Self::Wrench => 6,
        }
    }
}

/// A non-joint sensor on a device.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Sensor {
    /// Unique on the robot, e.g. `base_imu`.
    pub name: String,
    pub kind: SensorKind,
}

/// Where `read` puts this cycle's measurements: one entry per declared joint, and every declared
/// sensor's values back to back, in declaration order.
pub struct Readings<'a> {
    pub joints: &'a mut [JointReading],
    pub sensors: &'a mut [f32],
}
