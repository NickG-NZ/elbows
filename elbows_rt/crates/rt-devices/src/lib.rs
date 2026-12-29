//! Devices: setup files, discovery, the device and transport traits, and drivers, one module per
//! protocol.
//!
//! - [`setup`]: robot setups (`hardware/setups/<setup>/setup.toml`), one `[devices.<name>]` table per device.
//! - [`serial_ports`]: find a serial device's current port from its USB serial number.
//! - [`calibration`]: calibration files (in-situ per rig, characterization per unit).
//! - [`serial`]: a [`Transport`] over a serial port.
//! - [`interfaces`]: what cyclic devices exchange: per-joint state and command interfaces, sensors.
//! - [`feetech`]: Feetech STS servos on a serial bus, position mode.
//! - [`camera`]: USB webcams (UVC), publishing frames.
//! - [`ldrobot`]: LDROBOT 2D lidars on a serial port, publishing scans.
//! - [`open`]: build the driver a setup's device table names (its `driver` key).
//!
//! Two kinds of device, because they relate to the RT loop differently:
//! - [`CyclicDevice`]: on the control bus, exchanged inside every RT cycle at a fixed phase
//!   (servo buses; later EtherCAT drives, force-torque sensors, a sim). What it exchanges it
//!   declares through [`interfaces`]: per-joint state and command interfaces, and sensors.
//! - [`StreamDevice`]: produces data on its own schedule; owns a thread blocking on its fd and
//!   publishes to topics (cameras, IMUs, an INS).
//!
//! Protocols sit on a [`Transport`], so swapping USB serial for CAN or RS-485 doesn't touch them.

use std::io;
use std::sync::atomic::AtomicBool;
use std::time::Duration;

use rt_core::trigger::Tick;

pub use interfaces::{
    CommandMode, JointCommand, JointInterfaces, JointReading, Quantity, Readings, Sensor,
    SensorKind,
};

pub mod calibration;
pub mod camera;
pub mod feetech;
pub mod interfaces;
pub mod ldrobot;
pub mod serial;
pub mod serial_ports;
pub mod setup;

#[derive(Debug, thiserror::Error)]
pub enum DeviceError {
    #[error(transparent)]
    Io(#[from] io::Error),
    #[error("timed out")]
    Timeout,
    #[error("protocol: {0}")]
    Protocol(String),
    /// The device reports a fault of its own (overtemperature, overload, undervoltage, …).
    #[error("device fault: {0}")]
    Fault(String),
    /// A bad reply on the RT path, where errors must not allocate.
    #[error("motor {id}: {problem}")]
    Reply { id: u8, problem: &'static str },
    /// Status flags a motor reported on the RT path (driver-specific meaning).
    #[error("motor {id}: status 0x{flags:02x}")]
    Status { id: u8, flags: u8 },
}

/// A byte link to a bus: USB serial now; SocketCAN or RS-485 later.
pub trait Transport: Send {
    fn write_all(&mut self, buf: &[u8]) -> io::Result<()>;
    /// Fill `buf` exactly, or fail with `TimedOut` after `timeout`.
    fn read_exact_timeout(&mut self, buf: &mut [u8], timeout: Duration) -> io::Result<()>;
    /// Drop any unread input, e.g. after a timeout, so the next reply isn't misaligned.
    fn discard_input(&mut self) -> io::Result<()>;
}

/// A device exchanged inside every RT cycle (a motor bus, a force-torque sensor on the control
/// bus, …). This trait is only the schedule; what the device exchanges it declares through
/// [`joints`](Self::joints) and [`sensors`](Self::sensors) (see [`interfaces`]).
///
/// `start` and `stop` run on the supervisor thread and may block and allocate. `read` and `write`
/// run on the RT thread every cycle: bounded time, no allocation, no logging.
pub trait CyclicDevice: Send {
    fn name(&self) -> &str;
    /// The joints this device drives (named as in `[robotd] joints`) and, for each, what it
    /// measures and which command modes it accepts. Fixed once open; may be empty.
    fn joints(&self) -> &[JointInterfaces];
    /// Non-joint sensors on this device. Fixed once open.
    fn sensors(&self) -> &[Sensor] {
        &[]
    }
    /// Bring-up: connect, ping, configure (limits, gains, return delay), leave torque off.
    fn start(&mut self) -> Result<(), DeviceError>;
    /// This cycle's measurements into `out`, sized from `joints()` and `sensors()`. Quantities a
    /// joint doesn't measure are left NaN. On error, `out` may be partly written.
    fn read(&mut self, tick: &Tick, out: &mut Readings<'_>) -> Result<(), DeviceError>;
    /// Send this cycle's commands, one per joint in `joints()` order. robotd only sends modes the
    /// joint accepts.
    fn write(&mut self, tick: &Tick, commands: &[JointCommand]) -> Result<(), DeviceError>;
    /// Shutdown: bring to a safe state (hold, then torque off where that is safe).
    fn stop(&mut self) -> Result<(), DeviceError>;
    /// Write the settings the device keeps across power cycles (e.g. servo EEPROM) from the setup.
    /// Bring-up only, run by an operator (`robotctl devices configure`), never by robotd, whose
    /// `start` only checks them. Returns what changed, for people. Default: nothing to write.
    fn write_persistent(&mut self) -> Result<Vec<String>, DeviceError> {
        Ok(Vec::new())
    }
}

/// What a stream device publishes, and so on which topic.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StreamKind {
    /// Images on `camera/<device>`.
    Camera,
    /// Laser scans on `scan/<device>`.
    Lidar,
}

/// A device that streams on its own thread and publishes what it reads.
pub trait StreamDevice: Send {
    fn name(&self) -> &str;
    fn kind(&self) -> StreamKind;
    /// Run until `stop` is set or the device fails. Called on the device's own thread, which may
    /// block on the device's fd; publishes through `node`, created on that thread. Stamp each sample
    /// with `CLOCK_MONOTONIC` at capture (or the device's hardware time mapped onto it).
    /// Call `published` after each successfully published sample. The owner uses the first
    /// call as startup readiness and subsequent calls to detect stalled devices.
    fn run(
        &mut self,
        node: &rt_node::Node,
        stop: &AtomicBool,
        published: &dyn Fn(),
    ) -> Result<(), DeviceError>;
}

/// A device as its driver runs it.
pub enum Device {
    /// Exchanged in every RT cycle (motor buses).
    Cyclic(Box<dyn CyclicDevice>),
    /// On its own thread, publishing (cameras, lidars).
    Stream(Box<dyn StreamDevice>),
}

#[derive(Debug, thiserror::Error)]
pub enum OpenError {
    #[error(transparent)]
    Setup(#[from] setup::SetupError),
    #[error(transparent)]
    Calibration(#[from] calibration::CalibrationError),
    #[error(transparent)]
    Port(#[from] serial_ports::PortError),
    #[error("[{device}]: {msg}")]
    Config { device: String, msg: String },
}

/// Every `driver` a setup table can name.
pub const DRIVERS: [&str; 3] = [feetech::DRIVER, camera::DRIVER, ldrobot::DRIVER];

/// The driver for the setup's device table `name`, chosen by its `driver` key. A cyclic device's
/// connection is opened here (e.g. its serial port; call `start` before use); a stream device opens
/// its own, on its thread.
pub fn open(setup: &setup::Setup, name: &str) -> Result<Device, OpenError> {
    let driver = setup
        .device_str(name, "driver")
        .map_err(|_| OpenError::Config {
            device: name.into(),
            msg: format!("set `driver` (known: {DRIVERS:?})"),
        })?;
    match driver {
        feetech::DRIVER => Ok(Device::Cyclic(Box::new(feetech::FeetechBus::open(
            setup, name,
        )?))),
        camera::DRIVER => Ok(Device::Stream(Box::new(camera::Camera::open(setup, name)?))),
        ldrobot::DRIVER => Ok(Device::Stream(Box::new(ldrobot::Lidar::open(setup, name)?))),
        other => Err(OpenError::Config {
            device: name.into(),
            msg: format!("no driver {other:?} (known: {DRIVERS:?})"),
        }),
    }
}
