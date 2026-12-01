//! Devices: setup files, discovery, the device and transport traits, and drivers, one module per
//! protocol.
//!
//! - [`setup`]: robot setups (`hardware/setups/<setup>/setup.toml`), one table per device.
//! - [`serial_ports`]: find a serial device's current port from its USB serial number.
//! - [`calibration`]: calibration files (in-situ per rig, characterization per unit).
//! - [`serial`]: a [`Transport`] over a serial port.
//! - [`feetech`]: Feetech STS servos on a serial bus (read-only so far).
//! - [`camera`]: USB webcams (UVC), publishing frames.
//! - [`open`]: build the driver a setup's device table names (its `driver` key).
//!
//! Two kinds of device, because they relate to the RT loop differently:
//! - [`CyclicDevice`]: on the control bus, exchanged inside every RT cycle at a fixed phase
//!   (servo buses; later EtherCAT drives, a sim).
//! - [`StreamDevice`]: produces data on its own schedule; owns a thread blocking on its fd and
//!   publishes to topics (cameras, IMUs, an INS).
//!
//! Protocols sit on a [`Transport`], so swapping USB serial for CAN or RS-485 doesn't touch them.

use std::io;
use std::sync::atomic::AtomicBool;
use std::time::Duration;

use rt_core::trigger::Tick;

pub mod calibration;
pub mod camera;
pub mod feetech;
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

/// A device exchanged inside every RT cycle.
///
/// `start` and `stop` run on the supervisor thread and may block and allocate. `read` and `write`
/// run on the RT thread every cycle: bounded time, no allocation, no logging.
///
/// A device measures (and, unless read-only, commands) some of the robot's joints, named as in the
/// setup's `[robotd] joints`. A robot can spread its joints over several devices (buses).
pub trait CyclicDevice: Send {
    fn name(&self) -> &str;
    /// The robot joints this device drives, in the order of [`positions`](Self::positions).
    fn joints(&self) -> &[String];
    /// Joint positions (rad) from the last successful `read`, in `joints()` order.
    fn positions(&self) -> &[f32];
    /// Whether `write` commands the joints. A read-only device lets robotd observe the robot but
    /// not enable it.
    fn commands_joints(&self) -> bool;
    /// Bring-up: connect, ping, configure (limits, gains, return delay), leave torque off.
    fn start(&mut self) -> Result<(), DeviceError>;
    /// Fill this cycle's measurements.
    fn read(&mut self, tick: &Tick) -> Result<(), DeviceError>;
    /// Send this cycle's commands.
    fn write(&mut self, tick: &Tick) -> Result<(), DeviceError>;
    /// Shutdown: bring to a safe state (hold, then torque off where that is safe).
    fn stop(&mut self) -> Result<(), DeviceError>;
}

/// A device that streams on its own thread and publishes what it reads.
pub trait StreamDevice: Send {
    fn name(&self) -> &str;
    /// Run until `stop` is set or the device fails. Called on the device's own thread, which may
    /// block on the device's fd; publishes through `node`, created on that thread. Stamp each sample
    /// with `CLOCK_MONOTONIC` at capture (or the device's hardware time mapped onto it).
    fn run(&mut self, node: &rt_node::Node, stop: &AtomicBool) -> Result<(), DeviceError>;
}

/// A device as its driver runs it.
pub enum Device {
    /// Exchanged in every RT cycle (motor buses).
    Cyclic(Box<dyn CyclicDevice>),
    /// On its own thread, publishing (cameras).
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
pub const DRIVERS: [&str; 2] = [feetech::DRIVER, camera::DRIVER];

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
        other => Err(OpenError::Config {
            device: name.into(),
            msg: format!("no driver {other:?} (known: {DRIVERS:?})"),
        }),
    }
}
