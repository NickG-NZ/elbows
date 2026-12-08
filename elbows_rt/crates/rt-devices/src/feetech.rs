//! Feetech STS servos (e.g. the STS3215) on a half-duplex serial bus, in position mode. Torque stays
//! off until robotd commands the joints (after `enable`), so a disabled robot can be moved by hand.
//!
//! Setup table (`driver = "feetech"`); every key but `driver` and `usb_serial`/`port` is optional:
//!
//! ```toml
//! [devices.motor_bus]
//! driver = "feetech"
//! usb_serial = "5C93150591"   # or port = "/dev/ttyACM0"
//! baud = 1000000
//! timeout_ms = 10             # per-cycle read timeout
//! limit_margin = 30           # goals stay this many steps inside each joint's calibrated range
//! # Servo settings (shown: the defaults). Raw STS3215 register values.
//! # Kept by the servo (EEPROM): checked at start, written only by `robotctl devices configure`.
//! p_gain = 16                 # P_Coefficient. LeRobot's value; the factory 32 is shakier
//! i_gain = 0                  # I_Coefficient
//! d_gain = 32                 # D_Coefficient
//! return_delay = 0            # Return_Delay_Time, in 2 µs: how long a servo waits to reply
//! # Reset at power-up (RAM): written at every start.
//! acceleration = 254          # Acceleration, in 100 steps/s² (a step is 360°/4096); 0 = no ramp
//! max_speed = 0               # Goal_Speed, in steps/s; 0 = the servo's top speed
//! torque_limit = 1000         # Torque_Limit, in 0.1 % of rated torque (1000 = full)
//!
//! [devices.motor_bus.joint.gripper]   # per-joint overrides of the settings
//! p_gain = 8
//! ```
//!
//! Every setting is read first and written only if it differs, then read back. The servo keeps
//! gains, position mode (Operating_Mode 0) and return delay in EEPROM; writing EEPROM while powered
//! has preceded the stale-target failure below, so `start` never does: it refuses to start if one
//! differs, naming each. [`CyclicDevice::write_persistent`] (`robotctl devices configure`) writes
//! them, once at bring-up; power-cycle the servos after. Acceleration, speed and torque limit are
//! RAM, reset at power-up, so `start` writes them every time.
//!
//! Which joints are on the bus, their servo IDs, zero and direction come from the bus's
//! `joint_ranges` calibration (`<setup>/calibration/<device>_calib.toml`, version 4, written
//! by `so101-calibrate` for an SO-101). robotd won't read uncalibrated angles. Joint angle (rad),
//! matching the robot model = direction · wrap(position - sim_center) · 2π / ticks_per_rev, where
//! sim_center is the reading at the model's q = 0 and direction is -1 if the motor turns opposite to
//! the joint's positive (URDF) direction, else +1.
//!
//! **Commanding.** Each cycle with a position command sends every goal in one SYNC WRITE (no
//! replies). Goals are clamped to the calibrated range (`min`..`max`, less `limit_margin`). The
//! first commanded cycle instead writes Goal_Position = present position on every servo and then
//! turns torque on, so nothing jumps; a cycle without a command after commanding turns torque off.
//!
//! STS3215s have been seen ignoring goals written with torque on and driving at full speed toward a
//! stale internal target (after calibration wrote EEPROM while powered; only a power cycle cleared
//! it). robotd catches that for every device, not here: a hold check at `enable` (torque off and
//! fault if a joint drifts while told to stay put) and a tracking-error fault while running (see
//! robotd's `controller`).
//!
//! Protocol: packets `FF FF id len instr params… checksum`, replies `FF FF id len error params…
//! checksum`, checksum = !(id + len + …), values little-endian. Each cycle reads every servo's
//! position and speed (Present_Position and Present_Speed, adjacent registers) with one SYNC READ
//! (one request, one reply per servo, in request order). Both are sign-magnitude, in steps and
//! steps/s; the joint velocity is the speed in rad/s, signed by the joint's direction.

use std::f32::consts::TAU;
use std::time::Duration;

use rt_core::trigger::Tick;
use serde::Deserialize;

use crate::calibration::Calibration;
use crate::serial::SerialTransport;
use crate::setup::Setup;
use crate::{
    CommandMode, CyclicDevice, DeviceError, JointCommand, JointInterfaces, OpenError, Quantity,
    Readings, Transport, serial_ports,
};

/// The `driver` of a Feetech bus's setup table.
pub const DRIVER: &str = "feetech";
/// The calibration this driver needs, and the `[data]` layout version it understands.
pub const CALIBRATION: (&str, u32) = ("joint_ranges", 4);
pub const TICKS_PER_REV: i32 = 4096;

const BROADCAST: u8 = 0xFE;
const PING: u8 = 0x01;
const READ: u8 = 0x02;
const WRITE: u8 = 0x03;
const SYNC_READ: u8 = 0x82;
const SYNC_WRITE: u8 = 0x83;
/// STS control table: (address, bytes). Below address 40 is EEPROM, from 40 on RAM.
const RETURN_DELAY: (u8, u8) = (7, 1);
const P_GAIN: (u8, u8) = (21, 1);
const D_GAIN: (u8, u8) = (22, 1);
const I_GAIN: (u8, u8) = (23, 1);
const HOMING_OFFSET: (u8, u8) = (31, 2);
const OPERATING_MODE: (u8, u8) = (33, 1);
const TORQUE_ENABLE: (u8, u8) = (40, 1);
const ACCELERATION: (u8, u8) = (41, 1);
const GOAL_POSITION: (u8, u8) = (42, 2);
const GOAL_SPEED: (u8, u8) = (46, 2);
const TORQUE_LIMIT: (u8, u8) = (48, 2);
/// 0 lets EEPROM writes persist; set back to 1 after.
const LOCK: (u8, u8) = (55, 1);
const PRESENT_POSITION: (u8, u8) = (56, 2);
const PRESENT_SPEED: (u8, u8) = (58, 2);
/// Present_Position and Present_Speed, read together each cycle.
const PRESENT_STATE: (u8, u8) = (PRESENT_POSITION.0, PRESENT_POSITION.1 + PRESENT_SPEED.1);
const EEPROM_END: u8 = 40;
const POSITION_MODE: u32 = 0;

/// Settings a setup table can give, bus-wide or per joint: (key, register, default, max).
const SETTINGS: [(&str, (u8, u8), u32, u32); 7] = [
    ("p_gain", P_GAIN, 16, 254),
    ("i_gain", I_GAIN, 0, 254),
    ("d_gain", D_GAIN, 32, 254),
    ("acceleration", ACCELERATION, 254, 254),
    ("max_speed", GOAL_SPEED, 0, 32767),
    ("torque_limit", TORQUE_LIMIT, 1000, 1000),
    ("return_delay", RETURN_DELAY, 0, 254),
];
/// What a bus's setup table says, checked.
struct BusConfig {
    timeout: Duration,
    margin: i32,
    sign: Vec<f32>,
    settings: Vec<Vec<Setting>>,
}

/// A register `start` sets: (setup key, register, value).
type Setting = (&'static str, (u8, u8), u32);

/// The other keys of the bus's table (`motors` is read by `so101-calibrate`).
const BUS_KEYS: [&str; 8] = [
    "driver",
    "limit_margin",
    "usb_serial",
    "port",
    "baud",
    "timeout_ms",
    "motors",
    "joint",
];
/// One servo's reply to the cycle's SYNC READ: FF FF id len error, position lo hi, speed lo hi,
/// checksum.
const STATE_REPLY: usize = 10;
/// Bring-up exchanges aren't time-critical.
const SETUP_TIMEOUT: Duration = Duration::from_millis(100);

/// `[data]` of a `joint_ranges` calibration (see `hardware/src/hardware/so101/calibrate.py`).
#[derive(Debug, Clone, Deserialize)]
pub struct JointRanges {
    pub joints: Vec<String>,
    pub ids: Vec<u8>,
    /// Each servo's Homing_Offset register when calibrated; positions depend on it.
    pub homing_offset: Vec<i32>,
    /// Present_Position at the middle of the joint's range (2048 once homed). A hardware reference;
    /// angles are measured from `sim_center`.
    pub center: Vec<i32>,
    /// Present_Position at the ends of the joint's measured range, unwrapped around `center`.
    pub min: Vec<i32>,
    pub max: Vec<i32>,
    /// Present_Position at the robot model's q = 0: the joint's zero.
    pub sim_center: Vec<i32>,
    /// Whether `sim_center` came from the model's end stops; if not, it is `center`.
    pub sim_aligned: Vec<bool>,
    /// +1 if the motor turns the same way as the joint's positive (URDF) direction, -1 if not.
    pub direction: Vec<i32>,
    pub ticks_per_rev: i32,
}

impl JointRanges {
    fn check(&self) -> Result<(), String> {
        let n = self.joints.len();
        if n == 0 {
            return Err("no joints".into());
        }
        let lengths = [
            self.ids.len(),
            self.homing_offset.len(),
            self.center.len(),
            self.min.len(),
            self.max.len(),
            self.sim_center.len(),
            self.sim_aligned.len(),
            self.direction.len(),
        ];
        if lengths != [n; 8] {
            return Err(
                "joints, ids, homing_offset, center, min, max, sim_center, sim_aligned and \
                 direction differ in length"
                    .into(),
            );
        }
        if self.min.iter().zip(&self.max).any(|(lo, hi)| lo >= hi) {
            return Err("each min must be below its max".into());
        }
        if self.direction.iter().any(|d| d.abs() != 1) {
            return Err("direction entries must be 1 or -1".into());
        }
        if self.ticks_per_rev != TICKS_PER_REV {
            return Err(format!(
                "ticks_per_rev {} (expected {TICKS_PER_REV})",
                self.ticks_per_rev
            ));
        }
        let mut ids = self.ids.clone();
        ids.sort_unstable();
        ids.dedup();
        if ids.len() != n || ids.iter().any(|&id| id >= BROADCAST) {
            return Err(format!("servo IDs must be unique and below {BROADCAST}"));
        }
        Ok(())
    }
}

pub struct FeetechBus {
    name: String,
    io: Box<dyn Transport>,
    timeout: Duration,
    cal: JointRanges,
    /// Per servo: its calibrated direction (±1).
    sign: Vec<f32>,
    /// Per servo: the registers `start` sets, as (key, register, value).
    settings: Vec<Vec<Setting>>,
    /// Per servo: measures and takes position.
    interfaces: Vec<JointInterfaces>,
    /// Per servo: the goals it may be sent, in unwrapped steps (the calibrated range less margin).
    goal_range: Vec<(i32, i32)>,
    /// Per servo: Present_Position at the last good read.
    present: Vec<i32>,
    /// Whether torque is on (robotd is commanding).
    torque: bool,
    /// The SYNC READ request, built once.
    request: Vec<u8>,
    reply: Vec<u8>,
    /// SYNC WRITE packets, built once: every goal (filled in each cycle), torque on, torque off.
    goals: Vec<u8>,
    torque_on: Vec<u8>,
    torque_off: Vec<u8>,
}

impl FeetechBus {
    /// The bus in the setup's table `name`, with its calibration. Opens the serial port.
    pub fn open(setup: &Setup, name: &str) -> Result<Self, OpenError> {
        let table = setup.device(name)?;
        let config = |msg: String| OpenError::Config {
            device: name.into(),
            msg,
        };
        let int = |key: &str, default: i64| -> Result<i64, OpenError> {
            match table.get(key) {
                None => Ok(default),
                Some(v) => v
                    .as_integer()
                    .ok_or_else(|| config(format!("{key} must be an integer"))),
            }
        };
        let baud = u32::try_from(int("baud", 1_000_000)?).map_err(|_| config("bad baud".into()))?;
        let usb_serial = table.get("usb_serial").and_then(|v| v.as_str());
        let port = match (table.get("port").and_then(|v| v.as_str()), usb_serial) {
            (Some(port), _) => port.to_string(),
            (None, Some(serial)) => serial_ports::find_port(serial)?,
            (None, None) => return Err(config("set usb_serial (or port)".into())),
        };

        let (kind, version) = CALIBRATION;
        let path = setup.calibration_path(name);
        let cal = Calibration::load(&path, kind, version)?;
        let bad = |msg: String| config(format!("{}: {msg}", path.display()));
        if let (Some(cal_serial), Some(serial)) = (cal.header.serial.as_deref(), usb_serial)
            && cal_serial != serial
        {
            return Err(bad(format!(
                "calibrated on board {cal_serial}, but the setup's board is {serial}; recalibrate"
            )));
        }
        let ranges: JointRanges = cal.data_as().map_err(|e| bad(e.to_string()))?;

        // Check the table before opening the port.
        Self::check_table(&ranges, table).map_err(&config)?;
        let io: SerialTransport =
            SerialTransport::open(&port, baud).map_err(|e| config(e.to_string()))?;
        Self::new(name, ranges, table, Box::new(io)).map_err(config)
    }

    /// A bus configured by its setup `table`, over any transport (tests use a simulated one).
    pub fn new(
        name: &str,
        cal: JointRanges,
        table: &toml::Table,
        io: Box<dyn Transport>,
    ) -> Result<Self, String> {
        let BusConfig {
            timeout,
            margin,
            sign,
            settings,
        } = Self::check_table(&cal, table)?;
        let n = cal.ids.len();
        let mut params = vec![PRESENT_STATE.0, PRESENT_STATE.1];
        params.extend(&cal.ids);
        let goal_range = cal
            .min
            .iter()
            .zip(&cal.max)
            .map(|(&lo, &hi)| (lo + margin, hi - margin))
            .collect::<Vec<_>>();
        if let Some(j) = goal_range.iter().position(|(lo, hi)| lo > hi) {
            return Err(format!(
                "limit_margin {margin} leaves no range for {}",
                cal.joints[j]
            ));
        }
        Ok(Self {
            name: name.into(),
            io,
            timeout,
            request: packet(BROADCAST, SYNC_READ, &params),
            reply: vec![0; n * STATE_REPLY],
            goals: sync_write(GOAL_POSITION, &cal.ids, 0),
            torque_on: sync_write(TORQUE_ENABLE, &cal.ids, 1),
            torque_off: sync_write(TORQUE_ENABLE, &cal.ids, 0),
            goal_range,
            present: cal.center.clone(),
            torque: false,
            interfaces: cal
                .joints
                .iter()
                .map(|joint| JointInterfaces {
                    joint: joint.clone(),
                    state: vec![Quantity::Position, Quantity::Velocity],
                    command: vec![CommandMode::Position],
                })
                .collect(),
            sign,
            settings,
            cal,
        })
    }

    /// Validate the calibration and the setup table: the read timeout, each servo's sign and its
    /// settings.
    fn check_table(cal: &JointRanges, table: &toml::Table) -> Result<BusConfig, String> {
        cal.check()?;
        let is_setting = |k: &str| SETTINGS.iter().any(|s| s.0 == k);
        if table.contains_key("configure") {
            return Err(
                "`configure` is gone: start writes the RAM settings and checks the ones \
                        the servo keeps; `robotctl devices configure` writes those. Remove it"
                    .into(),
            );
        }
        if let Some(k) = table
            .keys()
            .find(|k| !BUS_KEYS.contains(&k.as_str()) && !is_setting(k))
        {
            return Err(format!("unknown key {k:?}"));
        }
        let timeout_ms = match table.get("timeout_ms") {
            None => 10,
            Some(v) => v
                .as_integer()
                .and_then(|v| u64::try_from(v).ok())
                .ok_or("timeout_ms must be a positive integer")?,
        };
        let margin = match table.get("limit_margin") {
            None => 30,
            Some(v) => v
                .as_integer()
                .and_then(|v| i32::try_from(v).ok())
                .filter(|&v| (0..TICKS_PER_REV / 2).contains(&v))
                .ok_or("limit_margin must be an integer from 0 to 2047")?,
        };
        let joint = |name: &str| {
            cal.joints.iter().position(|j| j == name).ok_or_else(|| {
                format!(
                    "{name:?} isn't a joint on this bus (calibrated: {:?})",
                    cal.joints
                )
            })
        };

        let sign = cal.direction.iter().map(|&d| d as f32).collect();

        let bus = read_settings(table, SETTINGS.map(|s| s.2), "")?;
        let mut per_joint = vec![bus; cal.joints.len()];
        if let Some(v) = table.get("joint") {
            let joints = v
                .as_table()
                .ok_or("joint must be a table of per-joint tables")?;
            for (name, overrides) in joints {
                let at = format!("joint.{name}.");
                let overrides = overrides
                    .as_table()
                    .ok_or(format!("{at} must be a table"))?;
                if let Some(k) = overrides.keys().find(|k| !is_setting(k)) {
                    return Err(format!("unknown key {at}{k}"));
                }
                let j = joint(name).map_err(|e| format!("joint: {e}"))?;
                per_joint[j] = read_settings(overrides, bus, &at)?;
            }
        }
        let settings = per_joint
            .iter()
            .map(|values| {
                let mut s = vec![("operating_mode", OPERATING_MODE, POSITION_MODE)];
                s.extend(SETTINGS.iter().zip(values).map(|(s, &v)| (s.0, s.1, v)));
                s
            })
            .collect();
        Ok(BusConfig {
            timeout: Duration::from_millis(timeout_ms),
            margin,
            sign,
            settings,
        })
    }

    /// One request and its reply's parameters. Bring-up only: allocates.
    fn exchange(&mut self, id: u8, instr: u8, params: &[u8]) -> Result<Vec<u8>, DeviceError> {
        self.io.discard_input()?;
        self.io.write_all(&packet(id, instr, params))?;
        let mut head = [0u8; 4];
        self.io
            .read_exact_timeout(&mut head, SETUP_TIMEOUT)
            .map_err(|e| timeout_or(e, id))?;
        if head[..2] != [0xFF, 0xFF] || head[2] != id || head[3] < 2 {
            return Err(DeviceError::Reply {
                id,
                problem: "malformed reply",
            });
        }
        let mut rest = vec![0u8; head[3] as usize];
        self.io
            .read_exact_timeout(&mut rest, SETUP_TIMEOUT)
            .map_err(|e| timeout_or(e, id))?;
        let (body, sum) = rest.split_at(rest.len() - 1);
        if checksum(&[&head[2..], body]) != sum[0] {
            return Err(DeviceError::Reply {
                id,
                problem: "bad checksum",
            });
        }
        if body[0] != 0 {
            return Err(DeviceError::Status { id, flags: body[0] });
        }
        Ok(body[1..].to_vec())
    }

    fn read_register(&mut self, id: u8, (address, size): (u8, u8)) -> Result<u32, DeviceError> {
        let data = self.exchange(id, READ, &[address, size])?;
        if data.len() != size as usize {
            return Err(DeviceError::Reply {
                id,
                problem: "wrong reply length",
            });
        }
        Ok(data.iter().rev().fold(0, |v, &b| v << 8 | u32::from(b)))
    }

    fn write_register(
        &mut self,
        id: u8,
        (address, size): (u8, u8),
        value: u32,
    ) -> Result<(), DeviceError> {
        let mut params = vec![address];
        params.extend(&value.to_le_bytes()[..size as usize]);
        self.exchange(id, WRITE, &params).map(drop)
    }

    /// Give every servo its settings: each register is read, and written (then read back) only
    /// if it differs. RAM settings are always written. EEPROM ones (unlocked just for the write)
    /// only if `eeprom`; otherwise a difference is an error naming every one. Returns the EEPROM
    /// settings written.
    fn configure(&mut self, eeprom: bool) -> Result<Vec<String>, DeviceError> {
        let (mut written, mut differ) = (Vec::new(), Vec::new());
        for i in 0..self.cal.ids.len() {
            let (joint, id) = (self.cal.joints[i].clone(), self.cal.ids[i]);
            for (key, register, want) in self.settings[i].clone() {
                let have = self.read_register(id, register)?;
                if have == want {
                    continue;
                }
                let in_eeprom = register.0 < EEPROM_END;
                if in_eeprom && !eeprom {
                    differ.push(format!("{joint} (servo {id}) {key} is {have}, not {want}"));
                    continue;
                }
                if in_eeprom {
                    self.write_register(id, LOCK, 0)?;
                }
                let wrote = self.write_register(id, register, want);
                if in_eeprom {
                    self.write_register(id, LOCK, 1)?;
                }
                wrote?;
                let now = self.read_register(id, register)?;
                if now != want {
                    return Err(DeviceError::Protocol(format!(
                        "{joint} (servo {id}): {key} reads {now} after writing {want}"
                    )));
                }
                if in_eeprom {
                    written.push(format!("{joint} (servo {id}) {key} {have} -> {want}"));
                }
            }
        }
        if !differ.is_empty() {
            return Err(DeviceError::Protocol(format!(
                "settings the servos keep differ from the setup: {}. Write them with `robotctl \
                 devices configure --setup <setup> {}`, then power-cycle the servos",
                differ.join("; "),
                self.name
            )));
        }
        Ok(written)
    }

    /// Ping every servo, check each still has the Homing_Offset it was calibrated with, and turn
    /// torque off.
    fn check_servos(&mut self) -> Result<(), DeviceError> {
        for i in 0..self.cal.ids.len() {
            let (joint, id) = (self.cal.joints[i].clone(), self.cal.ids[i]);
            let calibrated = self.cal.homing_offset[i];
            self.exchange(id, PING, &[]).map_err(|e| {
                DeviceError::Protocol(format!(
                    "{joint} (servo {id}): {e}; check power, cabling and IDs"
                ))
            })?;
            let offset = from_sign_magnitude(self.read_register(id, HOMING_OFFSET)?, 11);
            if offset != calibrated {
                return Err(DeviceError::Protocol(format!(
                    "{joint} (servo {id}): Homing_Offset is {offset}, calibrated with {calibrated}; \
                     recalibrate"
                )));
            }
        }
        self.torque_off()
    }

    fn torque_off(&mut self) -> Result<(), DeviceError> {
        self.torque = false;
        for id in self.cal.ids.clone() {
            self.write_register(id, TORQUE_ENABLE, 0)?;
        }
        Ok(())
    }

    /// Fill the goal packet: servo `i`'s goal from `goal(i)`, in unwrapped steps, clamped to its
    /// goal range if `clamp`.
    fn set_goals(&mut self, clamp: bool, goal: impl Fn(&Self, usize) -> i32) {
        for i in 0..self.cal.ids.len() {
            let (lo, hi) = self.goal_range[i];
            let mut ticks = goal(self, i);
            if clamp {
                ticks = ticks.clamp(lo, hi);
            }
            let ticks = ticks.rem_euclid(TICKS_PER_REV) as u16;
            // Params after `addr len`: id lo hi per servo; the header is 7 bytes.
            let at = 7 + 3 * i + 1;
            self.goals[at..at + 2].copy_from_slice(&ticks.to_le_bytes());
        }
        let end = self.goals.len() - 1;
        self.goals[end] = checksum(&[&self.goals[2..end]]);
    }
}

impl CyclicDevice for FeetechBus {
    fn name(&self) -> &str {
        &self.name
    }

    fn joints(&self) -> &[JointInterfaces] {
        &self.interfaces
    }

    /// Ping every servo, check each still has the Homing_Offset it was calibrated with, turn torque
    /// off (until robotd commands, the robot is moved by hand), write the RAM settings and check
    /// the EEPROM ones.
    fn start(&mut self) -> Result<(), DeviceError> {
        self.check_servos()?;
        let unaligned: Vec<&String> = self
            .cal
            .joints
            .iter()
            .zip(&self.cal.sim_aligned)
            .filter_map(|(j, &aligned)| (!aligned).then_some(j))
            .collect();
        if !unaligned.is_empty() {
            eprintln!(
                "{}: {unaligned:?}: zero is the middle of the measured range, not aligned to the \
                 model's",
                self.name
            );
        }
        self.configure(false)?;
        let mut joints = vec![Default::default(); self.cal.ids.len()];
        self.read(
            &Tick::default(),
            &mut Readings {
                joints: &mut joints,
                sensors: &mut [],
            },
        )
    }

    /// Every servo's position and velocity in one SYNC READ. No allocation; bounded by the timeout.
    fn read(&mut self, _tick: &Tick, out: &mut Readings<'_>) -> Result<(), DeviceError> {
        self.io.write_all(&self.request)?;
        if let Err(e) = self.io.read_exact_timeout(&mut self.reply, self.timeout) {
            let _ = self.io.discard_input();
            return Err(timeout_or(e, self.cal.ids[0]));
        }
        let reply_len = PRESENT_STATE.1 + 2;
        for (i, r) in self.reply.as_chunks::<STATE_REPLY>().0.iter().enumerate() {
            let id = self.cal.ids[i];
            if r[..4] != [0xFF, 0xFF, id, reply_len] {
                let _ = self.io.discard_input();
                return Err(DeviceError::Reply {
                    id,
                    problem: "malformed state reply",
                });
            }
            if checksum(&[&r[2..STATE_REPLY - 1]]) != r[STATE_REPLY - 1] {
                return Err(DeviceError::Reply {
                    id,
                    problem: "bad checksum",
                });
            }
            if r[4] != 0 {
                return Err(DeviceError::Status { id, flags: r[4] });
            }
        }
        let rad_per_step = TAU / TICKS_PER_REV as f32;
        for (i, r) in self.reply.as_chunks::<STATE_REPLY>().0.iter().enumerate() {
            let position = from_sign_magnitude(u32::from(u16::from_le_bytes([r[5], r[6]])), 15);
            let speed = from_sign_magnitude(u32::from(u16::from_le_bytes([r[7], r[8]])), 15);
            self.present[i] = position;
            let steps = wrap(position - self.cal.sim_center[i]);
            out.joints[i].position = self.sign[i] * steps as f32 * rad_per_step;
            out.joints[i].velocity = self.sign[i] * speed as f32 * rad_per_step;
        }
        Ok(())
    }

    /// Every goal in one SYNC WRITE. robotd commands all joints or none, so the first command's mode
    /// decides: position turns torque on (goals = present first), none turns it off.
    fn write(&mut self, _tick: &Tick, commands: &[JointCommand]) -> Result<(), DeviceError> {
        let commanding = commands
            .first()
            .is_some_and(|c| c.mode == Some(CommandMode::Position));
        match (commanding, self.torque) {
            (false, false) => return Ok(()),
            (false, true) => {
                self.io.write_all(&self.torque_off)?;
                self.torque = false;
                return Ok(());
            }
            (true, false) => {
                // Goal = present before torque on, so no servo moves toward a stale goal.
                // Exactly where each servo is, even outside the goal range.
                self.set_goals(false, |bus, i| bus.present[i]);
                self.io.write_all(&self.goals)?;
                self.io.write_all(&self.torque_on)?;
                self.torque = true;
                return Ok(());
            }
            (true, true) => {}
        }
        self.set_goals(true, |bus, i| {
            let q = commands[i].position;
            if !q.is_finite() {
                // Hold where it is: present, unwrapped into the range so the clamp keeps it.
                let (lo, hi) = bus.goal_range[i];
                let mid = (lo + hi) / 2;
                return mid + wrap(bus.present[i] - mid);
            }
            let steps = bus.sign[i] * q * TICKS_PER_REV as f32 / TAU;
            bus.cal.sim_center[i] + steps.round() as i32
        });
        Ok(self.io.write_all(&self.goals)?)
    }

    fn stop(&mut self) -> Result<(), DeviceError> {
        self.torque_off()
    }

    /// The same checks as `start` (torque off), then every setting, EEPROM ones included.
    fn write_persistent(&mut self) -> Result<Vec<String>, DeviceError> {
        self.check_servos()?;
        self.configure(true)
    }
}

/// The settings in `table`, defaulting to `base`. `at` prefixes keys in errors.
fn read_settings(table: &toml::Table, base: [u32; 7], at: &str) -> Result<[u32; 7], String> {
    let mut values = base;
    for (value, (key, _, _, max)) in values.iter_mut().zip(SETTINGS) {
        if let Some(v) = table.get(key) {
            *value = v
                .as_integer()
                .and_then(|v| u32::try_from(v).ok())
                .filter(|&v| v <= max)
                .ok_or(format!("{at}{key} must be an integer from 0 to {max}"))?;
        }
    }
    Ok(values)
}

/// A SYNC WRITE of `register` to every servo in `ids`, each given `value`.
fn sync_write((address, size): (u8, u8), ids: &[u8], value: u32) -> Vec<u8> {
    let mut params = vec![address, size];
    for &id in ids {
        params.push(id);
        params.extend(&value.to_le_bytes()[..size as usize]);
    }
    packet(BROADCAST, SYNC_WRITE, &params)
}

fn packet(id: u8, instr: u8, params: &[u8]) -> Vec<u8> {
    let len = params.len() as u8 + 2;
    let mut p = vec![0xFF, 0xFF, id, len, instr];
    p.extend(params);
    p.push(checksum(&[&p[2..]]));
    p
}

fn checksum(parts: &[&[u8]]) -> u8 {
    !parts
        .iter()
        .flat_map(|p| p.iter())
        .fold(0u8, |s, &b| s.wrapping_add(b))
}

fn from_sign_magnitude(raw: u32, sign_bit: u32) -> i32 {
    let magnitude = (raw & ((1 << sign_bit) - 1)) as i32;
    if raw & (1 << sign_bit) != 0 {
        -magnitude
    } else {
        magnitude
    }
}

/// Into [-ticks/2, ticks/2).
fn wrap(ticks: i32) -> i32 {
    (ticks + TICKS_PER_REV / 2).rem_euclid(TICKS_PER_REV) - TICKS_PER_REV / 2
}

fn timeout_or(e: std::io::Error, id: u8) -> DeviceError {
    if e.kind() == std::io::ErrorKind::TimedOut {
        DeviceError::Reply {
            id,
            problem: "no reply (timed out)",
        }
    } else {
        DeviceError::Io(e)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::JointReading;
    use std::collections::{BTreeMap, VecDeque};
    use std::io;
    use std::sync::{Arc, Mutex};

    /// STS servos behind a serial port: registers per ID, replies queued as a real bus would.
    #[derive(Clone, Default)]
    struct Servos(Arc<Mutex<Bus>>);

    #[derive(Default)]
    struct Bus {
        regs: BTreeMap<u8, BTreeMap<u8, u8>>,
        out: VecDeque<u8>,
        /// Writes to EEPROM addresses, to check they aren't repeated needlessly.
        eeprom_writes: usize,
        /// Every SYNC WRITE: (address, params after `address size`).
        sync_writes: Vec<(u8, Vec<u8>)>,
    }

    impl Servos {
        /// Servos already configured with the default settings the servo keeps (EEPROM).
        fn with(ids: &[u8]) -> Self {
            let s = Self::default();
            for &id in ids {
                s.0.lock().unwrap().regs.insert(id, BTreeMap::new());
                for (_, register, default, _) in SETTINGS {
                    if register.0 < EEPROM_END {
                        s.set(id, register, default);
                    }
                }
            }
            s
        }
        fn set(&self, id: u8, (address, size): (u8, u8), value: u32) {
            let mut bus = self.0.lock().unwrap();
            let regs = bus.regs.get_mut(&id).unwrap();
            for i in 0..size {
                regs.insert(address + i, (value >> (8 * i)) as u8);
            }
        }
        fn get(&self, id: u8, address: u8) -> u8 {
            self.0.lock().unwrap().regs[&id]
                .get(&address)
                .copied()
                .unwrap_or(0)
        }
    }

    fn reply(id: u8, data: &[u8]) -> Vec<u8> {
        let mut p = vec![0xFF, 0xFF, id, data.len() as u8 + 2, 0];
        p.extend(data);
        p.push(checksum(&[&p[2..]]));
        p
    }

    impl Transport for Servos {
        fn write_all(&mut self, buf: &[u8]) -> io::Result<()> {
            let mut bus = self.0.lock().unwrap();
            let (id, instr, params) = (buf[2], buf[4], &buf[5..buf.len() - 1]);
            let read = |bus: &Bus, id: u8, addr: u8, n: u8| -> Vec<u8> {
                (0..n)
                    .map(|i| bus.regs[&id].get(&(addr + i)).copied().unwrap_or(0))
                    .collect()
            };
            let out: Vec<u8> = match instr {
                SYNC_WRITE => {
                    let (addr, size) = (params[0], params[1] as usize);
                    for chunk in params[2..].chunks(size + 1) {
                        if let Some(regs) = bus.regs.get_mut(&chunk[0]) {
                            for (i, &b) in chunk[1..].iter().enumerate() {
                                regs.insert(addr + i as u8, b);
                            }
                        }
                    }
                    bus.sync_writes.push((addr, params[2..].to_vec()));
                    Vec::new() // no replies
                }
                SYNC_READ => params[2..]
                    .iter()
                    .filter(|id| bus.regs.contains_key(id))
                    .flat_map(|&id| reply(id, &read(&bus, id, params[0], params[1])))
                    .collect(),
                _ if !bus.regs.contains_key(&id) => Vec::new(),
                PING => reply(id, &[]),
                READ => reply(id, &read(&bus, id, params[0], params[1])),
                WRITE => {
                    if params[0] < EEPROM_END && params[0] != LOCK.0 {
                        bus.eeprom_writes += 1;
                    }
                    for (i, &b) in params[1..].iter().enumerate() {
                        bus.regs
                            .get_mut(&id)
                            .unwrap()
                            .insert(params[0] + i as u8, b);
                    }
                    reply(id, &[])
                }
                _ => Vec::new(),
            };
            bus.out.extend(out);
            Ok(())
        }
        fn read_exact_timeout(&mut self, buf: &mut [u8], _: Duration) -> io::Result<()> {
            let mut bus = self.0.lock().unwrap();
            if bus.out.len() < buf.len() {
                return Err(io::ErrorKind::TimedOut.into());
            }
            for b in buf.iter_mut() {
                *b = bus.out.pop_front().unwrap();
            }
            Ok(())
        }
        fn discard_input(&mut self) -> io::Result<()> {
            self.0.lock().unwrap().out.clear();
            Ok(())
        }
    }

    fn ranges() -> JointRanges {
        JointRanges {
            joints: vec!["a".into(), "b".into()],
            ids: vec![1, 2],
            homing_offset: vec![-100, 0],
            center: vec![2048, 2048],
            min: vec![1000, 1000],
            max: vec![3000, 4100], // b's range crosses 4095/0
            sim_center: vec![2048, 4000],
            sim_aligned: vec![true, false],
            direction: vec![1, 1],
            ticks_per_rev: TICKS_PER_REV,
        }
    }

    /// One cycle's joint readings.
    fn read(bus: &mut FeetechBus) -> Vec<JointReading> {
        let mut joints = vec![JointReading::default(); bus.joints().len()];
        let mut out = Readings {
            joints: &mut joints,
            sensors: &mut [],
        };
        bus.read(&Tick::default(), &mut out).unwrap();
        joints
    }

    fn table(toml: &str) -> toml::Table {
        toml.parse().unwrap()
    }

    fn bus_with(servos: &Servos, setup: &str) -> FeetechBus {
        servos.set(1, HOMING_OFFSET, 100 | 1 << 11); // -100, sign-magnitude
        FeetechBus::new("bus", ranges(), &table(setup), Box::new(servos.clone())).unwrap()
    }

    fn bus(servos: &Servos) -> FeetechBus {
        bus_with(servos, "driver = \"feetech\"")
    }

    #[test]
    fn reads_calibrated_angles_with_torque_off() {
        let servos = Servos::with(&[1, 2]);
        servos.set(1, TORQUE_ENABLE, 1);
        servos.set(1, PRESENT_POSITION, 2048 + 1024); // a quarter turn past centre
        servos.set(2, PRESENT_POSITION, 100); // just across the wrap from 4000: +196 ticks
        let mut bus = bus(&servos);
        bus.start().unwrap();
        assert_eq!(
            servos.get(1, TORQUE_ENABLE.0),
            0,
            "torque off: moved by hand"
        );
        let [a, b] = [0, 1].map(|i| read(&mut bus)[i].position);
        assert!((a - TAU / 4.0).abs() < 1e-6, "{a}");
        assert!((b - 196.0 * TAU / 4096.0).abs() < 1e-6, "{b}");

        servos.set(2, PRESENT_POSITION, 3488); // an eighth turn the other way
        assert!((read(&mut bus)[1].position + TAU / 8.0).abs() < 1e-6);
        servos.set(1, PRESENT_SPEED, 512); // an eighth turn per second
        servos.set(2, PRESENT_SPEED, 1024 | 1 << 15); // a quarter turn per second, backwards
        let readings = read(&mut bus);
        assert!((readings[0].velocity - TAU / 8.0).abs() < 1e-6);
        assert!((readings[1].velocity + TAU / 4.0).abs() < 1e-6);
        assert!(readings[0].effort.is_nan(), "not measured");
        let joint = &bus.joints()[0];
        assert_eq!(joint.joint, "a");
        assert!(joint.measures(Quantity::Position) && joint.measures(Quantity::Velocity));
        assert!(joint.accepts(CommandMode::Position));
    }

    fn command(bus: &mut FeetechBus, q: Option<[f32; 2]>) {
        let commands = q.map_or([JointCommand::default(); 2], |q| {
            q.map(|position| JointCommand {
                mode: Some(CommandMode::Position),
                position,
                ..JointCommand::default()
            })
        });
        bus.write(&Tick::default(), &commands).unwrap();
    }

    fn goal(servos: &Servos, id: u8) -> u16 {
        u16::from_le_bytes([
            servos.get(id, GOAL_POSITION.0),
            servos.get(id, GOAL_POSITION.0 + 1),
        ])
    }

    #[test]
    fn torque_on_with_goal_at_present_then_follows_commands() {
        let servos = Servos::with(&[1, 2]);
        servos.set(1, PRESENT_POSITION, 2100);
        servos.set(2, PRESENT_POSITION, 50);
        servos.set(1, GOAL_POSITION, 3500); // a stale goal
        let mut bus = bus(&servos);
        assert!(bus.joints()[0].accepts(CommandMode::Position));
        bus.start().unwrap();
        read(&mut bus);
        command(&mut bus, None);
        assert!(
            servos.0.lock().unwrap().sync_writes.is_empty(),
            "not commanding: silent"
        );

        // First command: goals = present, then torque on. The command itself waits a cycle.
        command(&mut bus, Some([0.5, 0.5]));
        assert_eq!((goal(&servos, 1), goal(&servos, 2)), (2100, 50));
        assert_eq!(servos.get(1, TORQUE_ENABLE.0), 1);
        let writes = servos.0.lock().unwrap().sync_writes.clone();
        assert_eq!(
            writes.iter().map(|w| w.0).collect::<Vec<_>>(),
            [GOAL_POSITION.0, TORQUE_ENABLE.0],
            "goals before torque"
        );

        // Then each command is a goal: sim_center + q in steps, wrapped onto the servo's 0..4095.
        command(&mut bus, Some([TAU / 8.0, 0.1]));
        assert_eq!(goal(&servos, 1), 2048 + 512);
        assert_eq!(goal(&servos, 2), 4065); // 4000 + 0.1 rad
        // Outside the calibrated range (less the margin): clamped.
        command(&mut bus, Some([-TAU / 4.0, 0.0]));
        assert_eq!(goal(&servos, 1), 1000 + 30);
        // Not finite: hold where it is.
        command(&mut bus, Some([f32::NAN, 0.0]));
        assert_eq!(goal(&servos, 1), 2100);

        command(&mut bus, None);
        assert_eq!(
            servos.get(1, TORQUE_ENABLE.0),
            0,
            "torque off when commanding stops"
        );
        // Commanding again starts from the present position again.
        servos.set(1, PRESENT_POSITION, 1900);
        read(&mut bus);
        command(&mut bus, Some([0.0, 0.0]));
        assert_eq!(goal(&servos, 1), 1900);
    }

    #[test]
    fn refuses_missing_servos_and_stale_calibration() {
        let mut missing = bus(&Servos::with(&[1]));
        let e = missing.start().unwrap_err().to_string();
        assert!(e.contains("b (servo 2)"), "{e}");

        let servos = Servos::with(&[1, 2]);
        let mut stale = bus(&servos);
        servos.set(1, HOMING_OFFSET, 7);
        let e = stale.start().unwrap_err().to_string();
        assert!(e.contains("recalibrate"), "{e}");
    }

    #[test]
    fn a_silent_servo_fails_the_cycle_read() {
        let servos = Servos::with(&[1, 2]);
        let mut bus = bus(&servos);
        bus.start().unwrap();
        servos.0.lock().unwrap().regs.remove(&2);
        let mut joints = [JointReading::default(); 2];
        let mut out = Readings {
            joints: &mut joints,
            sensors: &mut [],
        };
        assert!(matches!(
            bus.read(&Tick::default(), &mut out),
            Err(DeviceError::Reply { .. })
        ));
    }

    #[test]
    fn packets_and_sign_magnitude() {
        // Ping servo 1: FF FF 01 02 01 FB (checksum from the STS manual).
        assert_eq!(packet(1, PING, &[]), [0xFF, 0xFF, 0x01, 0x02, 0x01, 0xFB]);
        assert_eq!(from_sign_magnitude(100 | 1 << 11, 11), -100);
        assert_eq!(from_sign_magnitude(100, 11), 100);
        assert_eq!((wrap(2048), wrap(-2049), wrap(5)), (-2048, 2047, 5));
    }

    #[test]
    fn configures_position_mode_and_settings_once() {
        let servos = Servos::with(&[1, 2]);
        for id in [1, 2] {
            servos.set(id, P_GAIN, 32); // factory values
            servos.set(id, RETURN_DELAY, 250);
            servos.set(id, OPERATING_MODE, 3);
            servos.set(id, LOCK, 1);
        }
        let setup = "max_speed = 1000\n[joint.b]\np_gain = 8\n";
        // Start refuses EEPROM settings that differ, naming each, and writes none of them.
        let e = bus_with(&servos, setup).start().unwrap_err().to_string();
        assert!(e.contains("b (servo 2) p_gain is 32, not 8"), "{e}");
        assert!(e.contains("a (servo 1) operating_mode is 3, not 0"), "{e}");
        assert!(e.contains("robotctl devices configure"), "{e}");
        assert_eq!(servos.0.lock().unwrap().eeprom_writes, 0);
        assert_eq!(servos.get(1, P_GAIN.0), 32);

        let written = bus_with(&servos, setup).write_persistent().unwrap();
        assert!(
            written.contains(&"b (servo 2) p_gain 32 -> 8".to_string()),
            "{written:?}"
        );
        bus_with(&servos, setup).start().unwrap();
        for (id, p) in [(1, 16), (2, 8)] {
            assert_eq!(servos.get(id, P_GAIN.0), p);
            assert_eq!(servos.get(id, D_GAIN.0), 32);
            assert_eq!(servos.get(id, RETURN_DELAY.0), 0);
            assert_eq!(servos.get(id, OPERATING_MODE.0), 0, "position mode");
            assert_eq!(servos.get(id, ACCELERATION.0), 254);
            let speed = u16::from_le_bytes([servos.get(id, 46), servos.get(id, 47)]);
            assert_eq!(speed, 1000);
            assert_eq!(servos.get(id, LOCK.0), 1, "EEPROM locked again");
        }
        // Already configured: a restart writes no EEPROM.
        servos.0.lock().unwrap().eeprom_writes = 0;
        bus_with(&servos, setup).start().unwrap();
        assert_eq!(servos.0.lock().unwrap().eeprom_writes, 0);
    }

    #[test]
    fn start_writes_ram_settings_every_time() {
        let servos = Servos::with(&[1, 2]);
        let setup = "torque_limit = 600\nmax_speed = 500";
        bus_with(&servos, setup).write_persistent().unwrap();
        for id in [1, 2] {
            servos.set(id, TORQUE_LIMIT, 1000); // a power cycle resets RAM
            servos.set(id, GOAL_SPEED, 0);
        }
        servos.0.lock().unwrap().eeprom_writes = 0;
        bus_with(&servos, setup).start().unwrap();
        let get16 =
            |id, (a, _): (u8, u8)| u16::from_le_bytes([servos.get(id, a), servos.get(id, a + 1)]);
        assert_eq!((get16(1, TORQUE_LIMIT), get16(2, GOAL_SPEED)), (600, 500));
        assert_eq!(servos.0.lock().unwrap().eeprom_writes, 0);
        assert_eq!(servos.get(1, TORQUE_ENABLE.0), 0, "still torque off");
    }

    #[test]
    fn reversed_joints_read_negated() {
        let servos = Servos::with(&[1, 2]);
        servos.set(1, HOMING_OFFSET, 100 | 1 << 11);
        servos.set(1, PRESENT_POSITION, 2048 + 1024);
        servos.set(1, PRESENT_SPEED, 512);
        let cal = JointRanges {
            direction: vec![-1, 1],
            ..ranges()
        };
        let mut bus = FeetechBus::new("bus", cal, &table(""), Box::new(servos.clone())).unwrap();
        bus.start().unwrap();
        let reading = read(&mut bus)[0];
        assert!((reading.position + TAU / 4.0).abs() < 1e-6);
        assert!((reading.velocity + TAU / 8.0).abs() < 1e-6);
    }

    #[test]
    fn refuses_bad_setup_tables() {
        for (setup, error) in [
            ("p_gian = 16", "unknown key \"p_gian\""),
            ("p_gain = 300", "p_gain must be an integer from 0 to 254"),
            ("inverted = [\"a\"]", "unknown key \"inverted\""),
            ("[joint.c]\np_gain = 8", "\"c\" isn't a joint"),
            ("[joint.a]\nbaud = 9600", "unknown key joint.a.baud"),
            (
                "torque_limit = 1001",
                "torque_limit must be an integer from 0 to 1000",
            ),
            ("limit_margin = -1", "limit_margin must be an integer"),
            ("configure = false", "`configure` is gone"),
            ("limit_margin = 1500", "leaves no range for a"),
        ] {
            let e = FeetechBus::new("bus", ranges(), &table(setup), Box::new(Servos::default()))
                .err()
                .unwrap_or_else(|| panic!("{setup} accepted"));
            assert!(e.contains(error), "{setup}: {e}");
        }
    }

    /// A `joint_ranges` v4 file exactly as `so101-calibrate` writes it (tomli_w).
    #[test]
    fn reads_the_calibration_python_writes() {
        let file = r#"[calibration]
kind = "joint_ranges"
version = 4
device = "motor_bus"
created = 2026-11-30 22:02:06+00:00
serial = "X"
method = "hand sweep"

[calibration.quality]
min_range_rad = 1.0

[data]
joints = ["a", "b"]
ids = [1, 2]
homing_offset = [-100, 0]
center = [2048, 2048]
min = [1000, 1500]
max = [3000, 2600]
ticks_per_rev = 4096
direction = [1, -1]
sim_center = [2048, 2068]
sim_aligned = [true, false]
sim_correction = [0.0, -1.5]
"#;
        let path = std::env::temp_dir().join(format!("feetech-cal-{}.toml", std::process::id()));
        std::fs::write(&path, file).unwrap();
        let (kind, version) = CALIBRATION;
        let cal = Calibration::load(&path, kind, version);
        std::fs::remove_file(&path).unwrap();
        let ranges: JointRanges = cal.unwrap().data_as().unwrap();
        assert_eq!(ranges.direction, [1, -1]);
        assert_eq!(ranges.sim_center, [2048, 2068]);
        ranges.check().unwrap();
    }

    #[test]
    fn calibration_must_be_consistent() {
        let bad = [
            JointRanges {
                ids: vec![1, 1],
                ..ranges()
            },
            JointRanges {
                direction: vec![1, 0],
                ..ranges()
            },
            JointRanges {
                direction: vec![1],
                ..ranges()
            },
            JointRanges {
                sim_center: vec![2048],
                ..ranges()
            },
            JointRanges {
                min: vec![3000, 1000],
                ..ranges()
            },
        ];
        for cal in bad {
            let io = Box::new(Servos::default());
            assert!(FeetechBus::new("bus", cal, &table(""), io).is_err());
        }
    }
}
