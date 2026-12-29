//! LDROBOT 2D lidars that stream 12-point packets over a serial port (STL-19P, as in the D500 kit; LD19
//! and LD06 use the same packets). A stream device: the sensor sends without being asked, and each full
//! turn is published on `<robot>/scan/<device>` (`rt_core::topics::scan`).
//!
//! Setup table (`driver = "ldrobot"`):
//!
//! ```toml
//! [devices.lidar]
//! driver = "ldrobot"
//! usb_serial = "0001"     # or port = "/dev/ttyUSB0"
//! baud = 230400           # default
//! ```
//!
//! Packet, little-endian, 47 bytes:
//!
//! ```text
//! 0x54 0x2C | speed u16, deg/s | start angle u16, 0.01° | 12 × (distance u16, mm; intensity u8)
//!           | end angle u16, 0.01° | time u16, ms, wraps at 30000 | CRC-8 (polynomial 0x4D)
//! ```
//!
//! The first point is at the start angle, the last at the end angle, the rest evenly between. The
//! sensor's angles grow clockwise seen from above, from its front; they are negated on the way in, so
//! scans are in a right-handed frame: x to the front, y to the left, z up. Distance 0 means no return.

use std::f32::consts::TAU;
use std::io;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use rt_core::msgs::{LaserScan, MAX_SCAN_POINTS};
use rt_core::time::monotonic_ns;
use rt_core::topics;

use crate::serial::SerialTransport;
use crate::setup::Setup;
use crate::{DeviceError, OpenError, StreamDevice, StreamKind, Transport, serial_ports};

/// The `driver` of a lidar's setup table.
pub const DRIVER: &str = "ldrobot";
const KEYS: [&str; 4] = ["driver", "usb_serial", "port", "baud"];
const DEFAULT_BAUD: u32 = 230_400;

const PACKET_BYTES: usize = 47;
const PACKET_POINTS: usize = 12;
const HEADER: [u8; 2] = [0x54, 0x2C];
const DEVICE_CLOCK_WRAP_MS: u32 = 30_000;
/// Packets come every 2.4 ms; a read this long without one lets `run` check `stop`.
const READ_TIMEOUT: Duration = Duration::from_millis(100);
/// Reopen the port after this many read timeouts in a row: some USB adapters go silent until reopened.
/// Soon enough to be streaming again before robotd gives up on the device (2 s).
const TIMEOUTS_BEFORE_REOPEN: u32 = 3;
/// Say what is arriving after this long without a full turn: before robotd gives up on the device (2 s).
const STALL_REPORT: Duration = Duration::from_secs(1);
/// Fail after this long without a valid packet.
const SILENCE_LIMIT: Duration = Duration::from_secs(5);

#[derive(Debug, Clone, PartialEq, Eq)]
enum PortSelector {
    UsbSerial(String),
    Path(String),
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct Config {
    port: PortSelector,
    baud: u32,
}

impl Config {
    fn from_table(table: &toml::Table) -> Result<Self, String> {
        if let Some(k) = table.keys().find(|k| !KEYS.contains(&k.as_str())) {
            return Err(format!("unknown key {k:?}"));
        }
        let string = |key: &str| match table.get(key) {
            None => Ok(None),
            Some(toml::Value::String(s)) if !s.is_empty() => Ok(Some(s.clone())),
            Some(_) => Err(format!("{key} must be a nonempty string")),
        };
        let port = match (string("usb_serial")?, string("port")?) {
            (Some(serial), None) => PortSelector::UsbSerial(serial),
            (None, Some(path)) => PortSelector::Path(path),
            _ => return Err("set exactly one of usb_serial or port".into()),
        };
        let baud = match table.get("baud") {
            None => DEFAULT_BAUD,
            Some(v) => v
                .as_integer()
                .and_then(|v| u32::try_from(v).ok())
                .filter(|&v| v > 0)
                .ok_or("baud must be a positive integer")?,
        };
        Ok(Self { port, baud })
    }
}

/// CRC-8, polynomial 0x4D, initial value 0.
fn crc8(bytes: &[u8]) -> u8 {
    bytes.iter().fold(0, |crc, byte| {
        (0..8).fold(crc ^ byte, |crc, _| {
            (crc << 1) ^ if crc & 0x80 != 0 { 0x4D } else { 0 }
        })
    })
}

#[derive(Debug, Clone, Copy, Default, PartialEq)]
struct Point {
    /// As the sensor counts: clockwise from its front, degrees in [0, 360).
    clockwise_deg: f32,
    distance_mm: u16,
    intensity: u8,
}

#[derive(Debug, Clone, PartialEq)]
struct Packet {
    speed_deg_s: u16,
    device_ms: u16,
    points: [Point; PACKET_POINTS],
}

impl Packet {
    /// `None` unless the header and checksum are right.
    fn parse(bytes: &[u8; PACKET_BYTES]) -> Option<Self> {
        if bytes[..2] != HEADER || crc8(&bytes[..PACKET_BYTES - 1]) != bytes[PACKET_BYTES - 1] {
            return None;
        }
        let u16_at = |i: usize| u16::from_le_bytes([bytes[i], bytes[i + 1]]);
        let start = f32::from(u16_at(4)) / 100.0;
        let end = f32::from(u16_at(42)) / 100.0;
        let step = (end - start).rem_euclid(360.0) / (PACKET_POINTS - 1) as f32;
        Some(Self {
            speed_deg_s: u16_at(2),
            device_ms: u16_at(44),
            points: std::array::from_fn(|k| Point {
                clockwise_deg: (start + step * k as f32) % 360.0,
                distance_mm: u16_at(6 + 3 * k),
                intensity: bytes[8 + 3 * k],
            }),
        })
    }
}

/// After a bad packet: move the next possible packet start to the front of `buf`. Returns how many
/// bytes are kept; the rest are to be read.
fn realign(buf: &mut [u8; PACKET_BYTES]) -> usize {
    let start = (1..PACKET_BYTES)
        .find(|&i| buf[i] == HEADER[0] && buf.get(i + 1).is_none_or(|&b| b == HEADER[1]))
        .unwrap_or(PACKET_BYTES);
    buf.copy_within(start.., 0);
    PACKET_BYTES - start
}

/// Gathers packets into turns. A turn starts at the sensor's front, usually inside a packet.
struct ScanBuilder {
    points: Vec<Point>,
    /// Whether `points` starts at the front; the turn under way at startup doesn't.
    whole: bool,
    dropped_points: u64,
    last_device_ms: Option<u16>,
    /// Device time since the turn under way started.
    elapsed_ms: u32,
    seq: u64,
}

/// What a finished turn needs beside its points.
struct Turn {
    seq: u64,
    duration_ns: u64,
    speed_rad_s: f32,
}

impl ScanBuilder {
    fn new() -> Self {
        Self {
            points: Vec::with_capacity(MAX_SCAN_POINTS),
            whole: false,
            dropped_points: 0,
            last_device_ms: None,
            elapsed_ms: 0,
            seq: 0,
        }
    }

    /// Add a packet. If it finishes a turn, `publish` gets that turn and its points.
    fn add<E>(
        &mut self,
        packet: &Packet,
        publish: impl FnOnce(&Turn, &[Point]) -> Result<(), E>,
    ) -> Result<(), E> {
        if let Some(last) = self.last_device_ms.replace(packet.device_ms) {
            let now = u32::from(packet.device_ms) + DEVICE_CLOCK_WRAP_MS;
            self.elapsed_ms += now.saturating_sub(u32::from(last)) % DEVICE_CLOCK_WRAP_MS;
        }
        let mut publish = Some(publish);
        let mut result = Ok(());
        for &point in &packet.points {
            let wrapped = self
                .points
                .last()
                .is_some_and(|last| point.clockwise_deg < last.clockwise_deg - 180.0);
            if wrapped {
                if self.whole {
                    self.seq += 1;
                    let turn = Turn {
                        seq: self.seq,
                        duration_ns: u64::from(self.elapsed_ms) * 1_000_000,
                        speed_rad_s: f32::from(packet.speed_deg_s).to_radians(),
                    };
                    // A packet covers under a tenth of a turn: it finishes at most one.
                    if let Some(publish) = publish.take() {
                        result = publish(&turn, &self.points);
                    }
                }
                self.points.clear();
                self.whole = true;
                self.elapsed_ms = 0;
            }
            if self.points.len() < MAX_SCAN_POINTS {
                self.points.push(point);
            } else {
                self.dropped_points += 1;
            }
        }
        result
    }

    /// Forget the turn under way: packets were lost, so it would have a hole.
    fn restart(&mut self) {
        self.points.clear();
        self.whole = false;
        self.last_device_ms = None;
        self.elapsed_ms = 0;
    }
}

fn fill_scan(scan: &mut LaserScan, turn: &Turn, end_ns: u64, points: &[Point]) {
    scan.stamp_ns = end_ns.saturating_sub(turn.duration_ns);
    scan.duration_ns = turn.duration_ns;
    scan.seq = turn.seq;
    scan.speed_rad_s = -turn.speed_rad_s; // clockwise
    scan.n = points.len() as u32;
    // The slot may hold an older, longer scan.
    scan.angle = [0.0; MAX_SCAN_POINTS];
    scan.range = [0.0; MAX_SCAN_POINTS];
    scan.intensity = [0.0; MAX_SCAN_POINTS];
    for (i, point) in points.iter().enumerate() {
        scan.angle[i] = (-point.clockwise_deg.to_radians()).rem_euclid(TAU);
        scan.range[i] = match point.distance_mm {
            0 => f32::NAN,
            mm => f32::from(mm) / 1000.0,
        };
        scan.intensity[i] = f32::from(point.intensity);
    }
}

/// What has arrived since the last full turn, to explain a stall: a silent line, noise, or a rotor
/// that doesn't turn.
#[derive(Debug, Default)]
struct SinceTurn {
    packets: u32,
    bad_packets: u32,
    timeouts: u32,
    speed_deg_s: u16,
    reported: bool,
}

impl std::fmt::Display for SinceTurn {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{} packets, {} bad, {} read timeouts, last speed {} deg/s",
            self.packets, self.bad_packets, self.timeouts, self.speed_deg_s
        )
    }
}

pub struct Lidar {
    name: String,
    cfg: Config,
}

impl Lidar {
    /// The lidar in the setup's table `name`. Checks the table; the port is opened by `run`.
    pub fn open(setup: &Setup, name: &str) -> Result<Self, OpenError> {
        let cfg = Config::from_table(setup.device(name)?).map_err(|msg| OpenError::Config {
            device: name.into(),
            msg,
        })?;
        Ok(Self {
            name: name.into(),
            cfg,
        })
    }

    fn open_port(&self) -> Result<SerialTransport, DeviceError> {
        let path = match &self.cfg.port {
            PortSelector::Path(path) => path.clone(),
            PortSelector::UsbSerial(serial) => {
                serial_ports::find_port(serial).map_err(|e| DeviceError::Protocol(e.to_string()))?
            }
        };
        let mut port = SerialTransport::open(&path, self.cfg.baud)?;
        port.discard_input()?;
        eprintln!("{}: lidar on {path} at {} baud", self.name, self.cfg.baud);
        Ok(port)
    }

    /// Read packets until `stop`, passing each full turn (and when its last packet arrived) to `publish`.
    fn stream<T: Transport>(
        &self,
        open: impl Fn() -> Result<T, DeviceError>,
        stop: &AtomicBool,
        mut publish: impl FnMut(&Turn, u64, &[Point]) -> Result<(), DeviceError>,
    ) -> Result<(), DeviceError> {
        let mut port = open()?;
        let mut builder = ScanBuilder::new();
        let mut buf = [0u8; PACKET_BYTES];
        let mut kept = 0;
        let mut aligned = false;
        let mut bad_packets = 0u64;
        let mut last_packet = Instant::now();
        let mut timeouts_in_a_row = 0;
        let mut reopened = false;
        let mut last_turn = Instant::now();
        let mut since_turn = SinceTurn::default();
        while !stop.load(Ordering::Relaxed) {
            if last_packet.elapsed() > SILENCE_LIMIT {
                return Err(DeviceError::Protocol(format!(
                    "no valid packet for {SILENCE_LIMIT:?}: is the lidar powered and \
                     spinning, and is this its port and baud rate?"
                )));
            }
            if !since_turn.reported && last_turn.elapsed() > STALL_REPORT {
                since_turn.reported = true;
                eprintln!(
                    "{}: no full turn for {STALL_REPORT:?}: {since_turn}",
                    self.name
                );
            }
            match port.read_exact_timeout(&mut buf[kept..], READ_TIMEOUT) {
                Ok(()) => {}
                Err(e) if e.kind() == io::ErrorKind::TimedOut => {
                    // Part of a packet may have been read and lost.
                    since_turn.timeouts += 1;
                    kept = 0;
                    aligned = false;
                    builder.restart();
                    timeouts_in_a_row += 1;
                    if timeouts_in_a_row == TIMEOUTS_BEFORE_REOPEN {
                        eprintln!(
                            "{}: silent for {:?}: reopening the port",
                            self.name,
                            last_packet.elapsed()
                        );
                        drop(port); // it is held exclusively
                        port = open()?;
                        timeouts_in_a_row = 0;
                        reopened = true;
                    }
                    continue;
                }
                Err(e) => return Err(e.into()),
            }
            let end_ns = monotonic_ns();
            let Some(packet) = Packet::parse(&buf) else {
                if aligned {
                    bad_packets += 1;
                    since_turn.bad_packets += 1;
                    if bad_packets.is_power_of_two() {
                        eprintln!("{}: {bad_packets} bad packets", self.name);
                    }
                    aligned = false;
                    builder.restart();
                }
                kept = realign(&mut buf);
                continue;
            };
            kept = 0;
            aligned = true;
            timeouts_in_a_row = 0;
            if reopened {
                reopened = false;
                eprintln!(
                    "{}: streaming again after {:?}",
                    self.name,
                    last_packet.elapsed()
                );
            }
            last_packet = Instant::now();
            since_turn.packets += 1;
            since_turn.speed_deg_s = packet.speed_deg_s;
            builder.add(&packet, |turn, points| {
                publish(turn, end_ns, points)?;
                last_turn = Instant::now();
                since_turn = SinceTurn::default();
                Ok::<(), DeviceError>(())
            })?;
            if builder.dropped_points > 0 {
                return Err(DeviceError::Protocol(format!(
                    "a turn has more than {MAX_SCAN_POINTS} points: spinning too slowly?"
                )));
            }
        }
        Ok(())
    }
}

impl StreamDevice for Lidar {
    fn name(&self) -> &str {
        &self.name
    }

    fn kind(&self) -> StreamKind {
        StreamKind::Lidar
    }

    fn run(
        &mut self,
        node: &rt_node::Node,
        stop: &AtomicBool,
        published: &dyn Fn(),
    ) -> Result<(), DeviceError> {
        let publisher = node
            .publisher(&topics::scan(&self.name))
            .map_err(|e| DeviceError::Protocol(format!("publishing: {e}")))?;

        self.stream(
            || self.open_port(),
            stop,
            |turn, end_ns, points| {
                publisher
                    .publish_with(|scan| fill_scan(scan, turn, end_ns, points))
                    .map_err(|e| DeviceError::Protocol(format!("publishing: {e}")))?;
                published();
                Ok(())
            },
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::convert::Infallible;

    /// Recorded from an STL-19P.
    const RECORDED: &str = "542c050e6131a8016fa70143ac031bad038ab703d5bc03a5bb03adc003d9c503acc503acc703daca039d73340a00c4";

    fn recorded() -> [u8; PACKET_BYTES] {
        std::array::from_fn(|i| u8::from_str_radix(&RECORDED[2 * i..2 * i + 2], 16).unwrap())
    }

    /// A packet of 12 points 1° apart, `distance_mm` away.
    fn packet(start_deg: u16, device_ms: u16, distance_mm: u16) -> [u8; PACKET_BYTES] {
        let mut b = [0u8; PACKET_BYTES];
        b[..2].copy_from_slice(&HEADER);
        b[2..4].copy_from_slice(&3600u16.to_le_bytes());
        b[4..6].copy_from_slice(&(start_deg % 360 * 100).to_le_bytes());
        for k in 0..PACKET_POINTS {
            b[6 + 3 * k..8 + 3 * k].copy_from_slice(&distance_mm.to_le_bytes());
            b[8 + 3 * k] = k as u8;
        }
        b[42..44].copy_from_slice(&((start_deg + 11) % 360 * 100).to_le_bytes());
        b[44..46].copy_from_slice(&device_ms.to_le_bytes());
        b[46] = crc8(&b[..46]);
        b
    }

    #[test]
    fn parses_a_recorded_packet_and_refuses_a_corrupt_one() {
        let packet = Packet::parse(&recorded()).unwrap();
        assert_eq!((packet.speed_deg_s, packet.device_ms), (3589, 10));
        let (first, last) = (packet.points[0], packet.points[11]);
        assert!((first.clockwise_deg - 126.41).abs() < 1e-3);
        assert!((last.clockwise_deg - 134.27).abs() < 1e-3);
        assert_eq!((first.distance_mm, first.intensity), (424, 111));
        assert_eq!((last.distance_mm, last.intensity), (970, 157));
        for i in 0..PACKET_BYTES {
            let mut corrupt = recorded();
            corrupt[i] ^= 0x10;
            assert_eq!(Packet::parse(&corrupt), None, "byte {i}");
        }
    }

    #[test]
    fn realigns_on_the_next_packet_from_any_offset() {
        let packet = recorded();
        let stream: Vec<u8> = packet
            .iter()
            .cycle()
            .take(PACKET_BYTES * 8)
            .copied()
            .collect();
        for offset in 0..PACKET_BYTES {
            let mut bytes = stream[offset..].iter().copied();
            let mut buf = [0u8; PACKET_BYTES];
            let mut kept = 0;
            let found = (0..6).any(|_| {
                buf[kept..].fill_with(|| bytes.next().unwrap());
                let valid = Packet::parse(&buf).is_some();
                kept = realign(&mut buf);
                valid
            });
            assert!(found, "offset {offset}");
        }
    }

    #[test]
    fn publishes_whole_turns_split_at_the_front() {
        let mut builder = ScanBuilder::new();
        let mut turns = Vec::new();
        // From 186°, 12° per packet: the front (0°) falls inside a packet. The clock wraps on the way.
        for k in 0..80u16 {
            let bytes = packet((186 + 12 * k) % 360, (29_900 + 3 * k) % 30_000, 1000);
            let packet = Packet::parse(&bytes).unwrap();
            builder
                .add(&packet, |turn, points| {
                    turns.push((turn.seq, turn.duration_ns, points.to_vec()));
                    Ok::<(), Infallible>(())
                })
                .unwrap();
        }
        assert_eq!(turns.len(), 2);
        for (i, (seq, duration_ns, points)) in turns.iter().enumerate() {
            assert_eq!(*seq, i as u64 + 1);
            assert_eq!(*duration_ns, 90_000_000);
            assert_eq!(points.len(), 360);
            assert!(points[0].clockwise_deg.abs() < 1e-3);
            assert!((points[359].clockwise_deg - 359.0).abs() < 1e-3);
        }
    }

    #[test]
    fn scans_are_right_handed_in_metres() {
        let mut scan: Box<LaserScan> = bytemuck::zeroed_box();
        scan.range[2] = 5.0; // left over from a longer scan
        let turn = Turn {
            seq: 7,
            duration_ns: 100,
            speed_rad_s: 6.0,
        };
        // 90° clockwise from the front is the sensor's right: -y.
        let right = Point {
            clockwise_deg: 90.0,
            distance_mm: 1500,
            intensity: 200,
        };
        let nothing = Point {
            distance_mm: 0,
            ..right
        };
        fill_scan(&mut scan, &turn, 1000, &[right, nothing]);
        assert_eq!((scan.stamp_ns, scan.duration_ns, scan.seq), (900, 100, 7));
        assert_eq!((scan.n, scan.intensity[0], scan.range[2]), (2, 200.0, 0.0));
        assert_eq!(scan.speed_rad_s, -6.0);
        let points: Vec<_> = scan.points().collect();
        assert_eq!(points.len(), 1);
        let ([x, y], intensity) = points[0];
        assert!(x.abs() < 1e-5 && (y + 1.5).abs() < 1e-5, "{x} {y}");
        assert_eq!(intensity, 200.0);
        assert!(scan.range[1].is_nan());
    }

    /// Streams 12°-long packets until `silent_after` of them, then times out until reopened.
    struct FakePort {
        sent: u16,
        silent_after: u16,
    }

    impl Transport for FakePort {
        fn write_all(&mut self, _: &[u8]) -> io::Result<()> {
            Ok(())
        }
        fn read_exact_timeout(&mut self, buf: &mut [u8], _: Duration) -> io::Result<()> {
            if self.sent == self.silent_after {
                return Err(io::ErrorKind::TimedOut.into());
            }
            buf.copy_from_slice(&packet(12 * (self.sent % 30), 3 * self.sent, 1000));
            self.sent += 1;
            Ok(())
        }
        fn discard_input(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    #[test]
    fn reopens_a_silent_port_and_never_publishes_a_turn_with_a_hole() {
        let lidar = Lidar {
            name: "fake".into(),
            cfg: Config::from_table(&"port = \"fake\"".parse().unwrap()).unwrap(),
        };
        let opened = std::cell::Cell::new(0);
        let stop = AtomicBool::new(false);
        let mut turns = Vec::new();
        let open = || {
            opened.set(opened.get() + 1);
            Ok(FakePort {
                sent: 0,
                // Mid-turn, after one full turn on each opening.
                silent_after: 75,
            })
        };
        lidar
            .stream(open, &stop, |turn, _, points| {
                turns.push((turn.seq, points.len()));
                stop.store(turns.len() == 3, Ordering::Relaxed);
                Ok(())
            })
            .unwrap();
        assert_eq!(opened.get(), 3);
        assert_eq!(turns, [(1, 360), (2, 360), (3, 360)]);
    }

    #[test]
    fn reads_its_setup_table() {
        let config = |text: &str| Config::from_table(&text.parse().unwrap());
        assert_eq!(
            config("driver = \"ldrobot\"\nusb_serial = \"0001\"").unwrap(),
            Config {
                port: PortSelector::UsbSerial("0001".into()),
                baud: 230_400
            }
        );
        for (text, error) in [
            ("", "exactly one of usb_serial or port"),
            ("usb_serial = \"a\"\nport = \"b\"", "exactly one of"),
            ("port = 1", "port must be a nonempty string"),
            ("port = \"a\"\nbaud = 0", "baud must be a positive"),
            ("port = \"a\"\nrate = 1", "unknown key \"rate\""),
        ] {
            let e = config(text).unwrap_err();
            assert!(e.contains(error), "{text}: {e}");
        }
    }
}
