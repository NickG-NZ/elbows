//! USB webcams (UVC; AVFoundation on macOS, V4L2 on Linux, through `nokhwa`). A stream device: on
//! its own thread it captures frames, converts them to RGB and publishes each on
//! `<robot>/camera/<device>` (`rt_core::topics::camera`), in shared memory.
//!
//! Setup table (`driver = "uvc"`):
//!
//! ```toml
//! [devices.wrist_camera]
//! driver = "uvc"
//! name = "USB Camera"     # which one: exactly one of name, unique_id or index (`robotctl devices cameras`)
//! width = 640             # requested; the closest mode the camera has is used
//! height = 480
//! fps = 30
//! ```
//!
//! Prefer `name` when no other connected camera shares it. On macOS a camera without a USB serial
//! number gets a unique ID derived from its USB port and bus, which changes when it is replugged
//! elsewhere or the buses are renumbered. An index changes with what else is connected.
//!
//! Two cameras are two tables, each with its own topic and calibration file
//! (`<setup>/calibration/<device>_calib.toml`; none is read yet).
//!
//! On macOS the process needs camera permission: the first run asks for it for your terminal app.

use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use nokhwa::pixel_format::{FormatDecoder, RgbFormat};
use nokhwa::utils::{
    ApiBackend, CameraFormat, CameraIndex, CameraInfo, RequestedFormat, RequestedFormatType,
};
use rt_core::msgs::{MAX_IMAGE_BYTES, PixelFormat};
use rt_core::time::monotonic_ns;
use rt_core::topics;

use crate::setup::Setup;
use crate::{DeviceError, OpenError, StreamDevice, StreamKind};

/// The `driver` of a webcam's setup table.
pub const DRIVER: &str = "uvc";
const KEYS: [&str; 7] = [
    "driver",
    "name",
    "unique_id",
    "index",
    "width",
    "height",
    "fps",
];
const PERMISSION_WAIT: Duration = Duration::from_secs(30);

/// Which camera a setup table means, as `list` shows them.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Selector {
    Name(String),
    UniqueId(String),
    Index(u32),
}

impl std::fmt::Display for Selector {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Name(name) => write!(f, "name {name:?}"),
            Self::UniqueId(id) => write!(f, "unique_id {id:?}"),
            Self::Index(index) => write!(f, "index {index}"),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Config {
    pub camera: Selector,
    pub width: u32,
    pub height: u32,
    pub fps: u32,
}

impl Config {
    pub fn from_table(table: &toml::Table) -> Result<Self, String> {
        if let Some(k) = table.keys().find(|k| !KEYS.contains(&k.as_str())) {
            return Err(format!("unknown key {k:?}"));
        }
        let string = |key: &str| -> Result<Option<String>, String> {
            match table.get(key) {
                None => Ok(None),
                Some(toml::Value::String(s)) if !s.is_empty() => Ok(Some(s.clone())),
                Some(_) => Err(format!("{key} must be a nonempty string")),
            }
        };
        let index = match table.get("index") {
            None => None,
            Some(v) => Some(
                v.as_integer()
                    .and_then(|v| u32::try_from(v).ok())
                    .ok_or("index must be a nonnegative integer")?,
            ),
        };
        let camera = match (string("name")?, string("unique_id")?, index) {
            (Some(name), None, None) => Selector::Name(name),
            (None, Some(id), None) => Selector::UniqueId(id),
            (None, None, Some(index)) => Selector::Index(index),
            _ => {
                return Err(
                    "set exactly one of name, unique_id or index (see `robotctl devices \
                            cameras`)"
                        .into(),
                );
            }
        };
        let int = |key: &str, default: u32| -> Result<u32, String> {
            match table.get(key) {
                None => Ok(default),
                Some(v) => v
                    .as_integer()
                    .and_then(|v| u32::try_from(v).ok())
                    .filter(|&v| v > 0)
                    .ok_or(format!("{key} must be a positive integer")),
            }
        };
        let cfg = Self {
            camera,
            width: int("width", 640)?,
            height: int("height", 480)?,
            fps: int("fps", 30)?,
        };
        if rgb_bytes(cfg.width, cfg.height) > MAX_IMAGE_BYTES {
            return Err(format!(
                "{}x{} is larger than an image message holds ({MAX_IMAGE_BYTES} bytes of RGB)",
                cfg.width, cfg.height
            ));
        }
        Ok(cfg)
    }
}

/// A camera the OS reports.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Listed {
    pub index: String,
    pub name: String,
    /// The backend's unique ID (on macOS) or device path and details (on Linux).
    pub unique_id: String,
}

/// The cameras connected now. Doesn't open any of them.
pub fn list() -> Result<Vec<Listed>, String> {
    let cameras = nokhwa::query(ApiBackend::Auto).map_err(|e| format!("listing cameras: {e}"))?;
    Ok(cameras.iter().map(listed).collect())
}

fn listed(info: &CameraInfo) -> Listed {
    Listed {
        index: info.index().to_string(),
        name: info.human_name(),
        unique_id: info.misc(),
    }
}

/// The one connected camera `wanted` selects.
fn select<'a>(cameras: &'a [Listed], wanted: &Selector) -> Result<&'a Listed, String> {
    let matches: Vec<&Listed> = cameras
        .iter()
        .filter(|c| match wanted {
            Selector::Name(name) => &c.name == name,
            Selector::UniqueId(id) => &c.unique_id == id,
            Selector::Index(index) => c.index == index.to_string(),
        })
        .collect();
    match matches[..] {
        [one] => Ok(one),
        [] => {
            let connected: Vec<String> = cameras
                .iter()
                .map(|c| format!("{} ({}: {})", c.name, c.index, c.unique_id))
                .collect();
            Err(format!("no camera with {wanted}; connected: {connected:?}"))
        }
        _ => Err(format!(
            "{wanted} matches {} cameras; select by unique_id",
            matches.len()
        )),
    }
}

fn rgb_bytes(width: u32, height: u32) -> usize {
    width as usize * height as usize * 3
}

pub struct Camera {
    name: String,
    cfg: Config,
}

impl Camera {
    /// The camera in the setup's table `name`. Checks the table; the camera is opened by `run`.
    pub fn open(setup: &Setup, name: &str) -> Result<Self, OpenError> {
        let table = setup.device(name)?;
        let cfg = Config::from_table(table).map_err(|msg| OpenError::Config {
            device: name.into(),
            msg,
        })?;
        Ok(Self {
            name: name.into(),
            cfg,
        })
    }
}

impl StreamDevice for Camera {
    fn name(&self) -> &str {
        &self.name
    }

    fn kind(&self) -> StreamKind {
        StreamKind::Camera
    }

    fn run(
        &mut self,
        node: &rt_node::Node,
        stop: &AtomicBool,
        published: &dyn Fn(),
    ) -> Result<(), DeviceError> {
        let fail =
            |what: &str, e: &dyn std::fmt::Display| DeviceError::Protocol(format!("{what}: {e}"));
        wait_for_permission()?;
        let cameras = list().map_err(DeviceError::Protocol)?;
        let chosen = select(&cameras, &self.cfg.camera).map_err(DeviceError::Protocol)?;
        let index = match chosen.index.parse() {
            Ok(i) => CameraIndex::Index(i),
            Err(_) => CameraIndex::String(chosen.index.clone()),
        };
        // AVFoundation may expose decoded YUYV rather than the USB camera's MJPEG.
        // Avoid compatible_camera_formats(): nokhwa 0.10.11's AVFoundation
        // compatible_list_by_resolution incorrectly excludes the requested codec.
        let mut errors = Vec::new();
        let mut opened = None;
        for &codec in RgbFormat::FORMATS {
            let wanted =
                CameraFormat::new_from(self.cfg.width, self.cfg.height, codec, self.cfg.fps);
            let request = RequestedFormat::new::<RgbFormat>(RequestedFormatType::Closest(wanted));
            match nokhwa::Camera::new(index.clone(), request) {
                Ok(camera) => {
                    opened = Some(camera);
                    break;
                }
                Err(error) => errors.push(format!("{codec:?}: {error}")),
            }
        }
        let mut camera = opened.ok_or_else(|| {
            DeviceError::Protocol(format!("opening {}: {}", chosen.name, errors.join("; ")))
        })?;
        camera.open_stream().map_err(|e| fail("starting", &e))?;
        let mode = camera.camera_format();
        let (width, height) = (mode.width(), mode.height());
        let len = rgb_bytes(width, height);
        if len > MAX_IMAGE_BYTES {
            let _ = camera.stop_stream();
            return Err(DeviceError::Protocol(format!(
                "the camera chose {width}x{height}, larger than an image message holds; lower \
                 width and height"
            )));
        }
        eprintln!(
            "{}: {} at {width}x{height}, {} fps ({:?})",
            self.name,
            chosen.name,
            mode.frame_rate(),
            mode.format()
        );

        let publisher = node
            .publisher(&topics::camera(&self.name))
            .map_err(|e| fail("publishing", &e))?;
        let mut rgb = vec![0u8; len];
        let mut seq = 0u64;
        let mut bad = 0u64;
        while !stop.load(Ordering::Relaxed) {
            let frame = camera.frame().map_err(|e| fail("capturing", &e))?;
            let stamp_ns = monotonic_ns();
            let res = frame.resolution();
            if (res.width(), res.height()) != (width, height)
                || frame.decode_image_to_buffer::<RgbFormat>(&mut rgb).is_err()
            {
                bad += 1; // a corrupt or odd-sized frame: skip it
                if bad.is_power_of_two() {
                    eprintln!("{}: {bad} frames dropped (undecodable)", self.name);
                }
                continue;
            }
            seq += 1;
            publisher
                .publish_with(|img| {
                    img.stamp_ns = stamp_ns;
                    img.seq = seq;
                    (img.width, img.height) = (width, height);
                    img.format = PixelFormat::Rgb8 as u32;
                    img.len = len as u32;
                    img.data[..len].copy_from_slice(&rgb);
                })
                .map_err(|e| fail("publishing", &e))?;
            published();
        }
        camera.stop_stream().map_err(|e| fail("stopping", &e))
    }
}

/// On macOS, ask for camera permission if not yet granted, and wait for the answer.
fn wait_for_permission() -> Result<(), DeviceError> {
    if nokhwa::nokhwa_check() {
        return Ok(());
    }
    nokhwa::nokhwa_initialize(|_| {});
    let deadline = Instant::now() + PERMISSION_WAIT;
    while Instant::now() < deadline {
        if nokhwa::nokhwa_check() {
            return Ok(());
        }
        std::thread::sleep(Duration::from_millis(200));
    }
    Err(DeviceError::Protocol(
        "no camera permission: allow your terminal in System Settings → Privacy & Security → \
         Camera"
            .into(),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn table(toml: &str) -> toml::Table {
        toml.parse().unwrap()
    }

    #[test]
    fn reads_its_setup_table() {
        let cfg = Config::from_table(&table("driver = \"uvc\"\nname = \"USB Camera\"\nfps = 15"));
        assert_eq!(
            cfg.unwrap(),
            Config {
                camera: Selector::Name("USB Camera".into()),
                width: 640,
                height: 480,
                fps: 15
            }
        );
        assert_eq!(
            Config::from_table(&table("index = 1")).unwrap().camera,
            Selector::Index(1)
        );
        assert_eq!(
            Config::from_table(&table("unique_id = \"B\""))
                .unwrap()
                .camera,
            Selector::UniqueId("B".into())
        );
        for (setup, error) in [
            ("", "set exactly one of name"),
            ("name = \"x\"\nindex = 1", "set exactly one of name"),
            ("camera = \"x\"", "unknown key \"camera\""),
            ("name = 1", "name must be a nonempty string"),
            ("index = -1", "index must be a nonnegative integer"),
            ("name = \"x\"\nfsp = 30", "unknown key \"fsp\""),
            (
                "name = \"x\"\nwidth = 0",
                "width must be a positive integer",
            ),
            (
                "name = \"x\"\nwidth = 1920\nheight = 1080",
                "larger than an image message",
            ),
        ] {
            let e = Config::from_table(&table(setup)).unwrap_err();
            assert!(e.contains(error), "{setup}: {e}");
        }
    }

    #[test]
    fn reads_the_example_setup() {
        let example = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../../hardware/setups/example");
        let setup = Setup::load(example).unwrap();
        let cfg = Config::from_table(setup.device("wrist_camera").unwrap()).unwrap();
        assert_eq!(cfg.camera, Selector::Name("USB Camera".into()));
    }

    #[test]
    fn selects_by_name_unique_id_or_index() {
        let cam = |index: &str, name: &str, id: &str| Listed {
            index: index.into(),
            name: name.into(),
            unique_id: id.into(),
        };
        let cams = [
            cam("0", "MacBook Air Camera", "A"),
            cam("1", "USB Camera", "B"),
            cam("2", "USB Camera", "C"),
        ];
        let name = |n: &str| Selector::Name(n.into());
        let id = |i: &str| Selector::UniqueId(i.into());
        assert_eq!(select(&cams, &id("A")).unwrap().index, "0");
        assert_eq!(
            select(&cams, &name("MacBook Air Camera")).unwrap().index,
            "0"
        );
        assert_eq!(select(&cams, &id("C")).unwrap().index, "2");
        assert_eq!(select(&cams, &Selector::Index(1)).unwrap().unique_id, "B");
        // A name never matches an ID or index, or the reverse.
        assert!(select(&cams, &name("A")).is_err());
        assert!(select(&cams, &name("1")).is_err());
        let e = select(&cams, &name("USB Camera")).unwrap_err();
        assert!(e.contains("matches 2 cameras"), "{e}");
        let e = select(&cams, &name("Logitech")).unwrap_err();
        assert!(e.contains("no camera"), "{e}");
    }
}
