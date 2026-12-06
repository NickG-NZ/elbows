//! Robot setups: one directory per physical rig, e.g. `hardware/setups/so101/` (its `setup.toml`
//! is committed; calibration stays local; template `hardware/setups/example/`). Nothing assumes a default setup, so the same code runs any
//! robot given its directory.
//!
//! ```text
//! hardware/setups/<setup>/
//!   setup.toml                       devices on this rig
//!   calibration/<device>_calib.toml  this rig's in-situ calibration of each device (`calibration`)
//! hardware/devices/<serial>_calib.toml  per-unit characterization, follows the hardware
//! ```
//!
//! `setup.toml` has one `[devices.<name>]` table per device on the rig, keyed by a name you choose.
//! `driver` says what kind of device it is (`feetech` servos on a USB serial bus, a CAN bus of BLDC
//! drives, an IMU, …); the other keys are whatever that driver needs. Other top-level tables hold
//! tools' settings (`[robotd]`, `[robotlog]`, …).
//!
//! ```toml
//! [devices.motor_bus]
//! driver = "feetech"
//! usb_serial = "5C93150591"
//! ```

use std::path::{Path, PathBuf};

pub const SETUP_FILE: &str = "setup.toml";

/// `setup.toml` inside a setup directory; a path to the file itself is accepted as is.
pub fn setup_file(path: impl AsRef<Path>) -> PathBuf {
    let path = path.as_ref();
    if path.is_dir() {
        path.join(SETUP_FILE)
    } else {
        path.to_path_buf()
    }
}

#[derive(Debug, thiserror::Error)]
pub enum SetupError {
    #[error("no setup file {0}; copy hardware/setups/example/ and fill it in")]
    Missing(PathBuf),
    #[error("{path}: {msg}")]
    Invalid { path: PathBuf, msg: String },
    #[error("no [devices.{device}] in {path}; have {have:?}")]
    NoDevice {
        device: String,
        path: PathBuf,
        have: Vec<String>,
    },
}

#[derive(Debug, Clone)]
pub struct Setup {
    path: PathBuf,
    dir: PathBuf,
    devices: toml::Table,
}

impl Setup {
    /// Load a setup from its directory (or its `setup.toml`).
    pub fn load(path: impl AsRef<Path>) -> Result<Self, SetupError> {
        let path = setup_file(path);
        let text = std::fs::read_to_string(&path).map_err(|_| SetupError::Missing(path.clone()))?;
        let mut tables: toml::Table =
            text.parse()
                .map_err(|e: toml::de::Error| SetupError::Invalid {
                    path: path.clone(),
                    msg: e.to_string(),
                })?;
        let invalid = |msg: String| SetupError::Invalid {
            path: path.clone(),
            msg,
        };
        if let Some((name, _)) = tables.iter().find(|(_, v)| !v.is_table()) {
            return Err(invalid(format!("top-level key {name:?} must be a [table]")));
        }
        // The layout before `[devices]`: a device table at the top level.
        if let Some((name, _)) = tables
            .iter()
            .find(|(name, v)| *name != "devices" && v.get("driver").is_some())
        {
            return Err(invalid(format!(
                "[{name}] looks like a device; device tables are now [devices.{name}]"
            )));
        }
        let devices = match tables.remove("devices") {
            None => toml::Table::new(),
            Some(toml::Value::Table(devices)) => devices,
            Some(_) => unreachable!("checked above: every top-level value is a table"),
        };
        if let Some((name, _)) = devices.iter().find(|(_, v)| !v.is_table()) {
            return Err(invalid(format!(
                "devices.{name} must be a [devices.{name}] table"
            )));
        }
        let dir = path.parent().map_or_else(PathBuf::new, Path::to_path_buf);
        Ok(Self { path, dir, devices })
    }

    /// The `setup.toml` this was loaded from.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// The setup directory.
    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// Where this rig's in-situ calibration of `device` (its table name, e.g. `motor_bus` or
    /// `wrist_camera`) lives (may not exist yet): `calibration/<device>_calib.toml`.
    pub fn calibration_path(&self, device: &str) -> PathBuf {
        self.dir
            .join("calibration")
            .join(format!("{device}_calib.toml"))
    }

    /// Where the characterization of the unit with this serial lives (may not exist yet):
    /// `hardware/devices/<serial>_calib.toml`, two levels above the setup directory.
    pub fn characterization_path(&self, serial: &str) -> PathBuf {
        let hardware = self
            .dir
            .parent()
            .and_then(Path::parent)
            .unwrap_or(Path::new("."));
        hardware
            .join("devices")
            .join(format!("{serial}_calib.toml"))
    }

    /// A device's table.
    pub fn device(&self, name: &str) -> Result<&toml::Table, SetupError> {
        self.devices
            .get(name)
            .and_then(|v| v.as_table())
            .ok_or_else(|| SetupError::NoDevice {
                device: name.into(),
                path: self.path.clone(),
                have: self.devices.keys().cloned().collect(),
            })
    }

    /// A string key of a device's table, e.g. its `usb_serial`.
    pub fn device_str(&self, name: &str, key: &str) -> Result<&str, SetupError> {
        self.device(name)?
            .get(key)
            .and_then(|v| v.as_str())
            .ok_or_else(|| SetupError::Invalid {
                path: self.path.clone(),
                msg: format!("[devices.{name}] has no string {key:?}"),
            })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A setup directory `<tmp>/hardware/setups/<name>/` holding `setup.toml`.
    fn write(name: &str, text: &str) -> PathBuf {
        let dir = std::env::temp_dir()
            .join(format!("rt-devices-setup-{}", std::process::id()))
            .join("hardware/setups")
            .join(name);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join(SETUP_FILE), text).unwrap();
        dir
    }

    #[test]
    fn loads_by_directory_or_file_and_derives_calibration_paths() {
        let dir = write("desk", "[devices.motor_bus]\nusb_serial = \"A\"\n");
        let by_dir = Setup::load(&dir).unwrap();
        let by_file = Setup::load(dir.join(SETUP_FILE)).unwrap();
        assert_eq!(by_dir.dir(), by_file.dir());
        assert_eq!(
            by_dir.calibration_path("motor_bus"),
            dir.join("calibration/motor_bus_calib.toml")
        );
        let hardware = dir.parent().unwrap().parent().unwrap();
        assert_eq!(
            by_dir.characterization_path("A"),
            hardware.join("devices/A_calib.toml")
        );
    }

    #[test]
    fn each_setup_is_its_own_file() {
        let a = Setup::load(write("desk", "[devices.motor_bus]\nusb_serial = \"A\"\n")).unwrap();
        let b = Setup::load(write(
            "lab",
            "[devices.motor_bus]\nusb_serial = \"B\"\n[devices.imu]\nbus = 1\naddress = 0x68\n\
             [robotd]\njoints = []\n",
        ))
        .unwrap();
        assert_eq!(a.device_str("motor_bus", "usb_serial").unwrap(), "A");
        assert_eq!(b.device_str("motor_bus", "usb_serial").unwrap(), "B");
        assert_eq!(b.device("imu").unwrap()["address"].as_integer(), Some(0x68));
        assert!(matches!(a.device("imu"), Err(SetupError::NoDevice { .. })));
        // Tool settings are not devices.
        assert!(matches!(
            b.device("robotd"),
            Err(SetupError::NoDevice { .. })
        ));
        assert!(matches!(
            b.device_str("imu", "usb_serial"),
            Err(SetupError::Invalid { .. })
        ));
    }

    #[test]
    fn rejects_missing_and_malformed_files() {
        assert!(matches!(
            Setup::load("/nonexistent/setup.toml"),
            Err(SetupError::Missing(_))
        ));
        assert!(matches!(
            Setup::load(write("flat", "usb_serial = \"A\"\n")),
            Err(SetupError::Invalid { .. })
        ));
        assert!(matches!(
            Setup::load(write("broken", "[motor_bus\n")),
            Err(SetupError::Invalid { .. })
        ));
        assert!(matches!(
            Setup::load(write("loose", "[devices]\nmotor_bus = 1\n")),
            Err(SetupError::Invalid { .. })
        ));
    }

    #[test]
    fn rejects_the_layout_before_devices_tables() {
        let e = Setup::load(write("old", "[motor_bus]\ndriver = \"feetech\"\n")).unwrap_err();
        assert!(
            e.to_string()
                .contains("device tables are now [devices.motor_bus]"),
            "{e}"
        );
    }
}
