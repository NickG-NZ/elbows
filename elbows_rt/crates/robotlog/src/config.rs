//! Recorder settings from the rig's `[robotlog]` table, and the robot's name from `[robotd] name`.
//! Other setup tables are ignored.
use std::path::{Path, PathBuf};
use std::time::Duration;

use rt_core::diagnostics::unix_ns;
use rt_core::topics::{PLAN, POLICY_PREDICTION, SCAN_MAX_BUFFER, STATE, STATUS};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, Default, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Compression {
    None,
    #[default]
    Zstd,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct Buffers {
    pub state: usize,
    pub plan: usize,
    pub status: usize,
    pub policy_prediction: usize,
    /// Turns, for each lidar in `lidars`.
    pub scan: usize,
}

impl Default for Buffers {
    fn default() -> Self {
        Self {
            state: STATE.max_buffer,
            plan: PLAN.max_buffer,
            status: STATUS.max_buffer,
            policy_prediction: POLICY_PREDICTION.max_buffer,
            scan: SCAN_MAX_BUFFER,
        }
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct Config {
    /// The robot to record: `[robotd] name` in the setup, or `--robot`. Not a `[robotlog]` key.
    #[serde(skip)]
    pub robot: Option<String>,
    /// Relative to the directory containing setup.toml when loaded from a setup.
    pub output_dir: PathBuf,
    /// Local robotd's Zenoh endpoint; telemetry still uses shared memory.
    pub endpoint: String,
    pub topics: Vec<String>,
    pub diagnostics: bool,
    /// Reserved selection: nonempty values fail until camera recording is implemented.
    pub cameras: Vec<String>,
    /// Lidars to record, by device name: every turn of each, on `scan/<device>`. Default: none.
    pub lidars: Vec<String>,
    pub buffers: Buffers,
    pub diagnostic_queue_capacity: usize,
    pub writer_queue_capacity: usize,
    pub poll_interval_ms: u64,
    pub flush_interval_ms: u64,
    pub chunk_size_bytes: u64,
    pub compression: Compression,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            robot: None,
            output_dir: "recordings".into(),
            endpoint: rt_node::DEFAULT_ENDPOINT.into(),
            topics: vec![
                "state".into(),
                "plan".into(),
                "status".into(),
                "policy_prediction".into(),
            ],
            diagnostics: true,
            cameras: Vec::new(),
            lidars: Vec::new(),
            buffers: Buffers::default(),
            diagnostic_queue_capacity: 1024,
            writer_queue_capacity: 4096,
            poll_interval_ms: 1,
            flush_interval_ms: 1000,
            chunk_size_bytes: 1024 * 1024,
            compression: Compression::Zstd,
        }
    }
}

impl Config {
    /// Accept either the setup directory or setup.toml. Require the table to catch wrong rigs.
    pub fn load(path: &Path) -> Result<Self, String> {
        let path = if path.is_dir() {
            path.join("setup.toml")
        } else {
            path.to_path_buf()
        };
        let text =
            std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        let mut config = Self::parse(&text).map_err(|e| format!("{}: {e}", path.display()))?;
        if config.output_dir.is_relative() {
            config.output_dir = path
                .parent()
                .unwrap_or(Path::new("."))
                .join(&config.output_dir);
        }
        Ok(config)
    }

    fn parse(text: &str) -> Result<Self, String> {
        #[derive(Deserialize)]
        struct Robotd {
            name: Option<String>,
        }
        #[derive(Deserialize)]
        struct Setup {
            robotlog: toml::Table,
            robotd: Option<Robotd>,
        }
        let setup = toml::from_str::<Setup>(text).map_err(|e| e.to_string())?;
        if setup.robotlog.contains_key("robot") {
            return Err("robotlog.robot moved: name the robot with [robotd] name".into());
        }
        let mut config = Config::deserialize(setup.robotlog).map_err(|e| e.to_string())?;
        config.robot = setup.robotd.and_then(|robotd| robotd.name);
        config.validate()?;
        Ok(config)
    }

    pub fn validate(&self) -> Result<(), String> {
        if let Some(robot) = &self.robot {
            validate_robot(robot)?;
        }
        if self.output_dir.as_os_str().is_empty() {
            return Err("robotlog.output_dir must not be empty".into());
        }
        if self.endpoint.trim().is_empty() {
            return Err("robotlog.endpoint must not be empty".into());
        }
        for topic in &self.topics {
            if !["state", "plan", "status", "policy_prediction"].contains(&topic.as_str()) {
                return Err(format!(
                    "unsupported robotlog topic {topic:?}; choose state, plan, status, policy_prediction"
                ));
            }
        }
        let mut topics = self.topics.clone();
        topics.sort();
        topics.dedup();
        if topics.len() != self.topics.len() {
            return Err("robotlog.topics contains duplicates".into());
        }
        if let Some((_, repeated)) = self
            .lidars
            .iter()
            .enumerate()
            .find(|(i, name)| self.lidars[..*i].contains(name))
        {
            return Err(format!("robotlog.lidars names {repeated:?} twice"));
        }
        if self.topics.is_empty() && self.lidars.is_empty() && !self.diagnostics {
            return Err("robotlog must enable a topic, a lidar or diagnostics".into());
        }
        if !self.cameras.is_empty() {
            return Err("camera recording is not implemented; keep robotlog.cameras = []".into());
        }
        for (name, capacity, maximum) in [
            ("state", self.buffers.state, STATE.max_buffer),
            ("plan", self.buffers.plan, PLAN.max_buffer),
            ("status", self.buffers.status, STATUS.max_buffer),
            (
                "policy_prediction",
                self.buffers.policy_prediction,
                POLICY_PREDICTION.max_buffer,
            ),
            ("scan", self.buffers.scan, SCAN_MAX_BUFFER),
        ] {
            if capacity == 0 || capacity > maximum {
                return Err(format!("robotlog.buffers.{name} must be 1..={maximum}"));
            }
        }
        for (name, value) in [
            (
                "diagnostic_queue_capacity",
                self.diagnostic_queue_capacity as u64,
            ),
            ("writer_queue_capacity", self.writer_queue_capacity as u64),
            ("poll_interval_ms", self.poll_interval_ms),
            ("flush_interval_ms", self.flush_interval_ms),
            ("chunk_size_bytes", self.chunk_size_bytes),
        ] {
            if value == 0 {
                return Err(format!("robotlog.{name} must be positive"));
            }
        }
        Ok(())
    }

    /// Every lidar to record must be one robotd runs: otherwise nothing would be recorded, silently.
    pub fn check_lidars(&self, running: &[String]) -> Result<(), String> {
        match self.lidars.iter().find(|name| !running.contains(name)) {
            Some(name) => Err(format!(
                "robotlog.lidars: robotd isn't running a lidar named {name:?}; it runs {running:?}"
            )),
            None => Ok(()),
        }
    }

    pub fn records(&self, topic: &str) -> bool {
        self.topics.iter().any(|name| name == topic)
    }
    pub fn poll_interval(&self) -> Duration {
        Duration::from_millis(self.poll_interval_ms)
    }
    pub fn flush_interval(&self) -> Duration {
        Duration::from_millis(self.flush_interval_ms)
    }

    pub fn output_path(&self, robot: &str) -> PathBuf {
        self.output_dir
            .join(format!("{robot}-{}-{}.mcap", unix_ns(), std::process::id()))
    }
}

pub fn validate_robot(robot: &str) -> Result<(), String> {
    if robot.is_empty()
        || !robot
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
    {
        return Err("robot name must contain only letters, digits, '_' or '-'".into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_recorder_table_and_defaults_without_reading_device_settings() {
        let config = Config::parse("[devices.motor_bus]\nport = 'unused'\n[robotd]\nname = 'so101'\n[robotlog]\ncompression = 'none'\n[robotlog.buffers]\nstate = 8\n").unwrap();
        assert_eq!(config.robot.as_deref(), Some("so101"));
        assert!(matches!(config.compression, Compression::None));
        assert_eq!(config.buffers.state, 8);
        assert_eq!(config.buffers.plan, PLAN.max_buffer);
        assert_eq!(config.writer_queue_capacity, 4096);
        assert!(config.cameras.is_empty());
        assert!(config.lidars.is_empty());
    }

    #[test]
    fn selects_lidars_robotd_runs() {
        let config = Config::parse(
            "[robotlog]\ntopics = []\ndiagnostics = false\nlidars = ['front', 'rear']\n",
        )
        .unwrap();
        let running = |names: &[&str]| names.iter().map(|n| n.to_string()).collect::<Vec<_>>();
        assert_eq!(config.check_lidars(&running(&["rear", "front"])), Ok(()));
        let e = config.check_lidars(&running(&["front"])).unwrap_err();
        assert!(e.contains("\"rear\""), "{e}");
        assert_eq!(Config::default().check_lidars(&[]), Ok(()));
    }

    #[test]
    fn rejects_invalid_or_unsupported_settings() {
        for setting in [
            "writer_queue_capacity = 0",
            "diagnostic_queue_capacity = 0",
            "[robotlog.buffers]\npolicy_prediction = 0",
            "poll_interval_ms = 0",
            "flush_interval_ms = 0",
            "chunk_size_bytes = 0",
            "topics = ['camera/wrist']",
            "topics = ['state', 'state']",
            "topics = []\ndiagnostics = false",
            "cameras = ['wrist_camera']",
            "lidars = ['lidar', 'lidar']",
            "[robotlog.buffers]\nscan = 0",
            "compression = 'typo'",
            "unkown = 1",
            "output_dir = ''",
            "endpoint = ''",
            "robot = 'so101'",
            "[robotlog.buffers]\nstate = 257",
            "[robotlog.buffers]\nplan = 0",
        ] {
            assert!(
                Config::parse(&format!("[robotlog]\n{setting}\n")).is_err(),
                "accepted {setting}"
            );
        }
        assert!(Config::parse("[robotd]\ndevices = []").is_err());
        assert!(Config::parse("[robotd]\nname = '../bad'\n[robotlog]\n").is_err());
        let e = Config::parse("[robotlog]\nrobot = 'so101'\n").unwrap_err();
        assert!(e.contains("[robotd] name"), "{e}");
    }

    #[test]
    fn example_setup_is_valid_and_output_is_relative_to_setup() {
        let directory =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../hardware/setups/example");
        let config = Config::load(&directory).unwrap();
        assert_eq!(config.output_dir, directory.join("recordings"));
        assert!(config.cameras.is_empty());
        assert_eq!(
            Config::load(&directory.join("setup.toml"))
                .unwrap()
                .output_dir,
            config.output_dir
        );
    }
}
