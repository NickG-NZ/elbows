//! `robotd` settings: the `[robotd]` table of the robot's `setup.toml`
//! (`hardware/setups/<setup>/setup.toml`). Its `[devices.<name>]` tables belong to device drivers.
//!
//! The robot is described here, not in code: `joints` names its joints, in the order every message
//! and plan uses (at most `rt_core::msgs::MAX_JOINTS`; `joints = []` for a rig with only sensors).
//!
//! ```toml
//! [robotd]
//! name = "arm"              # the robot's name: its topics are <name>/…; `--robot` overrides it
//! joints = ["shoulder", "elbow", "wrist"]
//! devices = ["motor_bus"]   # device tables robotd drives; none: no hardware, measured = commanded
//! rate_hz = 200
//! max_consecutive_overruns = 10     # late cycles in a row before Fault
//! max_consecutive_read_errors = 3   # failed reads of one device in a row before Fault
//!
//! [robotd.rt]
//! cpu = 3
//! priority = 80
//! lock_memory = true
//! required = true          # fail rather than run without RT scheduling
//!
//! [robotd.net]
//! listen = ["tcp/127.0.0.1:7447"]   # Zenoh endpoints for services and remote clients;
//!                                   # e.g. "tcp/0.0.0.0:7447" to accept other machines
//! out = ["state", "status"]         # local topics published to Zenoh (any in rt_core::topics)
//! in = ["plan"]                     # Zenoh topics republished locally (e.g. a remote policy)
//!
//! [robotd.plan]
//! max_obs_age_ms = 500
//! max_jump_rad = 0.3
//! q_min = [-3.14, -2.0, -1.5]       # one per joint; default ±π
//! q_max = [3.14, 2.0, 1.5]
//!
//! [robotd.estimator]                # see `estimator`; shown: the default
//! velocity_cutoff_hz = 20.0         # low-pass on velocities differentiated from positions
//! device_velocity = true            # use a device's measured velocity where it has one (false:
//!                                   # differentiate positions for every joint)
//!
//! [robotd.safety]                   # see `controller`; shown: the defaults
//! max_speed_rad_s = 1.0             # commanded joint speed limit
//! hold_check_s = 0.4                # after enable: joints must hold still (0: no check)
//! hold_check_drift_deg = 3.0
//! max_tracking_error_deg = 15.0     # |measured - commanded| above this ...
//! tracking_error_s = 0.3            # ... for this long latches Fault
//!
//! [robotd.collision]                # optional; see `controller` and `rt_collision`
//! urdf = "robot.urdf"               # relative to the setup directory
//! shapes = "collision_shapes.toml"  # each link's capsules and spheres, in its frame
//! margin_mm = 5.0                   # link pairs keep this far apart (shown: the default) ...
//! tolerance_mm = 2.0                # ... or, if closer at enable, within this of how close they were
//! ground_z_m = 0.0                  # a floor at this height in the URDF's root frame (none: unchecked)
//! ```

use std::path::{Path, PathBuf};

use rt_core::msgs::{Joints, MAX_JOINTS, PlanLimits};
use rt_core::rt::RtConfig;

use crate::controller::Safety;
use serde::Deserialize;

#[derive(Debug, Clone, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Config {
    /// The robot's name, which namespaces its topics and services. Tools given this setup use it;
    /// their `--robot` overrides it.
    pub name: Option<String>,
    /// The robot's joints, in message order. Required; explicitly empty for a rig with only sensors.
    pub joints: Vec<String>,
    /// Device tables (in the same setup file) whose drivers robotd runs in the RT loop. Together
    /// they must cover every joint. Empty: no hardware; robotd reports measured = commanded.
    pub devices: Vec<String>,
    pub rate_hz: f64,
    /// Consecutive overrunning cycles before the loop latches Fault.
    pub max_consecutive_overruns: u32,
    /// Consecutive failed reads of one device before the loop latches Fault. Until then each failed
    /// cycle keeps that device's last good values (a USB transfer is occasionally late).
    pub max_consecutive_read_errors: u32,
    pub rt: RtSection,
    pub plan: PlanSection,
    pub safety: SafetySection,
    pub estimator: EstimatorSection,
    pub net: NetSection,
    /// Collision checks between links; none without this table.
    pub collision: Option<CollisionSection>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CollisionSection {
    /// Relative to the setup directory.
    pub urdf: PathBuf,
    pub shapes: PathBuf,
    #[serde(default = "CollisionSection::default_margin_mm")]
    pub margin_mm: f64,
    #[serde(default = "CollisionSection::default_tolerance_mm")]
    pub tolerance_mm: f64,
    pub ground_z_m: Option<f64>,
}

impl CollisionSection {
    fn default_margin_mm() -> f64 {
        5.0
    }

    fn default_tolerance_mm() -> f64 {
        2.0
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct EstimatorSection {
    /// Cutoff of the low-pass filter on velocities differentiated from positions.
    pub velocity_cutoff_hz: f32,
    /// Use a device's measured velocity where it has one; false differentiates positions for every joint
    /// (e.g. when the device's own estimate lags, as a servo's speed register can).
    pub device_velocity: bool,
}

impl Default for EstimatorSection {
    fn default() -> Self {
        Self {
            velocity_cutoff_hz: 20.0,
            device_velocity: true,
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct SafetySection {
    pub max_speed_rad_s: f32,
    pub hold_check_s: f64,
    pub hold_check_drift_deg: f32,
    pub max_tracking_error_deg: f32,
    pub tracking_error_s: f64,
}

impl Default for SafetySection {
    fn default() -> Self {
        Self {
            max_speed_rad_s: 1.0,
            hold_check_s: 0.4,
            hold_check_drift_deg: 3.0,
            max_tracking_error_deg: 15.0,
            tracking_error_s: 0.3,
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct NetSection {
    pub listen: Vec<String>,
    pub out: Vec<String>,
    #[serde(rename = "in")]
    pub inbound: Vec<String>,
}

impl Default for NetSection {
    fn default() -> Self {
        Self {
            listen: vec![rt_node::DEFAULT_ENDPOINT.to_string()],
            out: vec!["state".into(), "status".into()],
            inbound: vec!["plan".into()],
        }
    }
}

impl Default for Config {
    fn default() -> Self {
        Self {
            name: None,
            joints: Vec::new(),
            devices: Vec::new(),
            rate_hz: 200.0,
            max_consecutive_overruns: 10,
            max_consecutive_read_errors: 3,
            rt: RtSection::default(),
            plan: PlanSection::default(),
            safety: SafetySection::default(),
            estimator: EstimatorSection::default(),
            net: NetSection::default(),
            collision: None,
        }
    }
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct RtSection {
    pub cpu: Option<usize>,
    pub priority: Option<i32>,
    pub lock_memory: bool,
    pub required: bool,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct PlanSection {
    pub max_obs_age_ms: f64,
    pub max_jump_rad: f32,
    /// Per joint; empty means ±π for every joint.
    pub q_min: Vec<f32>,
    pub q_max: Vec<f32>,
}

impl Default for PlanSection {
    fn default() -> Self {
        Self {
            max_obs_age_ms: 500.0,
            max_jump_rad: 0.3,
            q_min: Vec::new(),
            q_max: Vec::new(),
        }
    }
}

impl Config {
    /// The `[robotd]` table of the setup at `path` (a setup directory or its `setup.toml`).
    pub fn load(path: &Path) -> Result<Self, String> {
        let path = &rt_devices::setup::setup_file(path);
        #[derive(Deserialize)]
        struct SetupFile {
            robotd: Option<Config>,
        }
        let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let file: SetupFile =
            toml::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
        let cfg = file.robotd.unwrap_or_default();
        // Empty is a choice (only sensors); missing is a mistake.
        let joints_given = text
            .parse::<toml::Table>()
            .is_ok_and(|t| t.get("robotd").is_some_and(|r| r.get("joints").is_some()));
        if !joints_given {
            return Err(format!(
                "{}: robotd.joints: name the robot's joints, e.g. joints = [\"shoulder\", \"elbow\"] \
                 (joints = [] for only sensors)",
                path.display()
            ));
        }
        cfg.check()
            .map_err(|e| format!("{}: robotd.{e}", path.display()))?;
        Ok(cfg)
    }

    fn check(&self) -> Result<(), String> {
        if let Some(name) = &self.name {
            check_robot_name(name).map_err(|e| format!("name: {e}"))?;
        }
        let n = self.joints.len();
        if n > MAX_JOINTS {
            return Err(format!("joints: at most {MAX_JOINTS}, not {n}"));
        }
        if let Some(dup) = self
            .joints
            .iter()
            .enumerate()
            .find_map(|(i, j)| self.joints[..i].contains(j).then_some(j))
        {
            return Err(format!("joints: {dup:?} appears twice"));
        }
        for (key, v) in [("q_min", &self.plan.q_min), ("q_max", &self.plan.q_max)] {
            if !v.is_empty() && v.len() != n {
                return Err(format!("plan.{key}: {} values for {n} joints", v.len()));
            }
        }
        if !(self.rate_hz > 0.0 && self.rate_hz.is_finite()) {
            return Err("rate_hz must be positive".into());
        }
        if self.max_consecutive_read_errors == 0 {
            return Err("max_consecutive_read_errors must be at least 1".into());
        }
        let s = &self.safety;
        for (key, v) in [
            ("max_speed_rad_s", f64::from(s.max_speed_rad_s)),
            ("hold_check_drift_deg", f64::from(s.hold_check_drift_deg)),
            (
                "max_tracking_error_deg",
                f64::from(s.max_tracking_error_deg),
            ),
        ] {
            if v.is_nan() || v <= 0.0 {
                return Err(format!("safety.{key} must be positive"));
            }
        }
        for (key, v) in [
            ("hold_check_s", s.hold_check_s),
            ("tracking_error_s", s.tracking_error_s),
        ] {
            if !(v >= 0.0 && v.is_finite()) {
                return Err(format!("safety.{key} must be 0 or more seconds"));
            }
        }
        let cutoff = self.estimator.velocity_cutoff_hz;
        if cutoff.is_nan() || cutoff <= 0.0 {
            return Err("estimator.velocity_cutoff_hz must be positive".into());
        }
        if let Some(c) = &self.collision {
            for (key, v) in [("margin_mm", c.margin_mm), ("tolerance_mm", c.tolerance_mm)] {
                if !(v >= 0.0 && v.is_finite()) {
                    return Err(format!("collision.{key} must be 0 or more"));
                }
            }
            if c.ground_z_m.is_some_and(|z| !z.is_finite()) {
                return Err("collision.ground_z_m must be finite".into());
            }
        }
        Ok(())
    }

    /// The collision guard from `[robotd.collision]`, if the setup has one. `setup` is the setup
    /// directory (or its `setup.toml`); the table's paths are relative to it.
    pub fn collision_guard(&self, setup: &Path) -> Result<Option<rt_collision::Guard>, String> {
        let Some(c) = &self.collision else {
            return Ok(None);
        };
        let file = rt_devices::setup::setup_file(setup);
        let dir = file.parent().unwrap_or(Path::new("."));
        let model = rt_collision::Model::load(
            &dir.join(&c.urdf),
            &dir.join(&c.shapes),
            &self.joints,
            c.ground_z_m,
        )
        .map_err(|e| format!("robotd.collision: {e}"))?;
        Ok(Some(rt_collision::Guard::new(
            model,
            c.margin_mm / 1000.0,
            c.tolerance_mm / 1000.0,
        )))
    }

    pub fn rt_config(&self) -> RtConfig {
        let r = &self.rt;
        RtConfig {
            cpu: r.cpu,
            priority: r.priority,
            lock_memory: r.lock_memory,
            required: r.required,
        }
    }

    pub fn safety(&self) -> Safety {
        let s = &self.safety;
        Safety {
            max_speed: s.max_speed_rad_s,
            hold_check_ns: (s.hold_check_s * 1e9) as u64,
            hold_check_drift: s.hold_check_drift_deg.to_radians(),
            max_tracking_error: s.max_tracking_error_deg.to_radians(),
            tracking_error_ns: (s.tracking_error_s * 1e9) as u64,
        }
    }

    pub fn plan_limits(&self) -> PlanLimits {
        let p = &self.plan;
        let n = self.joints.len();
        let per_joint = |v: &[f32], default: f32| -> Joints {
            std::array::from_fn(|j| match (j < n, v.get(j)) {
                (false, _) => 0.0,
                (true, Some(&x)) => x,
                (true, None) => default,
            })
        };
        let pi = std::f32::consts::PI;
        PlanLimits {
            n_joints: n,
            q_min: per_joint(&p.q_min, -pi),
            q_max: per_joint(&p.q_max, pi),
            max_obs_age_ns: (p.max_obs_age_ms * 1e6) as u64,
            max_jump: p.max_jump_rad,
        }
    }
}

/// A robot name namespaces topics and Zenoh keys: letters, digits, `_` and `-` only.
pub fn check_robot_name(name: &str) -> Result<(), String> {
    if name.is_empty()
        || !name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
    {
        return Err(format!(
            "bad robot name {name:?} (letters, digits, _ and - only)"
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn load(name: &str, text: &str) -> Result<Config, String> {
        let path =
            std::env::temp_dir().join(format!("robotd-config-{}-{name}.toml", std::process::id()));
        std::fs::write(&path, text).unwrap();
        let cfg = Config::load(&path);
        std::fs::remove_file(&path).unwrap();
        cfg
    }

    #[test]
    fn reads_and_checks_the_robot_name() {
        let cfg = load("named", "[robotd]\nname = \"so101\"\njoints = [\"a\"]\n").unwrap();
        assert_eq!(cfg.name.as_deref(), Some("so101"));
        let e = load("badname", "[robotd]\nname = \"so 101\"\njoints = [\"a\"]\n").unwrap_err();
        assert!(e.contains("robotd.name: bad robot name"), "{e}");
    }

    #[test]
    fn reads_robotd_table_and_ignores_device_tables() {
        let cfg = load(
            "ok",
            "[devices.motor_bus]\nusb_serial = \"X\"\n[robotd]\njoints = [\"a\", \"b\"]\nrate_hz = 500\n\
             [robotd.rt]\ncpu = 2\n[robotd.plan]\nq_min = [-1.0, -2.0]\n",
        )
        .unwrap();
        assert_eq!(cfg.name, None);
        assert_eq!(cfg.rate_hz, 500.0);
        assert_eq!(cfg.rt.cpu, Some(2));
        let lim = cfg.plan_limits();
        assert_eq!(lim.n_joints, 2);
        assert_eq!(&lim.q_min[..3], &[-1.0, -2.0, 0.0]);
        assert_eq!(lim.q_max[1], std::f32::consts::PI);
    }

    #[test]
    fn describes_the_robot_or_refuses() {
        assert!(
            load("none", "[devices.motor_bus]\n")
                .unwrap_err()
                .contains("joints")
        );
        assert!(
            load("nojoints", "[robotd]\nname = \"x\"\n")
                .unwrap_err()
                .contains("joints")
        );
        let sensors_only = load("sensors", "[robotd]\njoints = []\n").unwrap();
        assert_eq!(sensors_only.plan_limits().n_joints, 0);
        assert!(
            load("dup", "[robotd]\njoints = [\"a\", \"a\"]\n")
                .unwrap_err()
                .contains("twice")
        );
        let short = "[robotd]\njoints = [\"a\", \"b\"]\n[robotd.plan]\nq_max = [1.0]\n";
        assert!(
            load("short", short)
                .unwrap_err()
                .contains("1 values for 2 joints")
        );
    }

    #[test]
    fn so101_setup_builds_its_collision_guard() {
        let setup = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../hardware/setups/so101");
        let cfg = Config::load(&setup).unwrap();
        let guard = cfg
            .collision_guard(&setup)
            .unwrap()
            .expect("[robotd.collision]");
        assert!(guard.model().shape_count() > 100);
        assert!(
            load("nocollision", "[robotd]\njoints = [\"a\"]\n")
                .unwrap()
                .collision_guard(Path::new("."))
                .unwrap()
                .is_none()
        );
        let bad = "[robotd]\njoints = [\"a\"]\n[robotd.collision]\nurdf = \"r.urdf\"\nshapes = \"s.toml\"\nmargin_mm = -1\n";
        assert!(
            load("badmargin", bad)
                .unwrap_err()
                .contains("collision.margin_mm")
        );
    }
}
