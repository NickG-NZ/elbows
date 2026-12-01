//! The devices robotd drives (`[robotd] devices`). Cyclic devices (motor buses) are opened and
//! started on the main thread, then handed to the RT loop with each one's joints mapped onto the
//! robot's. Stream devices (cameras) each get a thread of their own, with its own node.

use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::JoinHandle;

use rt_devices::setup::Setup;
use rt_devices::{
    CommandMode, CyclicDevice, Device, JointCommand, JointInterfaces, JointReading, Quantity,
    StreamDevice,
};
use rt_node::{Link, Node};

/// The command mode robotd's controller runs. Every joint must accept it for robotd to enable.
pub const CONTROL_MODE: CommandMode = CommandMode::Position;

/// A started device, where its joints sit among the robot's, and its buffers for the RT loop,
/// sized here so the loop never allocates.
pub struct Mapped {
    pub device: Box<dyn CyclicDevice>,
    /// For each of the device's joints, its index in the robot's joints.
    pub joints: Vec<usize>,
    pub readings: Vec<JointReading>,
    pub sensor_values: Vec<f32>,
    pub commands: Vec<JointCommand>,
    /// Reads that failed in a row; reset by a good one.
    pub failed_reads: u32,
}

impl Mapped {
    fn new(device: Box<dyn CyclicDevice>, joints: Vec<usize>) -> Self {
        let n = device.joints().len();
        let values = device.sensors().iter().map(|s| s.kind.values()).sum();
        Self {
            device,
            joints,
            readings: vec![JointReading::default(); n],
            sensor_values: vec![f32::NAN; values],
            commands: vec![JointCommand::default(); n],
            failed_reads: 0,
        }
    }
}

/// The named devices, opened.
pub struct Opened {
    pub cyclic: Vec<Mapped>,
    pub streams: Vec<Box<dyn StreamDevice>>,
    /// Why robotd can only observe (some joint doesn't accept [`CONTROL_MODE`]), if it can't
    /// command.
    pub observe_only: Option<String>,
}

/// Open the named devices and start the cyclic ones. Each cyclic device must drive only the robot's
/// joints, no joint may be on two, and together they must cover every joint (unless there are
/// none: then robotd reports measured = commanded).
pub fn open(setup: &Path, names: &[String], robot_joints: &[String]) -> Result<Opened, String> {
    let mut opened = Opened {
        cyclic: Vec::new(),
        streams: Vec::new(),
        observe_only: None,
    };
    if names.is_empty() {
        return Ok(opened);
    }
    let setup = Setup::load(setup).map_err(|e| e.to_string())?;
    let mut cyclic = Vec::new();
    for name in names {
        match rt_devices::open(&setup, name).map_err(|e| e.to_string())? {
            Device::Cyclic(mut device) => {
                device.start().map_err(|e| format!("[{name}]: {e}"))?;
                cyclic.push(device);
            }
            Device::Stream(device) => opened.streams.push(device),
        }
    }
    if !cyclic.is_empty() {
        let joints: Vec<(&str, &[JointInterfaces])> =
            cyclic.iter().map(|d| (d.name(), d.joints())).collect();
        let maps = map_joints(robot_joints, &joints)?;
        opened.observe_only = check_interfaces(&joints)?;
        opened.cyclic = cyclic
            .into_iter()
            .zip(maps)
            .map(|(device, joints)| Mapped::new(device, joints))
            .collect();
    }
    Ok(opened)
}

/// Every joint must measure position (robotd reports it, and enables at it). If some joint doesn't
/// accept [`CONTROL_MODE`], robotd can only observe: say which.
fn check_interfaces(devices: &[(&str, &[JointInterfaces])]) -> Result<Option<String>, String> {
    let mut uncommandable = Vec::new();
    for &(device, joints) in devices {
        for j in joints {
            if !j.measures(Quantity::Position) {
                return Err(format!(
                    "[{device}] doesn't measure the position of {:?}; robotd needs it",
                    j.joint
                ));
            }
            if !j.accepts(CONTROL_MODE) {
                uncommandable.push(format!("{} ([{device}])", j.joint));
            }
        }
    }
    Ok((!uncommandable.is_empty()).then(|| {
        format!(
            "{} can't be commanded in {CONTROL_MODE:?} mode",
            uncommandable.join(", ")
        )
    }))
}

/// Stream devices running on their own threads.
pub struct Streams {
    stop: Arc<AtomicBool>,
    threads: Vec<JoinHandle<()>>,
}

impl Streams {
    /// Run each device on a thread of its own, with a local node named `robotd-<device>`. A device
    /// that fails logs why and stops; the rest of robotd carries on.
    pub fn spawn(robot: &str, devices: Vec<Box<dyn StreamDevice>>) -> Result<Self, String> {
        let stop = Arc::new(AtomicBool::new(false));
        let mut threads = Vec::new();
        for mut device in devices {
            let (robot, stop) = (robot.to_string(), stop.clone());
            let name = device.name().to_string();
            let thread_name = format!("dev-{name}");
            let spawn_error = format!("spawn [{name}]");
            let thread = std::thread::Builder::new()
                .name(thread_name)
                .spawn(move || {
                    let run = Node::new(&robot, &format!("robotd-{name}"), Link::Local)
                        .map_err(|e| e.to_string())
                        .and_then(|node| device.run(&node, &stop).map_err(|e| e.to_string()));
                    match run {
                        Ok(()) => {}
                        Err(e) => eprintln!("robotd: [{name}] stopped: {e}"),
                    }
                })
                .map_err(|e| format!("{spawn_error}: {e}"))?;
            threads.push(thread);
        }
        Ok(Self { stop, threads })
    }

    /// Ask every device to stop and wait for it (until its current read returns).
    pub fn stop(self) {
        self.stop.store(true, Ordering::Relaxed);
        for t in self.threads {
            let _ = t.join();
        }
    }
}

fn map_joints(
    robot: &[String],
    devices: &[(&str, &[JointInterfaces])],
) -> Result<Vec<Vec<usize>>, String> {
    let mut owner: Vec<Option<&str>> = vec![None; robot.len()];
    let mut maps = Vec::new();
    for &(device, joints) in devices {
        let mut map = Vec::new();
        for joint in joints.iter().map(|j| &j.joint) {
            let j = robot.iter().position(|r| r == joint).ok_or_else(|| {
                format!("[{device}] drives {joint:?}, which isn't in [robotd] joints {robot:?}")
            })?;
            if let Some(other) = owner[j].replace(device) {
                return Err(format!("{joint:?} is on both [{other}] and [{device}]"));
            }
            map.push(j);
        }
        maps.push(map);
    }
    let missing: Vec<&String> = robot
        .iter()
        .zip(&owner)
        .filter_map(|(j, o)| o.is_none().then_some(j))
        .collect();
    if !missing.is_empty() {
        return Err(format!(
            "no device drives {missing:?} (check [robotd] devices and calibrations)"
        ));
    }
    Ok(maps)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn names(v: &[&str]) -> Vec<String> {
        v.iter().map(|s| s.to_string()).collect()
    }

    /// Joints that measure position and accept `command`.
    fn joints(v: &[&str], command: &[CommandMode]) -> Vec<JointInterfaces> {
        v.iter()
            .map(|j| JointInterfaces {
                joint: j.to_string(),
                state: vec![Quantity::Position],
                command: command.to_vec(),
            })
            .collect()
    }

    #[test]
    fn devices_cover_the_robot_once() {
        let robot = names(&["a", "b", "c"]);
        let pos = [CommandMode::Position];
        let (arm, hand) = (joints(&["c", "a"], &pos), joints(&["b"], &pos));
        assert_eq!(
            map_joints(&robot, &[("arm", &arm), ("hand", &hand)]).unwrap(),
            [vec![2, 0], vec![1]]
        );
        let e = map_joints(&robot, &[("arm", &arm)]).unwrap_err();
        assert!(e.contains("[\"b\"]"), "{e}");
        let e = map_joints(&robot, &[("arm", &arm), ("hand", &arm)]).unwrap_err();
        assert!(e.contains("both"), "{e}");
        let e = map_joints(&robot, &[("x", &joints(&["z"], &pos))]).unwrap_err();
        assert!(e.contains("isn't in"), "{e}");
    }

    #[test]
    fn commands_only_if_every_joint_takes_the_control_mode() {
        let servos = joints(&["a"], &[CommandMode::Position]);
        let drives = joints(&["b"], &[CommandMode::Effort, CommandMode::Impedance]);
        let read_only = joints(&["c"], &[]);
        assert_eq!(check_interfaces(&[("bus", &servos)]), Ok(None));
        let why = check_interfaces(&[("bus", &servos), ("can", &drives), ("obs", &read_only)]);
        assert_eq!(
            why.unwrap().unwrap(),
            "b ([can]), c ([obs]) can't be commanded in Position mode"
        );
        let mut blind = joints(&["d"], &[CommandMode::Position]);
        blind[0].state = vec![Quantity::Velocity];
        let e = check_interfaces(&[("enc", &blind)]).unwrap_err();
        assert!(e.contains("doesn't measure the position of \"d\""), "{e}");
    }
}
