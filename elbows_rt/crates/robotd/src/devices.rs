//! The devices robotd drives (`[robotd] devices`). Cyclic devices (motor buses) are opened and
//! started on the main thread, then handed to the RT loop with each one's joints mapped onto the
//! robot's. Stream devices (cameras, lidars) each get a thread of their own, with its own node.

use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use rt_core::time::monotonic_ns;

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

// Allow the camera permission prompt (30 s) and first-frame capture during startup.
const STREAM_START_TIMEOUT: Duration = Duration::from_secs(35);
const STREAM_STALL_TIMEOUT: Duration = Duration::from_secs(2);
const STREAM_STOP_TIMEOUT: Duration = Duration::from_secs(1);

struct StreamThread {
    name: String,
    last_sample_ns: Arc<AtomicU64>,
    thread: JoinHandle<()>,
}

/// Required stream devices: startup waits for data; errors and stalls stop robotd.
pub struct Streams {
    stop: Arc<AtomicBool>,
    threads: Vec<StreamThread>,
    failures: Receiver<String>,
}

impl Streams {
    pub fn spawn(robot: &str, devices: Vec<Box<dyn StreamDevice>>) -> Result<Self, String> {
        Self::spawn_with_timeout(robot, devices, STREAM_START_TIMEOUT)
    }

    fn spawn_with_timeout(
        robot: &str,
        devices: Vec<Box<dyn StreamDevice>>,
        timeout: Duration,
    ) -> Result<Self, String> {
        let (failure_tx, failures) = mpsc::channel();
        let mut streams = Self {
            stop: Arc::new(AtomicBool::new(false)),
            threads: Vec::new(),
            failures,
        };
        for mut device in devices {
            let name = device.name().to_string();
            let (robot, stop, failure_tx) =
                (robot.to_string(), streams.stop.clone(), failure_tx.clone());
            let last_sample_ns = Arc::new(AtomicU64::new(0));
            let last = last_sample_ns.clone();
            let label = name.clone();
            let thread = std::thread::Builder::new()
                .name(format!("dev-{name}"))
                .spawn(move || {
                    let run = Node::new(&robot, &format!("robotd-{label}"), Link::Local)
                        .map_err(|e| e.to_string())
                        .and_then(|node| {
                            device
                                .run(&node, &stop, &|| {
                                    last.store(monotonic_ns(), Ordering::Release);
                                })
                                .map_err(|e| e.to_string())
                        });
                    if !stop.load(Ordering::Relaxed) {
                        let why = run
                            .err()
                            .unwrap_or_else(|| "stream exited unexpectedly".into());
                        let _ = failure_tx.send(format!("[{label}]: {why}"));
                    }
                })
                .map_err(|e| format!("spawn [{name}]: {e}"))?;
            streams.threads.push(StreamThread {
                name,
                last_sample_ns,
                thread,
            });
        }
        let deadline = Instant::now() + timeout;
        loop {
            if let Some(error) = streams.failure() {
                return Err(error);
            }
            let waiting: Vec<&str> = streams
                .threads
                .iter()
                .filter(|stream| stream.last_sample_ns.load(Ordering::Acquire) == 0)
                .map(|stream| stream.name.as_str())
                .collect();
            if waiting.is_empty() {
                return Ok(streams);
            }
            if Instant::now() >= deadline {
                return Err(format!(
                    "no first sample from required devices {waiting:?} within {timeout:?}"
                ));
            }
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    /// Called by the non-RT supervisor, including during startup.
    pub fn failure(&self) -> Option<String> {
        if let Ok(error) = self.failures.try_recv() {
            return Some(error);
        }
        let now = monotonic_ns();
        for stream in &self.threads {
            if stream.thread.is_finished() {
                return Some(format!("[{}]: stream thread exited", stream.name));
            }
            let last = stream.last_sample_ns.load(Ordering::Acquire);
            if last != 0 && now.saturating_sub(last) > STREAM_STALL_TIMEOUT.as_nanos() as u64 {
                return Some(format!(
                    "[{}]: no sample for {STREAM_STALL_TIMEOUT:?}",
                    stream.name
                ));
            }
        }
        None
    }

    /// Signal all workers, then join those that return. A broken backend may block forever
    /// inside capture; don't prevent process shutdown (the RT thread has already stopped).
    pub fn stop(mut self) {
        self.stop.store(true, Ordering::Relaxed);
        let deadline = Instant::now() + STREAM_STOP_TIMEOUT;
        while self
            .threads
            .iter()
            .any(|stream| !stream.thread.is_finished())
            && Instant::now() < deadline
        {
            std::thread::sleep(Duration::from_millis(5));
        }
        for stream in self.threads.drain(..) {
            if stream.thread.is_finished() {
                let _ = stream.thread.join();
            } else {
                eprintln!(
                    "robotd: [{}] did not stop; releasing it on process exit",
                    stream.name
                );
            }
        }
    }
}

impl Drop for Streams {
    fn drop(&mut self) {
        // Also cancel workers on any startup error, without hanging on blocked capture.
        self.stop.store(true, Ordering::Relaxed);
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
    use rt_devices::StreamKind;

    struct FakeStream {
        name: &'static str,
        ready: bool,
        fail: bool,
        ignore_stop: bool,
        exit: Arc<AtomicBool>,
        stopped: Arc<AtomicBool>,
    }

    impl StreamDevice for FakeStream {
        fn name(&self) -> &str {
            self.name
        }
        fn kind(&self) -> StreamKind {
            StreamKind::Camera
        }
        fn run(
            &mut self,
            _: &Node,
            stop: &AtomicBool,
            published: &dyn Fn(),
        ) -> Result<(), rt_devices::DeviceError> {
            if self.fail {
                return Err(rt_devices::DeviceError::Protocol("device missing".into()));
            }
            if self.ready {
                published();
            }
            while (self.ignore_stop || !stop.load(Ordering::Relaxed))
                && !self.exit.load(Ordering::Relaxed)
            {
                std::thread::sleep(Duration::from_millis(1));
            }
            self.stopped.store(true, Ordering::Release);
            if self.exit.load(Ordering::Relaxed) {
                Err(rt_devices::DeviceError::Protocol("disconnected".into()))
            } else {
                Ok(())
            }
        }
    }

    fn fake(name: &'static str, ready: bool, fail: bool) -> FakeStream {
        FakeStream {
            name,
            ready,
            fail,
            ignore_stop: false,
            exit: Arc::new(AtomicBool::new(false)),
            stopped: Arc::new(AtomicBool::new(false)),
        }
    }

    #[test]
    fn required_stream_must_publish_before_startup() {
        let device = fake("ready", true, false);
        let stopped = device.stopped.clone();
        let streams = Streams::spawn("stream_ready", vec![Box::new(device)]).unwrap();
        assert!(streams.failure().is_none());
        streams.stop();
        assert!(stopped.load(Ordering::Acquire));
    }

    #[test]
    fn missing_stream_fails_startup_and_cancels_peers() {
        let healthy = fake("healthy", true, false);
        let stopped = healthy.stopped.clone();
        let result = Streams::spawn(
            "stream_missing",
            vec![Box::new(healthy), Box::new(fake("absent", false, true))],
        );
        let error = result.err().expect("missing device must fail startup");
        assert!(error.contains("[absent]"), "{error}");
        let deadline = Instant::now() + Duration::from_secs(1);
        while !stopped.load(Ordering::Acquire) && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(
            stopped.load(Ordering::Acquire),
            "startup failure must cancel other streams"
        );
    }

    #[test]
    fn open_without_data_times_out() {
        let result = Streams::spawn_with_timeout(
            "stream_silent",
            vec![Box::new(fake("silent", false, false))],
            Duration::from_millis(50),
        );
        let error = result.err().expect("opening alone is not readiness");
        assert!(
            error.contains("no first sample") && error.contains("silent"),
            "{error}"
        );
    }

    #[test]
    fn disconnected_stream_is_reported_after_startup() {
        let device = fake("unplugged", true, false);
        let exit = device.exit.clone();
        let streams = Streams::spawn("stream_disconnect", vec![Box::new(device)]).unwrap();
        exit.store(true, Ordering::Relaxed);
        let deadline = Instant::now() + Duration::from_secs(1);
        let error = loop {
            if let Some(error) = streams.failure() {
                break error;
            }
            assert!(Instant::now() < deadline, "failure was not reported");
            std::thread::sleep(Duration::from_millis(1));
        };
        assert!(error.contains("[unplugged]"), "{error}");
        streams.stop();
    }

    #[test]
    fn blocked_capture_cannot_hang_shutdown() {
        let mut device = fake("blocked", true, false);
        device.ignore_stop = true;
        let exit = device.exit.clone();
        let stopped = device.stopped.clone();
        let streams = Streams::spawn("stream_blocked", vec![Box::new(device)]).unwrap();
        let start = Instant::now();
        streams.stop();
        assert!(start.elapsed() < Duration::from_secs(2));
        exit.store(true, Ordering::Relaxed);
        let deadline = Instant::now() + Duration::from_secs(1);
        while !stopped.load(Ordering::Acquire) && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(stopped.load(Ordering::Acquire));
    }

    #[test]
    fn stalled_stream_is_reported_even_if_its_thread_is_alive() {
        let streams = Streams::spawn(
            "stream_stalled",
            vec![Box::new(fake("stalled", true, false))],
        )
        .unwrap();
        streams.threads[0]
            .last_sample_ns
            .store(monotonic_ns() - 3_000_000_000, Ordering::Release);
        assert!(streams.failure().unwrap().contains("[stalled]: no sample"));
        streams.stop();
    }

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
