//! `robotd`: the one process that owns the robot's hardware.
//!
//! Two threads:
//! - **RT thread**: the control loop. Talks to policies through local topics (`rt_core::topics`,
//!   namespaced by robot name) and to the supervisor in-process. Starts **disabled**.
//! - **Supervisor** (the main thread): robotd's only external interface. Services and node
//!   presence over Zenoh (`rt-node`), the bridge for remote policies and viewers, health.
//!
//! Local topics: `<robot>/plan` (policy → RT), `<robot>/state` (RT → anyone, every cycle),
//! `<robot>/status` (RT → anyone, ~10 Hz). Zenoh keys: see `rt_net::keys`.
//!
//! Usage: `robotd --setup hardware/setups/so101 [--robot NAME] [--rate-hz 200]`, then
//! `robotctl --robot so101 enable`. The robot's name is `[robotd] name` in the setup; `--robot`
//! overrides it.

mod bridge;
mod config;
mod controller;
mod devices;
mod estimator;
mod rt_loop;
mod supervisor;

use std::path::PathBuf;
use std::process::ExitCode;
use std::rc::Rc;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use rt_core::msgs::MAX_JOINTS;
use rt_core::rt::{RT_STACK_BYTES, setup_current_thread};
use rt_core::services::Description;
use rt_core::spsc::channel;
use rt_core::trigger::ClockTrigger;
use rt_devices::StreamKind;
use rt_node::{Link, Node};

use crate::bridge::Bridge;
use crate::config::Config;
use crate::controller::Controller;
use crate::estimator::StateEstimator;
use crate::rt_loop::{FaultLimits, RtLoop, SupervisorLink};
use crate::supervisor::{RtLink, Supervisor};

struct Args {
    robot: Option<String>,
    setup: PathBuf,
    rate_hz: Option<f64>,
}

fn parse_args() -> Result<Args, String> {
    let mut args = std::env::args().skip(1);
    let (mut robot, mut setup, mut rate_hz) = (None, None, None);
    while let Some(a) = args.next() {
        let mut val = || args.next().ok_or(format!("{a} needs a value"));
        match a.as_str() {
            "--robot" => robot = Some(val()?),
            "--setup" => setup = Some(PathBuf::from(val()?)),
            "--rate-hz" => rate_hz = Some(val()?.parse().map_err(|e| format!("--rate-hz: {e}"))?),
            "-h" | "--help" => return Err("help".into()),
            _ => return Err(format!("unknown argument {a}")),
        }
    }
    let setup = setup.ok_or("--setup is required (the robot's joints are described there)")?;
    Ok(Args {
        robot,
        setup,
        rate_hz,
    })
}

const USAGE: &str = "usage: robotd --setup DIR [--robot NAME] [--rate-hz HZ]";

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("robotd: {e}");
            ExitCode::FAILURE
        }
    }
}

fn run() -> Result<(), String> {
    let args = parse_args().map_err(|e| format!("{e}\n{USAGE}"))?;
    let mut cfg = Config::load(&args.setup)?;
    let robot = args
        .robot
        .clone()
        .or(cfg.name.clone())
        .ok_or("set [robotd] name in the setup, or pass --robot")?;
    config::check_robot_name(&robot)?;
    if let Some(hz) = args.rate_hz {
        cfg.rate_hz = hz;
    }

    let term = Arc::new(AtomicBool::new(false));
    for sig in [signal_hook::consts::SIGINT, signal_hook::consts::SIGTERM] {
        signal_hook::flag::register(sig, term.clone())
            .map_err(|e| format!("signal handler: {e}"))?;
    }

    // In-process links between the supervisor and the RT thread, allocated up front.
    let (commands_tx, commands_rx) = channel(16);
    let (outcomes_tx, outcomes_rx) = channel(16);
    let (status_tx, status_rx) = channel(4);
    let (faults_tx, faults_rx) = channel(4);
    let (rejections_tx, rejections_rx) = channel(16);
    let heartbeat = Arc::new(AtomicU64::new(0));
    let rt_link = SupervisorLink {
        commands: commands_rx,
        outcomes: outcomes_tx,
        status: status_tx,
        faults: faults_tx,
        rejections: rejections_tx,
        heartbeat: heartbeat.clone(),
    };

    // Devices: opened and started here (may block), then moved to the RT thread.
    let devices::Opened {
        cyclic: devices,
        streams,
        observe_only,
    } = devices::open(&args.setup, &cfg.devices, &cfg.joints)?;
    let streams_of = |kind: StreamKind| -> Vec<String> {
        streams
            .iter()
            .filter(|s| s.kind() == kind)
            .map(|s| s.name().to_string())
            .collect()
    };
    let cameras = streams_of(StreamKind::Camera);
    let lidars = streams_of(StreamKind::Lidar);
    let device_names: Vec<String> = devices
        .iter()
        .map(|d| d.device.name().to_string())
        .collect();
    let streams = devices::Streams::spawn(&robot, streams)?;
    let mut controller = Controller::new(cfg.plan_limits(), cfg.safety(), [0.0; MAX_JOINTS]);
    let guard = cfg.collision_guard(&args.setup)?;
    let collision_model = guard.as_ref().map(|g| g.model().clone());
    match &guard {
        Some(g) => eprintln!(
            "robotd: collision checks: {} shapes, {} link pairs and floor checks, margin {} mm",
            g.model().shape_count(),
            g.model().checks().len(),
            cfg.collision.as_ref().map_or(0.0, |c| c.margin_mm)
        ),
        None => eprintln!(
            "robotd: no [robotd.collision] in the setup: links aren't checked for collisions"
        ),
    }
    if let Some(guard) = guard {
        controller = controller.with_guard(guard);
    }
    if let Some(why) = &observe_only {
        eprintln!("robotd: {why}: observing; enable is refused");
        controller = controller
            .observe_only("some joints can't be commanded (see robotd's startup log): observing");
    }
    if cfg.joints.is_empty() {
        eprintln!("robotd: no joints: sensors only; enable is refused");
        controller = controller.observe_only("this robot has no joints");
    }
    let description = Description {
        joints: cfg.joints.clone(),
        devices: cfg.devices.clone(),
        cameras,
        lidars,
        read_only: observe_only.is_some() || cfg.joints.is_empty(),
    };
    for d in &devices {
        let joints: Vec<String> = d
            .device
            .joints()
            .iter()
            .map(|j| {
                format!(
                    "{} (measures {:?}, takes {:?})",
                    j.joint, j.state, j.command
                )
            })
            .collect();
        eprintln!("robotd: [{}] drives {}", d.device.name(), joints.join(", "));
        let sensors: Vec<&str> = d.device.sensors().iter().map(|s| s.name.as_str()).collect();
        if !sensors.is_empty() {
            eprintln!(
                "robotd: [{}] sensors {sensors:?} are read but not published yet",
                d.device.name()
            );
        }
    }

    // The RT thread: real-time setup first, then its node and ports, then the loop.
    let rt_stop = Arc::new(AtomicBool::new(false));
    let rt_cfg = cfg.rt_config();
    let (setup_tx, setup_rx) = std::sync::mpsc::channel::<(Vec<String>, Result<(), String>)>();
    let rt_thread = {
        let (robot, cfg, rt_cfg, stop) =
            (robot.clone(), cfg.clone(), rt_cfg.clone(), rt_stop.clone());
        std::thread::Builder::new()
            .name("rt".into())
            .stack_size(RT_STACK_BYTES)
            .spawn(move || {
                let failed = setup_current_thread(&rt_cfg);
                if rt_cfg.required && !failed.is_empty() {
                    let _ = setup_tx.send((
                        failed,
                        Err("RT setup failed and robotd.rt.required is set".into()),
                    ));
                    return;
                }
                let built = RtLoop::new(
                    &robot,
                    Box::new(ClockTrigger::from_hz(cfg.rate_hz)),
                    devices,
                    StateEstimator::new(
                        cfg.estimator.velocity_cutoff_hz,
                        cfg.estimator.device_velocity,
                    ),
                    controller,
                    rt_link,
                    FaultLimits {
                        max_consecutive_overruns: cfg.max_consecutive_overruns,
                        max_consecutive_read_errors: cfg.max_consecutive_read_errors,
                    },
                );
                match built {
                    Ok(rt_loop) => {
                        let _ = setup_tx.send((failed, Ok(())));
                        rt_loop.run(&stop);
                    }
                    Err(e) => {
                        let hint = format!("{e} (is another robotd running for {robot}?)");
                        let _ = setup_tx.send((failed, Err(hint)));
                    }
                }
            })
            .map_err(|e| format!("spawn RT thread: {e}"))?
    };
    let stop_rt = |rt_thread: std::thread::JoinHandle<()>| {
        rt_stop.store(true, Ordering::Relaxed);
        rt_thread
            .join()
            .map_err(|_| "RT thread panicked".to_string())
    };

    let (failed, built) = setup_rx
        .recv()
        .map_err(|_| "RT thread died during setup".to_string())?;
    for f in &failed {
        eprintln!("robotd: RT setup: {f}");
    }
    if let Err(e) = built {
        let _ = rt_thread.join();
        return Err(e);
    }

    // The supervisor, on this thread.
    let supervisor = Node::new(&robot, "robotd", Link::Local)
        .map(|node| Rc::new(node.listen(&cfg.net.listen)))
        .map_err(|e| e.to_string())
        .and_then(|node| {
            let rt = RtLink {
                commands: commands_tx,
                outcomes: outcomes_rx,
                status: status_rx,
                faults: faults_rx,
                rejections: rejections_rx,
                device_names,
                collision: collision_model,
                heartbeat,
            };
            let bridge = Bridge::from_names(node.clone(), &cfg.net.out, &cfg.net.inbound)?;
            Supervisor::new(node, rt, bridge, description)
        });
    let mut supervisor = match supervisor {
        Ok(s) => s,
        Err(e) => {
            stop_rt(rt_thread)?;
            return Err(e);
        }
    };
    eprintln!(
        "robotd: {} at {} Hz, disabled; commands on {:?} (robotctl --robot {} enable)",
        robot, cfg.rate_hz, cfg.net.listen, robot
    );
    let stream_error = std::cell::RefCell::new(None);
    supervisor.run(&term, || {
        if let Some(error) = streams.failure() {
            *stream_error.borrow_mut() = Some(error);
            true
        } else {
            rt_thread.is_finished()
        }
    });

    stop_rt(rt_thread)?;
    streams.stop();
    eprintln!("robotd: stopped");
    match stream_error.into_inner() {
        Some(error) => Err(error),
        None => Ok(()),
    }
}
