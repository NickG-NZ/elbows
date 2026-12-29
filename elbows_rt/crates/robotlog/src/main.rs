//! Record on the robot host: robotlog --setup DIR [--robot NAME] [--save FILE.mcap].
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use robotlog::Recorder;
use robotlog::config::{Config, validate_robot};
use rt_core::services::DESCRIBE;
use rt_node::{Link, Node, Severity};

const USAGE: &str = "usage: robotlog [--setup DIR] [--robot NAME] [--save FILE.mcap] [--duration SECONDS] [--check-config]";

#[derive(Default)]
struct Args {
    setup: Option<PathBuf>,
    robot: Option<String>,
    save: Option<PathBuf>,
    duration: Option<Duration>,
    check_config: bool,
    help: bool,
}

impl Args {
    fn parse(args: impl Iterator<Item = String>) -> Result<Self, String> {
        let mut args = args;
        let mut parsed = Self::default();
        while let Some(arg) = args.next() {
            match arg.as_str() {
                "--help" | "-h" => {
                    parsed.help = true;
                    continue;
                }
                "--check-config" => {
                    parsed.check_config = true;
                    continue;
                }
                "--setup" | "--robot" | "--save" | "--duration" => {}
                _ => return Err(format!("unknown option {arg}; {USAGE}")),
            }
            let value = args
                .next()
                .ok_or_else(|| format!("{arg} needs a value; {USAGE}"))?;
            match arg.as_str() {
                "--setup" => parsed.setup = Some(PathBuf::from(value)),
                "--robot" => parsed.robot = Some(value),
                "--save" => parsed.save = Some(PathBuf::from(value)),
                "--duration" => {
                    let seconds: f64 = value.parse().map_err(|_| "invalid --duration")?;
                    if !seconds.is_finite() || seconds <= 0.0 {
                        return Err("--duration must be finite and positive".into());
                    }
                    parsed.duration =
                        Some(Duration::try_from_secs_f64(seconds).map_err(|e| e.to_string())?);
                }
                _ => unreachable!(),
            }
        }
        Ok(parsed)
    }

    fn config(&self) -> Result<Config, String> {
        let mut config = match &self.setup {
            Some(path) => Config::load(path)?,
            None => Config::default(),
        };
        if let Some(robot) = &self.robot {
            config.robot = Some(robot.clone());
        }
        config.validate()?;
        validate_robot(
            config
                .robot
                .as_deref()
                .ok_or("set [robotd] name in the setup, or pass --robot")?,
        )?;
        Ok(config)
    }
}

fn run() -> Result<(), String> {
    let args = Args::parse(std::env::args().skip(1))?;
    if args.help {
        println!("{USAGE}");
        return Ok(());
    }
    let config = args.config()?;
    if args.check_config {
        println!("robotlog: configuration valid (camera recording disabled)");
        return Ok(());
    }
    let robot = config.robot.as_deref().expect("validated robot name");
    let path = args.save.unwrap_or_else(|| config.output_path(robot));
    let stop = Arc::new(AtomicBool::new(false));
    for signal in [signal_hook::consts::SIGINT, signal_hook::consts::SIGTERM] {
        signal_hook::flag::register(signal, stop.clone()).map_err(|e| e.to_string())?;
    }
    let node = Node::new(robot, "robotlog", Link::Local)
        .map_err(|e| e.to_string())?
        .local_endpoint(&config.endpoint);
    // Read semantic metadata before capture; never command hardware.
    let description = node
        .call(&DESCRIBE, &())
        .map_err(|e| format!("describe robot: {e}"))?;
    config.check_lidars(&description.lidars)?;
    let metadata = BTreeMap::from([(
        "description".into(),
        serde_json::to_string(&description).map_err(|e| e.to_string())?,
    )]);
    if let Some(parent) = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
    {
        std::fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
    }
    let mut recorder = Recorder::start(&node, &path, &config, metadata)?;
    let _ = node.log(
        Severity::Info,
        "recorder",
        "Recording started",
        serde_json::Map::new(),
    );
    println!(
        "robotlog: recording {robot} to {} (Ctrl-C to finish)",
        path.display()
    );
    let started = Instant::now();
    let capture = (|| {
        while !stop.load(Ordering::Relaxed)
            && args.duration.is_none_or(|limit| started.elapsed() < limit)
        {
            recorder.poll()?;
            std::thread::sleep(config.poll_interval());
        }
        recorder.poll()?; // Collect samples queued just before a graceful stop.
        Ok::<_, String>(())
    })();
    let (stats, written) = recorder.finish()?;
    capture?;
    eprintln!(
        "robotlog: wrote {written} messages; {}",
        serde_json::to_string(&stats).map_err(|e| e.to_string())?
    );
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("robotlog: {error}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn explicit_cli_robot_overrides_setup_and_save_is_preserved() {
        let directory =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../hardware/setups/example");
        let args = Args::parse(
            [
                "--setup".into(),
                directory.to_string_lossy().into_owned(),
                "--robot".into(),
                "other".into(),
                "--save".into(),
                "manual.mcap".into(),
                "--duration".into(),
                "2".into(),
            ]
            .into_iter(),
        )
        .unwrap();
        assert_eq!(args.config().unwrap().robot.as_deref(), Some("other"));
        assert_eq!(args.save.unwrap(), PathBuf::from("manual.mcap"));
        assert_eq!(args.duration, Some(Duration::from_secs(2)));
    }

    #[test]
    fn validates_cli_before_opening_anything() {
        for args in [
            vec!["--unknown"],
            vec!["--setup"],
            vec!["--duration", "NaN"],
            vec!["--duration", "0"],
        ] {
            assert!(Args::parse(args.into_iter().map(str::to_string)).is_err());
        }
        assert!(Args::default().config().is_err());
        assert!(
            Args::parse(
                ["--robot", "so101", "--check-config"]
                    .into_iter()
                    .map(str::to_string)
            )
            .unwrap()
            .check_config
        );
    }
}
