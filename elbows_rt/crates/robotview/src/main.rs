//! `robotview`: a viewer node. Subscribes to robotd's joint state, cameras and lidars and shows them in
//! Rerun: the robot model posed at the measured joints, per joint an angle plot (measured, and commanded
//! while robotd commands the joints; degrees), each camera's frames, and each lidar's scan, coloured by
//! intensity, in the lidar's own frame (the arrow points to its front). Pass `--show-velocities`
//! to display the recorded joint velocities (deg/s) below the angles.
//! Use it to check the robot is read correctly (move it by hand with robotd observing) before
//! controlling it.
//!
//! ```text
//! robotview --robot NAME [--urdf PATH] [--remote [ENDPOINT]] [--save FILE.rrd] [--hz HZ] [--show-velocities]
//! ```
//!
//! - On the robot's host by default (topics over shared memory); `--remote` from another machine.
//! - Opens the Rerun viewer (`rerun` on PATH, the same version as this build: `uv tool install
//!   rerun-sdk==0.43.2`), or with `--save` records to a file to open later (`rerun FILE.rrd`).
//! - Without `--urdf` no robot is drawn, e.g. for a rig with only sensors.
//! - Joints are matched to the URDF's by name; robotd's names come from its `describe` service.

mod lidar;
mod model;

use std::collections::HashMap;
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Duration;

use rerun::{Asset3D, RecordingStream, RecordingStreamBuilder, Scalars, TextLog, Transform3D};
use rt_core::msgs::{JointState, MAX_JOINTS, Mode, PixelFormat};
use rt_core::services::DESCRIBE;
use rt_core::topics::{self, STATE};
use rt_node::{Link, Node, Subscriber};

use crate::model::Model;

/// The viewer drops its oldest data past this; a live view needs minutes of history, not all of RAM.
const VIEWER_MEMORY_LIMIT: &str = "4GB";
/// Camera frames are sent to Rerun as JPEG: raw RGB at the view rate fills gigabytes in minutes.
const JPEG_QUALITY: u8 = 85;

const USAGE: &str = "usage: robotview --robot NAME [--urdf PATH] [--remote [ENDPOINT]] [--save FILE.rrd] [--hz HZ] [--show-velocities]";

struct Args {
    robot: String,
    urdf: Option<PathBuf>,
    link: Link,
    save: Option<PathBuf>,
    hz: f64,
    show_velocities: bool,
}

fn parse_args() -> Result<Args, String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (mut robot, mut urdf, mut link, mut save, mut hz) =
        (None, None, Link::Local, None, 30.0_f64);
    let mut show_velocities = false;
    let mut i = 0;
    while i < args.len() {
        let val = |i: usize| {
            args.get(i + 1)
                .cloned()
                .ok_or(format!("{} needs a value", args[i]))
        };
        match args[i].as_str() {
            "--robot" => (robot, i) = (Some(val(i)?), i + 1),
            "--urdf" => (urdf, i) = (Some(PathBuf::from(val(i)?)), i + 1),
            "--save" => (save, i) = (Some(PathBuf::from(val(i)?)), i + 1),
            "--show-velocities" => show_velocities = true,
            "--hz" => {
                hz = val(i)?.parse().map_err(|e| format!("--hz: {e}"))?;
                i += 1;
            }
            "--remote" => match args.get(i + 1).filter(|a| !a.starts_with("--")) {
                Some(endpoint) => (link, i) = (Link::Remote(endpoint.clone()), i + 1),
                None => link = Link::Remote(rt_node::DEFAULT_ENDPOINT.into()),
            },
            other => return Err(format!("unknown argument {other}")),
        }
        i += 1;
    }
    if !hz.is_finite() || hz <= 0.0 {
        return Err("--hz must be positive".into());
    }
    Ok(Args {
        robot: robot.ok_or("--robot is required")?,
        urdf,
        link,
        save,
        hz,
        show_velocities,
    })
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("robotview: {e}");
            ExitCode::FAILURE
        }
    }
}

fn run() -> Result<(), String> {
    let args = parse_args().map_err(|e| format!("{e}\n{USAGE}"))?;
    let model = args.urdf.as_deref().map(Model::load).transpose()?;

    let node = Node::new(&args.robot, "robotview", args.link.clone()).map_err(|e| e.to_string())?;
    let robot = node
        .call(&DESCRIBE, &())
        .map_err(|e| format!("asking robotd what robot this is: {e}"))?;
    if let Some(model) = &model {
        warn_of_unmatched_joints(model, &robot.joints);
    }
    eprintln!(
        "robotview: {} joints {:?}, devices {:?}{}",
        args.robot,
        robot.joints,
        robot.devices,
        if robot.read_only { " (read-only)" } else { "" }
    );
    let states = node.subscriber(&STATE, None).map_err(|e| e.to_string())?;
    if !(robot.cameras.is_empty() && robot.lidars.is_empty()) && args.link != Link::Local {
        eprintln!(
            "robotview: cameras {:?} and lidars {:?} are local only; not shown remotely",
            robot.cameras, robot.lidars
        );
    }
    let cameras: Vec<(String, Subscriber<_>)> = if args.link == Link::Local {
        robot
            .cameras
            .iter()
            .map(|c| Ok((c.clone(), node.subscriber(&topics::camera(c), None)?)))
            .collect::<Result<_, rt_node::NodeError>>()
            .map_err(|e| e.to_string())?
    } else {
        Vec::new()
    };
    let lidars: Vec<(String, Subscriber<_>)> = if args.link == Link::Local {
        robot
            .lidars
            .iter()
            .map(|l| Ok((l.clone(), node.subscriber(&topics::scan(l), None)?)))
            .collect::<Result<_, rt_node::NodeError>>()
            .map_err(|e| e.to_string())?
    } else {
        Vec::new()
    };

    let camera_names: Vec<&str> = cameras.iter().map(|(name, _)| name.as_str()).collect();
    let lidar_names: Vec<&str> = lidars.iter().map(|(name, _)| name.as_str()).collect();
    let builder = RecordingStreamBuilder::new("robotview").with_blueprint(layout(
        model.is_some(),
        &robot.joints,
        &camera_names,
        &lidar_names,
        args.show_velocities,
    ));
    let rec = match &args.save {
        Some(path) => builder.save(path),
        None => builder.spawn_opts(&rerun::SpawnOptions {
            memory_limit: VIEWER_MEMORY_LIMIT.into(),
            ..Default::default()
        }),
    }
    .map_err(|e| {
        format!("rerun: {e} (is the viewer installed? uv tool install rerun-sdk==0.43.2)")
    })?;
    rec.log_static("/", &rerun::ViewCoordinates::RIGHT_HAND_Z_UP())
        .map_err(|e| e.to_string())?;
    if let Some(model) = &model {
        log_robot_geometry(&rec, model)?;
    }
    for name in &lidar_names {
        lidar::log_front(&rec, name)?;
    }

    let period = Duration::from_secs_f64(1.0 / args.hz);
    let mut mode = None;
    let mut warned = false;
    loop {
        std::thread::sleep(period);
        for (name, frames) in &cameras {
            log_camera_frame(&rec, name, frames)?;
        }
        for (name, scans) in &lidars {
            lidar::log_scan(&rec, name, scans)?;
        }
        let Some(s) = states.latest().map_err(|e| e.to_string())? else {
            continue;
        };
        let n = (s.n_joints as usize).min(MAX_JOINTS);
        if n != robot.joints.len() && !warned {
            eprintln!(
                "robotview: state has {n} joints, robotd described {}",
                robot.joints.len()
            );
            warned = true;
        }
        rec.set_duration_secs("robot_time", s.stamp_ns as f64 * 1e-9);
        if mode != Some(s.mode) {
            mode = Some(s.mode);
            let name = Mode::from_u32(s.mode).map_or("unknown", Mode::name);
            log(&rec, "events", &TextLog::new(format!("mode: {name}")))?;
        }
        log_joint_states(
            &rec,
            model.as_ref(),
            &robot.joints[..n.min(robot.joints.len())],
            &s,
        )?;
    }
}

fn warn_of_unmatched_joints(model: &Model, joints: &[String]) {
    let unmodelled: Vec<&String> = joints
        .iter()
        .filter(|j| !model.movable_joints().any(|m| m == *j))
        .collect();
    if !unmodelled.is_empty() {
        eprintln!(
            "robotview: {unmodelled:?} aren't movable joints in the URDF; plotted, not drawn"
        );
    }
    let unread: Vec<&str> = model
        .movable_joints()
        .filter(|m| !joints.iter().any(|j| j == m))
        .collect();
    if !unread.is_empty() {
        eprintln!("robotview: the URDF's {unread:?} aren't robot joints; drawn at 0");
    }
}

/// The newest frame from a camera, if there's a new one. Read in place, copied once, sent as JPEG.
fn log_camera_frame(
    rec: &RecordingStream,
    name: &str,
    frames: &Subscriber<rt_core::msgs::Image>,
) -> Result<(), String> {
    let frame = frames
        .latest_with(|img| {
            let rgb = img.format == PixelFormat::Rgb8 as u32;
            (rgb && img.len > 0)
                .then(|| (img.stamp_ns, [img.width, img.height], img.pixels().to_vec()))
        })
        .map_err(|e| e.to_string())?
        .flatten();
    if let Some((stamp_ns, size, pixels)) = frame {
        rec.set_duration_secs("robot_time", stamp_ns as f64 * 1e-9);
        let mut jpeg = Vec::new();
        image::codecs::jpeg::JpegEncoder::new_with_quality(&mut jpeg, JPEG_QUALITY)
            .encode(&pixels, size[0], size[1], image::ExtendedColorType::Rgb8)
            .map_err(|e| format!("encoding {name} frame: {e}"))?;
        log(
            rec,
            &format!("cameras/{name}"),
            &rerun::EncodedImage::new(jpeg).with_media_type(rerun::MediaType::JPEG),
        )?;
    }
    Ok(())
}

/// The meshes, once: each under its link's entity, offset by its visual origin.
fn log_robot_geometry(rec: &RecordingStream, model: &Model) -> Result<(), String> {
    let mut count: HashMap<&str, usize> = HashMap::new();
    for v in &model.visuals {
        let i = count.entry(&v.link).or_default();
        let path = format!("robot/{}/visual_{i}", v.link);
        *i += 1;
        let (_, rotation, translation) = v.origin.to_scale_rotation_translation();
        let mut mesh =
            Asset3D::from_file_path(&v.mesh).map_err(|e| format!("{}: {e}", v.mesh.display()))?;
        if let Some(rgba) = v.rgba {
            let [r, g, b, a] = rgba.map(|c| (c.clamp(0.0, 1.0) * 255.0).round() as u8);
            mesh = mesh.with_albedo_factor(rerun::Rgba32::from_unmultiplied_rgba(r, g, b, a));
        }
        rec.log_static(
            path.as_str(),
            &Transform3D::from_translation_rotation_scale(translation, rotation, v.scale),
        )
        .map_err(|e| e.to_string())?;
        rec.log_static(path.as_str(), &mesh)
            .map_err(|e| e.to_string())?;
    }
    Ok(())
}

/// Pose the model at the measured joints and plot every joint.
fn log_joint_states(
    rec: &RecordingStream,
    model: Option<&Model>,
    joints: &[String],
    s: &JointState,
) -> Result<(), String> {
    let q: HashMap<&str, f32> = joints.iter().map(String::as_str).zip(s.q_meas).collect();
    let poses = model.map(|m| m.link_poses(|j| q.get(j).copied()));
    for (link, pose) in poses.into_iter().flatten() {
        let (_, rotation, translation) = pose.to_scale_rotation_translation();
        log(
            rec,
            &format!("robot/{link}"),
            &Transform3D::from_translation_rotation(translation, rotation),
        )?;
    }
    for (j, name) in joints.iter().enumerate() {
        let deg = |x: f32| f64::from(x.to_degrees());
        log(
            rec,
            &format!("joints/{name}/measured"),
            &Scalars::single(deg(s.q_meas[j])),
        )?;
        log(
            rec,
            &format!("velocities/{name}"),
            &Scalars::single(deg(s.qd_meas[j])),
        )?;
        // While disabled nothing is commanded: q_cmd just follows q_meas.
        if s.mode != Mode::Disabled as u32 {
            log(
                rec,
                &format!("joints/{name}/reference"),
                &Scalars::single(deg(s.q_ref[j])),
            )?;
            log(
                rec,
                &format!("joints/{name}/commanded"),
                &Scalars::single(deg(s.q_cmd[j])),
            )?;
        }
    }
    Ok(())
}

/// The viewer's layout: the model and the lidars on the left, a plot per joint (in robot order) on the
/// right, and the cameras below. Explicit, so every joint gets its plot.
fn layout(
    show_model: bool,
    joints: &[String],
    cameras: &[&str],
    lidars: &[&str],
    show_velocities: bool,
) -> rerun::blueprint::Blueprint {
    use rerun::blueprint::{
        Blueprint, ContainerLike, Grid, Horizontal, Spatial2DView, Spatial3DView, TimePanel,
        TimeSeriesView, Vertical,
    };
    let plots: Vec<ContainerLike> = joints
        .iter()
        .map(|j| {
            let angle = TimeSeriesView::new(format!("{j} (deg)"))
                .with_contents([format!("/joints/{j}/**")]);
            if !show_velocities {
                return angle.into();
            }
            let velocity = TimeSeriesView::new(format!("{j} (deg/s)"))
                .with_contents([format!("/velocities/{j}")]);
            Vertical::new([angle.into(), velocity.into()]).into()
        })
        .collect();
    let mut top: Vec<ContainerLike> = Vec::new();
    if show_model {
        top.push(
            Spatial3DView::new("robot")
                .with_contents(["/robot/**"])
                .into(),
        );
    }
    top.extend(lidars.iter().map(|name| lidar::panel(name)));
    if !plots.is_empty() {
        top.push(Grid::new(plots).with_grid_columns(2).into());
    }
    let top = Horizontal::new(top);
    let root: ContainerLike = if cameras.is_empty() {
        top.into()
    } else {
        let feeds: Vec<ContainerLike> = cameras
            .iter()
            .map(|c| {
                Spatial2DView::new(*c)
                    .with_contents([format!("/cameras/{c}")])
                    .into()
            })
            .collect();
        Vertical::new([top.into(), Horizontal::new(feeds).into()]).into()
    };
    Blueprint::new(root).with_time_panel(
        TimePanel::new()
            .with_timeline("robot_time")
            .with_play_state(rerun::blueprint::components::PlayState::Following),
    )
}

fn log(rec: &RecordingStream, path: &str, what: &impl rerun::AsComponents) -> Result<(), String> {
    rec.log(path, what).map_err(|e| e.to_string())
}
