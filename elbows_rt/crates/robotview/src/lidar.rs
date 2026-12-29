//! A lidar in the viewer: its latest scan as points, coloured by intensity, with its rotation rate and
//! how many points returned something below.

use rerun::blueprint::{ContainerLike, Horizontal, Spatial3DView, TimeSeriesView, Vertical};
use rerun::{Arrows3D, Color, Points3D, Radius, RecordingStream, Scalars};
use rt_core::msgs::{LaserScan, MAX_SCAN_POINTS};
use rt_node::Subscriber;

use crate::log;

/// Of a point, in screen units: visible at any zoom.
const POINT_RADIUS: f32 = 2.5;
const FRONT_ARROW_M: f32 = 0.15;
/// Intensities at or above this get the last colour.
const FULL_INTENSITY: f32 = 255.0;
/// Weak to strong returns: all readable on the viewer's dark background.
const COLOURS: [[f32; 3]; 4] = [
    [90.0, 80.0, 200.0],
    [35.0, 145.0, 200.0],
    [80.0, 200.0, 120.0],
    [253.0, 231.0, 37.0],
];

fn colour(intensity: f32) -> Color {
    let last = COLOURS.len() - 1;
    let position = (intensity / FULL_INTENSITY).clamp(0.0, 1.0) * last as f32;
    let lower = (position as usize).min(last - 1);
    let blend = position - lower as f32;
    let [r, g, b] = std::array::from_fn(|c| {
        (COLOURS[lower][c] + blend * (COLOURS[lower + 1][c] - COLOURS[lower][c])).round() as u8
    });
    Color::from_rgb(r, g, b)
}

/// The scan above its plots.
pub fn panel(name: &str) -> ContainerLike {
    let plot = |title: &str, entity: &str| -> ContainerLike {
        TimeSeriesView::new(format!("{name} {title}"))
            .with_contents([format!("/lidars/{name}/{entity}")])
            .into()
    };
    Vertical::new([
        Spatial3DView::new(name)
            .with_contents([
                format!("/lidars/{name}/scan"),
                format!("/lidars/{name}/front"),
            ])
            .into(),
        Horizontal::new([
            plot("rotation (Hz)", "rotation_hz"),
            plot("points returned (%)", "returned_percent"),
        ])
        .into(),
    ])
    .with_row_shares([4.0, 1.0])
    .into()
}

/// An arrow from the sensor towards its front, once.
pub fn log_front(rec: &RecordingStream, name: &str) -> Result<(), String> {
    rec.log_static(
        format!("lidars/{name}/front"),
        &Arrows3D::from_vectors([[FRONT_ARROW_M, 0.0, 0.0]])
            .with_colors([Color::from_rgb(230, 80, 60)]),
    )
    .map_err(|e| e.to_string())
}

/// The newest scan, if there's a new one.
pub fn log_scan(
    rec: &RecordingStream,
    name: &str,
    scans: &Subscriber<LaserScan>,
) -> Result<(), String> {
    let Some(scan) = scans.latest().map_err(|e| e.to_string())? else {
        return Ok(());
    };
    rec.set_duration_secs("robot_time", scan.stamp_ns as f64 * 1e-9);
    let (positions, colours): (Vec<[f32; 3]>, Vec<Color>) = scan
        .points()
        .map(|([x, y], intensity)| ([x, y, 0.0], colour(intensity)))
        .unzip();
    let returned = positions.len() as f64;
    let measured = (scan.n as usize).clamp(1, MAX_SCAN_POINTS) as f64;
    log(
        rec,
        &format!("lidars/{name}/scan"),
        &Points3D::new(positions)
            .with_colors(colours)
            .with_radii([Radius::new_ui_points(POINT_RADIUS)]),
    )?;
    log(
        rec,
        &format!("lidars/{name}/rotation_hz"),
        &Scalars::single(f64::from(scan.speed_rad_s.abs()) / std::f64::consts::TAU),
    )?;
    log(
        rec,
        &format!("lidars/{name}/returned_percent"),
        &Scalars::single(100.0 * returned / measured),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn colours_span_the_intensities() {
        let rgb = |c: [f32; 3]| Color::from_rgb(c[0] as u8, c[1] as u8, c[2] as u8);
        assert_eq!(colour(0.0), rgb(COLOURS[0]));
        assert_eq!(colour(85.0), rgb(COLOURS[1]));
        assert_eq!(colour(255.0), rgb(COLOURS[3]));
        assert_eq!(colour(1e6), rgb(COLOURS[3]));
    }
}
