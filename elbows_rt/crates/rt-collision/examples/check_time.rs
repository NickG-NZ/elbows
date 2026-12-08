//! How long one guard check takes on the stock SO-101, in a few poses (run with --release).
//!
//!     cargo run --release -p rt-collision --example check_time

use std::path::PathBuf;
use std::time::Instant;

use rt_collision::{Checker, Guard, Model};

fn main() {
    let so101 = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../../elbows_sim/src/elbows_sim/robots/so101");
    let joints: Vec<String> = [
        "shoulder_pan",
        "shoulder_lift",
        "elbow_flex",
        "wrist_flex",
        "wrist_roll",
        "gripper",
    ]
    .iter()
    .map(|j| j.to_string())
    .collect();
    let model = Model::load(
        &so101.join("upstream/so101_new_calib.urdf"),
        &so101.join("collision_shapes.toml"),
        &joints,
        Some(0.0),
    )
    .unwrap();
    println!(
        "{} shapes, {} checks",
        model.shape_count(),
        model.checks().len()
    );
    let rest = [-0.135f32, -1.798, 1.574, 1.024, -1.405, -0.2];
    let mut guard = Guard::new(model.clone(), 0.005, 0.002);
    guard.arm(&rest);
    let poses = [
        ("rest (links touching)", rest),
        ("zero (stretched out)", [0.0; 6]),
        ("reach down", [0.0, 0.3, 0.0, 1.2, 0.0, 0.5]),
    ];
    const RUNS: u32 = 20_000;
    for (name, q) in poses {
        let start = Instant::now();
        let mut passed = 0;
        for _ in 0..RUNS {
            passed += guard.check(std::hint::black_box(&q)).is_ok() as u32;
        }
        let each = start.elapsed() / RUNS;
        println!("guard check, {name}: {each:?} (passes: {})", passed == RUNS);
    }
    // Worst case: every shape pair of every check, no pruning.
    let mut checker = Checker::new(model);
    let start = Instant::now();
    let mut total = 0.0;
    for _ in 0..2000 {
        checker.place(std::hint::black_box(&rest));
        for check in 0..checker.model().checks().len() {
            total += checker.distance(check, f64::INFINITY);
        }
    }
    println!(
        "every shape pair, no pruning: {:?} ({total:.0})",
        start.elapsed() / 2000
    );
}
