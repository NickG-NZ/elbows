//! Against the stock SO-101 (the URDF and shapes in elbows_sim), and the distances the Python
//! version (`elbows_sim.core.collision`) gives for the same poses.

use std::path::PathBuf;

use super::*;

fn so101() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../../elbows_sim/src/elbows_sim/robots/so101")
}

const JOINTS: [&str; 6] = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
];
/// Folded at rest on the rig, and the pose GR00T pushed the gripper into the shoulder (2026-12-07).
const REST: [f32; 6] = [-0.135, -1.798, 1.574, 1.024, -1.405, -0.2];
const TUCKED: [f32; 6] = [0.179, -1.617, 1.522, 1.27, -1.634, -0.201];
const ZERO: [f32; 6] = [0.0; 6];

fn model(ground: Option<f64>) -> Model {
    let joints: Vec<String> = JOINTS.iter().map(|j| j.to_string()).collect();
    Model::load(
        &so101().join("upstream/so101_new_calib.urdf"),
        &so101().join("collision_shapes.toml"),
        &joints,
        ground,
    )
    .unwrap()
}

fn distance(checker: &mut Checker, q: &[f32], pair: &str) -> f64 {
    checker.place(q);
    let model = checker.model().clone();
    let index = model
        .checks()
        .iter()
        .position(|&c| model.describe(c) == pair)
        .unwrap_or_else(|| panic!("no check {pair}"));
    checker.distance(index, f64::INFINITY)
}

#[test]
fn so101_distances_match_the_python_version() {
    let mut checker = Checker::new(model(Some(0.0)));
    // Python (render_collision_shapes.py), mm, rounded.
    let cases = [
        (REST, "shoulder_link / lower_arm_link", -5.0),
        (REST, "shoulder_link / wrist_link", 1.0),
        (REST, "shoulder_link / gripper_link", 14.0),
        (TUCKED, "shoulder_link / gripper_link", -5.0),
        (TUCKED, "shoulder_link / wrist_link", -3.0),
        (ZERO, "wrist_link / moving_jaw_so101_v1_link", 19.0),
        (ZERO, "shoulder_link / ground", 10.0),
        (TUCKED, "gripper_link / ground", 3.0),
    ];
    for (q, pair, expected_mm) in cases {
        let mm = distance(&mut checker, &q, pair) * 1000.0;
        assert!(
            (mm - expected_mm).abs() <= 0.6,
            "{pair}: {mm:.2} mm, expected {expected_mm}"
        );
    }
}

#[test]
fn pruned_distances_agree_with_exact_ones_below_the_cutoff() {
    let mut checker = Checker::new(model(Some(0.0)));
    for q in [REST, TUCKED, ZERO] {
        checker.place(&q);
        for check in 0..checker.model().checks().len() {
            let exact = checker.distance(check, f64::INFINITY);
            for cutoff in [-0.01, 0.0, 0.005, 0.05] {
                let pruned = checker.distance(check, cutoff);
                if exact < cutoff {
                    assert!((pruned - exact).abs() < 1e-12);
                } else {
                    assert!(pruned >= cutoff);
                }
            }
        }
    }
}

#[test]
fn bounding_capsules_enclose_their_shapes() {
    let model = model(None);
    let checker = Checker::new(model);
    // Placed at zero, each link's shapes lie inside its bound: every shape's ends plus radius.
    for (i, bound) in checker.bounds.iter().enumerate() {
        let (start, end) = checker.model().ranges[i];
        for shape in &checker.shapes[start..end] {
            for p in [shape.a, shape.b] {
                let point = Capsule {
                    a: p,
                    b: p,
                    radius: 0.0,
                };
                assert!(point.distance(bound) + shape.radius <= 1e-9);
            }
        }
    }
}

#[test]
fn guard_accepts_contact_it_starts_in_and_refuses_worse() {
    let mut guard = Guard::new(model(Some(0.0)), 0.005, 0.002);
    // Unarmed, rest is refused: the forearm sits within the margin of the shoulder (and the upper arm
    // of the base).
    assert!(guard.check(&REST).is_err());
    guard.arm(&REST);
    guard.check(&REST).unwrap();
    // GR00T's pose brings the wrist and gripper into the shoulder, deeper than at rest: refused.
    let blocked = guard.check(&TUCKED).unwrap_err();
    let pair = guard
        .model()
        .describe(guard.model().checks()[blocked.check]);
    assert!(
        ["shoulder_link / wrist_link", "shoulder_link / gripper_link"].contains(&pair.as_str()),
        "{pair}"
    );
    // Unfolding is fine, and so is coming back to rest.
    guard.check(&ZERO).unwrap();
    guard.check(&REST).unwrap();
    // Folding the elbow further than at rest pushes the forearm deeper into the shoulder.
    let mut deeper = REST;
    deeper[2] += 0.1;
    deeper[1] -= 0.05;
    assert!(guard.check(&deeper).is_err());
}

#[test]
fn rejects_shapes_for_unknown_links_and_unknown_joints() {
    let dir = std::env::temp_dir().join(format!("rt-collision-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let shapes = dir.join("shapes.toml");
    std::fs::write(
        &shapes,
        "[[nowhere.spheres]]\ncenter = [0, 0, 0]\nradius = 0.1\n",
    )
    .unwrap();
    let joints: Vec<String> = JOINTS.iter().map(|j| j.to_string()).collect();
    let urdf = so101().join("upstream/so101_new_calib.urdf");
    let e = Model::load(&urdf, &shapes, &joints, None).unwrap_err();
    assert!(e.contains("\"nowhere\", which isn't a link"), "{e}");
    let e = Model::load(
        &urdf,
        &so101().join("collision_shapes.toml"),
        &joints[..5],
        None,
    )
    .unwrap_err();
    assert!(
        e.contains("\"gripper\" isn't one of the robot's joints"),
        "{e}"
    );
    std::fs::remove_dir_all(&dir).unwrap();
}
