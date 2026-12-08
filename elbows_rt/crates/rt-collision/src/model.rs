//! A robot's links as capsules, placed by forward kinematics from its URDF.

use std::collections::HashMap;
use std::path::Path;

use serde::Deserialize;

use glam::{DAffine3, DMat3, DVec3, EulerRot};

use crate::distance::segment_distance;

/// Every point within `radius` of the segment `a`-`b` (a sphere when a == b), in metres.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Capsule {
    pub a: DVec3,
    pub b: DVec3,
    pub radius: f64,
}

impl Capsule {
    pub fn placed(&self, pose: &DAffine3) -> Self {
        Self {
            a: pose.transform_point3(self.a),
            b: pose.transform_point3(self.b),
            radius: self.radius,
        }
    }

    /// Signed distance between surfaces: negative when they overlap.
    pub fn distance(&self, other: &Self) -> f64 {
        segment_distance(self.a, self.b, other.a, other.b) - self.radius - other.radius
    }

    /// Signed distance to the horizontal plane z = `height` (the lowest point is at a core end).
    pub fn height_above(&self, height: f64) -> f64 {
        self.a.z.min(self.b.z) - self.radius - height
    }
}

#[derive(Debug, Clone, Copy)]
enum Motion {
    Fixed,
    Revolute { joint: usize, axis: DVec3 },
    Prismatic { joint: usize, axis: DVec3 },
}

#[derive(Debug, Clone)]
struct Link {
    name: String,
    /// Index into `Model::links`; parents come before their children.
    parent: Option<usize>,
    /// The joint's origin in the parent's frame.
    origin: DAffine3,
    motion: Motion,
}

/// What one check measures: two links' shapes, or one link's shapes against the ground.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Check {
    /// Indices into the links with shapes.
    Pair(usize, usize),
    Ground(usize),
}

/// The robot's kinematic tree and each link's shapes, built once at startup.
#[derive(Debug, Clone)]
pub struct Model {
    links: Vec<Link>,
    /// Links that have shapes: their index in `links`.
    shaped: Vec<usize>,
    /// Each shaped link's shapes, in its frame: `shapes[ranges[i].0..ranges[i].1]`.
    shapes: Vec<Capsule>,
    pub(crate) ranges: Vec<(usize, usize)>,
    /// Each shaped link's bounding capsule, in its frame.
    bounds: Vec<Capsule>,
    checks: Vec<Check>,
    ground: Option<f64>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ShapesEntry {
    #[serde(default)]
    capsules: Vec<CapsuleEntry>,
    #[serde(default)]
    spheres: Vec<SphereEntry>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CapsuleEntry {
    a: [f64; 3],
    b: [f64; 3],
    radius: f64,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SphereEntry {
    center: [f64; 3],
    radius: f64,
}

impl Model {
    /// The robot in `urdf` with the shapes in `shapes` (a collision-shapes TOML file: each link's
    /// `capsules` and `spheres` in its frame). `joints` names the robot's joints in the order of the
    /// positions given to [`Model::link_poses`]; every movable URDF joint must be among them.
    /// `ground`: the height of a floor under the robot in its root link's frame, checked against
    /// every shaped link but the root.
    pub fn load(
        urdf: &Path,
        shapes: &Path,
        joints: &[String],
        ground: Option<f64>,
    ) -> Result<Self, String> {
        let robot = urdf_rs::read_file(urdf).map_err(|e| format!("{}: {e}", urdf.display()))?;
        let text =
            std::fs::read_to_string(shapes).map_err(|e| format!("{}: {e}", shapes.display()))?;
        let entries: HashMap<String, ShapesEntry> =
            toml::from_str(&text).map_err(|e| format!("{}: {e}", shapes.display()))?;
        Self::build(&robot, &entries, joints, ground)
            .map_err(|e| format!("{} / {}: {e}", urdf.display(), shapes.display()))
    }

    fn build(
        robot: &urdf_rs::Robot,
        entries: &HashMap<String, ShapesEntry>,
        joints: &[String],
        ground: Option<f64>,
    ) -> Result<Self, String> {
        let children: Vec<&str> = robot.joints.iter().map(|j| j.child.link.as_str()).collect();
        let roots: Vec<&str> = robot
            .links
            .iter()
            .map(|l| l.name.as_str())
            .filter(|name| !children.contains(name))
            .collect();
        let [root] = roots[..] else {
            return Err(format!("need one root link, found {roots:?}"));
        };
        let mut links = vec![Link {
            name: root.to_string(),
            parent: None,
            origin: DAffine3::IDENTITY,
            motion: Motion::Fixed,
        }];
        let mut next = 0;
        while next < links.len() {
            let parent_name = links[next].name.clone();
            for joint in robot.joints.iter().filter(|j| j.parent.link == parent_name) {
                let [roll, pitch, yaw] = *joint.origin.rpy;
                // URDF: rotation Rz(yaw) Ry(pitch) Rx(roll), then the translation.
                let origin = DAffine3::from_mat3_translation(
                    DMat3::from_euler(EulerRot::ZYX, yaw, pitch, roll),
                    DVec3::from_array(*joint.origin.xyz),
                );
                let axis = DVec3::from_array(*joint.axis.xyz);
                let unit = || {
                    axis.try_normalize()
                        .ok_or(format!("joint {:?} has no axis", joint.name))
                };
                let index = || {
                    joints.iter().position(|j| *j == joint.name).ok_or(format!(
                        "URDF joint {:?} isn't one of the robot's joints {joints:?}",
                        joint.name
                    ))
                };
                let motion = match joint.joint_type {
                    urdf_rs::JointType::Fixed => Motion::Fixed,
                    urdf_rs::JointType::Revolute | urdf_rs::JointType::Continuous => {
                        Motion::Revolute {
                            joint: index()?,
                            axis: unit()?,
                        }
                    }
                    urdf_rs::JointType::Prismatic => Motion::Prismatic {
                        joint: index()?,
                        axis: unit()?,
                    },
                    ref other => {
                        return Err(format!("joint {:?}: {other:?} isn't supported", joint.name));
                    }
                };
                links.push(Link {
                    name: joint.child.link.clone(),
                    parent: Some(next),
                    origin,
                    motion,
                });
            }
            next += 1;
        }

        let mut shaped = Vec::new();
        let mut shapes = Vec::new();
        let mut ranges = Vec::new();
        let mut bounds = Vec::new();
        let mut names: Vec<&String> = entries.keys().collect();
        names.sort();
        if let Some(unknown) = names.iter().find(|n| !links.iter().any(|l| l.name == ***n)) {
            return Err(format!("shapes for {unknown:?}, which isn't a link"));
        }
        for (index, link) in links.iter().enumerate() {
            let Some(entry) = entries.get(&link.name) else {
                continue;
            };
            let start = shapes.len();
            for c in &entry.capsules {
                shapes.push(Capsule {
                    a: DVec3::from_array(c.a),
                    b: DVec3::from_array(c.b),
                    radius: c.radius,
                });
            }
            for s in &entry.spheres {
                shapes.push(Capsule {
                    a: DVec3::from_array(s.center),
                    b: DVec3::from_array(s.center),
                    radius: s.radius,
                });
            }
            if let Some(bad) = shapes[start..]
                .iter()
                .find(|c| !(c.radius > 0.0 && c.radius.is_finite()))
            {
                return Err(format!(
                    "{}: radius {} must be positive",
                    link.name, bad.radius
                ));
            }
            if shapes.len() == start {
                continue;
            }
            bounds.push(bounding_capsule(&shapes[start..]));
            shaped.push(index);
            ranges.push((start, shapes.len()));
        }

        // Every pair of shaped links except parent and child (their shapes meet at the joint).
        let adjacent = |a: usize, b: usize| {
            links[shaped[a]].parent == Some(shaped[b]) || links[shaped[b]].parent == Some(shaped[a])
        };
        let mut checks = Vec::new();
        for a in 0..shaped.len() {
            for b in a + 1..shaped.len() {
                if !adjacent(a, b) {
                    checks.push(Check::Pair(a, b));
                }
            }
        }
        if ground.is_some() {
            for a in 0..shaped.len() {
                if links[shaped[a]].parent.is_some() {
                    checks.push(Check::Ground(a));
                }
            }
        }
        Ok(Self {
            links,
            shaped,
            shapes,
            ranges,
            bounds,
            checks,
            ground,
        })
    }

    pub fn checks(&self) -> &[Check] {
        &self.checks
    }

    /// For people: "shoulder_link / gripper_link", "gripper_link / ground".
    pub fn describe(&self, check: Check) -> String {
        let name = |i: usize| self.links[self.shaped[i]].name.as_str();
        match check {
            Check::Pair(a, b) => format!("{} / {}", name(a), name(b)),
            Check::Ground(a) => format!("{} / ground", name(a)),
        }
    }

    pub fn shape_count(&self) -> usize {
        self.shapes.len()
    }

    /// Each link's pose in the root's frame for joint positions `q` (the robot's joint order).
    /// Writes `poses`, one per link (resized only if it is the wrong length).
    pub fn link_poses(&self, q: &[f32], poses: &mut Vec<DAffine3>) {
        poses.resize(self.links.len(), DAffine3::IDENTITY);
        for (index, link) in self.links.iter().enumerate() {
            let parent = link.parent.map_or(DAffine3::IDENTITY, |p| poses[p]);
            let position = |joint: usize| f64::from(q.get(joint).copied().unwrap_or(0.0));
            let motion = match link.motion {
                Motion::Fixed => DAffine3::IDENTITY,
                Motion::Revolute { joint, axis } => {
                    DAffine3::from_axis_angle(axis, position(joint))
                }
                Motion::Prismatic { joint, axis } => {
                    DAffine3::from_translation(axis * position(joint))
                }
            };
            poses[index] = parent * link.origin * motion;
        }
    }
}

/// One capsule enclosing `shapes`: its core runs along their core ends' principal axis, trimmed to
/// give the smallest volume. A capsule is the hull of the balls at its core ends, and the distance
/// to a segment is convex along another, so reaching each shape's ends (plus its radius) encloses
/// the whole shape.
pub fn bounding_capsule(shapes: &[Capsule]) -> Capsule {
    let ends: Vec<(DVec3, f64)> = shapes
        .iter()
        .flat_map(|c| [(c.a, c.radius), (c.b, c.radius)])
        .collect();
    let mean = ends.iter().map(|(p, _)| *p).sum::<DVec3>() / ends.len() as f64;
    let covariance = ends.iter().fold(DMat3::ZERO, |sum, (p, _)| {
        let d = *p - mean;
        sum + DMat3::from_cols(d * d.x, d * d.y, d * d.z)
    });
    // Principal axis by power iteration (a 3x3 symmetric matrix: converges quickly).
    let mut axis = DVec3::ONE.normalize();
    for _ in 0..100 {
        match (covariance * axis).try_normalize() {
            Some(next) => axis = next,
            None => {
                axis = DVec3::X; // all ends at one point: any axis
                break;
            }
        }
    }
    let along: Vec<f64> = ends.iter().map(|(p, _)| (*p - mean).dot(axis)).collect();
    let low = along.iter().copied().fold(f64::INFINITY, f64::min);
    let high = along.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    const STEPS: usize = 24;
    let candidate = |i: usize| low + (high - low) * i as f64 / STEPS as f64;
    let mut best: Option<(f64, Capsule)> = None;
    for i in 0..=STEPS {
        for k in i..=STEPS {
            let (start, end) = (candidate(i), candidate(k));
            let radius = ends
                .iter()
                .zip(&along)
                .map(|((p, r), t)| p.distance(mean + axis * t.clamp(start, end)) + r)
                .fold(0.0, f64::max);
            let volume = std::f64::consts::PI * radius * radius * (end - start)
                + 4.0 / 3.0 * std::f64::consts::PI * radius.powi(3);
            if best.is_none_or(|(v, _)| volume < v) {
                let capsule = Capsule {
                    a: mean + axis * start,
                    b: mean + axis * end,
                    radius,
                };
                best = Some((volume, capsule));
            }
        }
    }
    best.map(|(_, c)| c).unwrap_or(Capsule {
        a: mean,
        b: mean,
        radius: 0.0,
    })
}

/// Distances between a robot's links in a pose. Owns its scratch space: after `new`, `place` and
/// `distance` never allocate, so they can run on an RT thread.
#[derive(Debug, Clone)]
pub struct Checker {
    model: Model,
    poses: Vec<DAffine3>,
    /// Shapes and bounds placed in the root's frame.
    pub(crate) shapes: Vec<Capsule>,
    pub(crate) bounds: Vec<Capsule>,
}

impl Checker {
    pub fn new(model: Model) -> Self {
        let mut poses = Vec::new();
        model.link_poses(&[], &mut poses);
        Self {
            shapes: model.shapes.clone(),
            bounds: model.bounds.clone(),
            poses,
            model,
        }
    }

    pub fn model(&self) -> &Model {
        &self.model
    }

    /// Place every shape for joint positions `q`.
    pub fn place(&mut self, q: &[f32]) {
        self.model.link_poses(q, &mut self.poses);
        for (i, &link) in self.model.shaped.iter().enumerate() {
            let pose = &self.poses[link];
            let (start, end) = self.model.ranges[i];
            for k in start..end {
                self.shapes[k] = self.model.shapes[k].placed(pose);
            }
            self.bounds[i] = self.model.bounds[i].placed(pose);
        }
    }

    /// Check number `check`'s signed distance in the placed pose, exact below `cutoff`; at or above
    /// it, some value no smaller than `cutoff` (the bounding capsules prune what's far away).
    pub fn distance(&self, check: usize, cutoff: f64) -> f64 {
        match self.model.checks[check] {
            Check::Pair(a, b) => {
                let apart = self.bounds[a].distance(&self.bounds[b]);
                if apart >= cutoff {
                    return apart;
                }
                let (a_start, a_end) = self.model.ranges[a];
                let (b_start, b_end) = self.model.ranges[b];
                let mut best = cutoff;
                for first in &self.shapes[a_start..a_end] {
                    if first.distance(&self.bounds[b]) >= best {
                        continue;
                    }
                    for second in &self.shapes[b_start..b_end] {
                        best = best.min(first.distance(second));
                    }
                }
                best
            }
            Check::Ground(a) => {
                let height = self.model.ground.unwrap_or(f64::NEG_INFINITY);
                let apart = self.bounds[a].height_above(height);
                if apart >= cutoff {
                    return apart;
                }
                let (start, end) = self.model.ranges[a];
                self.shapes[start..end]
                    .iter()
                    .map(|s| s.height_above(height))
                    .fold(cutoff, f64::min)
            }
        }
    }
}
