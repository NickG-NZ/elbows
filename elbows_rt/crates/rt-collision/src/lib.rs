//! Collision checks between a robot's links, cheap enough for an RT loop.
//!
//! Each link is a set of capsules (`a`-`b` segment plus radius; a sphere when a == b) in its frame,
//! from a collision-shapes TOML file; the URDF places the links for given joint positions. Two
//! shapes' signed distance is the distance between their cores less both radii. Each link also has
//! one bounding capsule around all its shapes, so link pairs far apart cost one distance.
//!
//! [`Guard`] applies the rule robotd uses: link pairs may come no closer than `margin`, except
//! those already closer when the guard is armed (a robot that rests with links touching), which
//! may come no closer than they were.
//!
//! Hardware-agnostic: the robot is described by its URDF and shapes file only.

mod distance;
mod model;

pub use distance::segment_distance;
pub use model::{Capsule, Check, Checker, Model, bounding_capsule};

/// A pose the guard refuses: check `check` (an index into `Model::checks`) would be at
/// `distance`, below its `floor` (metres).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Blocked {
    pub check: usize,
    pub distance: f64,
    pub floor: f64,
}

/// Refuses poses that bring links closer than allowed. No allocation after `new`.
#[derive(Debug, Clone)]
pub struct Guard {
    checker: Checker,
    margin: f64,
    tolerance: f64,
    /// Per check: the smallest distance allowed.
    floors: Vec<f64>,
}

impl Guard {
    /// Link pairs must stay `margin` apart (metres) until [`Guard::arm`] accepts closer ones.
    /// `tolerance`: how much closer than at arming a pair already inside the margin may come
    /// (sensor noise, a plan returning to roughly where it started).
    pub fn new(model: Model, margin: f64, tolerance: f64) -> Self {
        let floors = vec![margin; model.checks().len()];
        Self {
            checker: Checker::new(model),
            margin,
            tolerance,
            floors,
        }
    }

    /// Accept the pose `q` the robot starts from: a pair closer than the margin there may stay as
    /// close (less the tolerance), never come closer.
    pub fn arm(&mut self, q: &[f32]) {
        self.checker.place(q);
        for (check, floor) in self.floors.iter_mut().enumerate() {
            let distance = self.checker.distance(check, self.margin + self.tolerance);
            *floor = self.margin.min(distance - self.tolerance);
        }
    }

    /// Whether joint positions `q` keep every pair at or above its floor.
    pub fn check(&mut self, q: &[f32]) -> Result<(), Blocked> {
        self.checker.place(q);
        for (check, &floor) in self.floors.iter().enumerate() {
            let distance = self.checker.distance(check, floor);
            if distance < floor {
                return Err(Blocked {
                    check,
                    distance,
                    floor,
                });
            }
        }
        Ok(())
    }

    pub fn floors(&self) -> &[f64] {
        &self.floors
    }

    pub fn model(&self) -> &Model {
        self.checker.model()
    }

    /// For people: "shoulder_link / gripper_link 4.1 mm apart, allowed 5.0".
    pub fn describe(&self, blocked: &Blocked) -> String {
        describe(self.model(), blocked)
    }
}

/// For people: "shoulder_link / gripper_link 4.1 mm apart, allowed 5.0" (negative: overlapping).
pub fn describe(model: &Model, blocked: &Blocked) -> String {
    let pair = model
        .checks()
        .get(blocked.check)
        .map_or("?".into(), |&check| model.describe(check));
    format!(
        "{pair} {:.1} mm apart, allowed {:.1}",
        blocked.distance * 1000.0,
        blocked.floor * 1000.0
    )
}

#[cfg(test)]
mod tests;
