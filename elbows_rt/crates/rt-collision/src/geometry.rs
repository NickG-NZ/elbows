//! Points, poses and distances between segments, in f64 (a robot's joints arrive as f32).

pub type Vec3 = [f64; 3];

pub fn add(a: Vec3, b: Vec3) -> Vec3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

pub fn sub(a: Vec3, b: Vec3) -> Vec3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

pub fn scale(a: Vec3, s: f64) -> Vec3 {
    [a[0] * s, a[1] * s, a[2] * s]
}

pub fn dot(a: Vec3, b: Vec3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

pub fn norm(a: Vec3) -> f64 {
    dot(a, a).sqrt()
}

/// Below this squared length a segment is a point, and two segments are parallel.
const EPSILON: f64 = 1e-18;

/// Distance between segments p1-q1 and p2-q2 (either may be a point). Ericson, Real-Time Collision
/// Detection, 5.1.9.
pub fn segment_distance(p1: Vec3, q1: Vec3, p2: Vec3, q2: Vec3) -> f64 {
    let d1 = sub(q1, p1);
    let d2 = sub(q2, p2);
    let r = sub(p1, p2);
    let a = dot(d1, d1);
    let e = dot(d2, d2);
    let f = dot(d2, r);
    let (s, t) = if a <= EPSILON && e <= EPSILON {
        (0.0, 0.0)
    } else if a <= EPSILON {
        (0.0, (f / e).clamp(0.0, 1.0))
    } else {
        let c = dot(d1, r);
        if e <= EPSILON {
            ((-c / a).clamp(0.0, 1.0), 0.0)
        } else {
            let b = dot(d1, d2);
            let denominator = a * e - b * b;
            // Parallel: any s works; take 0 and let t follow.
            let s = if denominator > EPSILON {
                ((b * f - c * e) / denominator).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let t = (b * s + f) / e;
            if t < 0.0 {
                ((-c / a).clamp(0.0, 1.0), 0.0)
            } else if t > 1.0 {
                (((b - c) / a).clamp(0.0, 1.0), 1.0)
            } else {
                (s, t)
            }
        }
    };
    norm(sub(add(p1, scale(d1, s)), add(p2, scale(d2, t))))
}

/// A rigid transform: `rotation` (row-major) then `translation`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Pose {
    pub rotation: [[f64; 3]; 3],
    pub translation: Vec3,
}

impl Pose {
    pub const IDENTITY: Self = Self {
        rotation: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        translation: [0.0; 3],
    };

    /// URDF's `<origin xyz rpy>`: rotation Rz(yaw) Ry(pitch) Rx(roll).
    pub fn from_xyz_rpy(xyz: Vec3, rpy: Vec3) -> Self {
        let (sr, cr) = rpy[0].sin_cos();
        let (sp, cp) = rpy[1].sin_cos();
        let (sy, cy) = rpy[2].sin_cos();
        Self {
            rotation: [
                [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                [-sp, cp * sr, cp * cr],
            ],
            translation: xyz,
        }
    }

    /// A rotation by `angle` about the unit vector `axis` (Rodrigues).
    pub fn rotation_about(axis: Vec3, angle: f64) -> Self {
        let (s, c) = angle.sin_cos();
        let k = 1.0 - c;
        let [x, y, z] = axis;
        Self {
            rotation: [
                [c + x * x * k, x * y * k - z * s, x * z * k + y * s],
                [y * x * k + z * s, c + y * y * k, y * z * k - x * s],
                [z * x * k - y * s, z * y * k + x * s, c + z * z * k],
            ],
            translation: [0.0; 3],
        }
    }

    pub fn translation_by(offset: Vec3) -> Self {
        Self {
            translation: offset,
            ..Self::IDENTITY
        }
    }

    pub fn rotate(&self, v: Vec3) -> Vec3 {
        let r = &self.rotation;
        [dot(r[0], v), dot(r[1], v), dot(r[2], v)]
    }

    pub fn apply(&self, point: Vec3) -> Vec3 {
        add(self.rotate(point), self.translation)
    }

    /// `self` then `other`, in `self`'s frame: the pose of a frame given relative to this one.
    pub fn then(&self, other: &Self) -> Self {
        let mut rotation = [[0.0; 3]; 3];
        for (i, row) in rotation.iter_mut().enumerate() {
            for (j, value) in row.iter_mut().enumerate() {
                *value = (0..3)
                    .map(|k| self.rotation[i][k] * other.rotation[k][j])
                    .sum();
            }
        }
        Self {
            rotation,
            translation: self.apply(other.translation),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn brute_force(p1: Vec3, q1: Vec3, p2: Vec3, q2: Vec3) -> f64 {
        let mut best = f64::INFINITY;
        for i in 0..=400 {
            let first = add(p1, scale(sub(q1, p1), i as f64 / 400.0));
            for j in 0..=400 {
                let second = add(p2, scale(sub(q2, p2), j as f64 / 400.0));
                best = best.min(norm(sub(first, second)));
            }
        }
        best
    }

    #[test]
    fn segment_distance_matches_brute_force() {
        // A small deterministic generator: no rand dependency.
        let mut state = 12345u64;
        let mut next = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 33) as f64 / (1u64 << 31) as f64) * 2.0 - 1.0
        };
        for _ in 0..50 {
            let mut point = || [next(), next(), next()];
            let (p1, q1, p2, q2) = (point(), point(), point(), point());
            let exact = segment_distance(p1, q1, p2, q2);
            assert!(
                (exact - brute_force(p1, q1, p2, q2)).abs() < 5e-3,
                "{exact}"
            );
        }
    }

    #[test]
    fn segment_distance_handles_points_and_parallel_segments() {
        let o = [0.0; 3];
        assert_eq!(
            segment_distance(o, o, [0.0, 3.0, 4.0], [0.0, 3.0, 4.0]),
            5.0
        );
        assert_eq!(
            segment_distance(o, [1.0, 0.0, 0.0], [0.0, 0.5, 0.0], [1.0, 0.5, 0.0]),
            0.5
        );
        assert_eq!(
            segment_distance(o, [1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [3.0, 0.0, 0.0]),
            1.0
        );
    }

    #[test]
    fn poses_compose_like_urdf() {
        let quarter = std::f64::consts::FRAC_PI_2;
        let yaw = Pose::from_xyz_rpy([1.0, 0.0, 0.0], [0.0, 0.0, quarter]);
        let p = yaw.apply([1.0, 0.0, 0.0]);
        assert!(norm(sub(p, [1.0, 1.0, 0.0])) < 1e-12, "{p:?}");
        let about_z = Pose::rotation_about([0.0, 0.0, 1.0], quarter);
        assert!(norm(sub(about_z.rotate([1.0, 0.0, 0.0]), [0.0, 1.0, 0.0])) < 1e-12);
        let both = yaw.then(&about_z);
        assert!(norm(sub(both.apply([1.0, 0.0, 0.0]), [0.0, 0.0, 0.0])) < 1e-12);
    }
}
