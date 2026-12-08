//! The distance between two segments: the core of every capsule check.

use glam::DVec3;

/// Below this squared length a segment is a point, and two segments are parallel.
const EPSILON: f64 = 1e-18;

/// Distance between segments p1-q1 and p2-q2 (either may be a point). Ericson, Real-Time Collision
/// Detection, 5.1.9.
pub fn segment_distance(p1: DVec3, q1: DVec3, p2: DVec3, q2: DVec3) -> f64 {
    let d1 = q1 - p1;
    let d2 = q2 - p2;
    let r = p1 - p2;
    let a = d1.length_squared();
    let e = d2.length_squared();
    let f = d2.dot(r);
    let (s, t) = if a <= EPSILON && e <= EPSILON {
        (0.0, 0.0)
    } else if a <= EPSILON {
        (0.0, (f / e).clamp(0.0, 1.0))
    } else {
        let c = d1.dot(r);
        if e <= EPSILON {
            ((-c / a).clamp(0.0, 1.0), 0.0)
        } else {
            let b = d1.dot(d2);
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
    (p1 + d1 * s).distance(p2 + d2 * t)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn brute_force(p1: DVec3, q1: DVec3, p2: DVec3, q2: DVec3) -> f64 {
        let mut best = f64::INFINITY;
        for i in 0..=400 {
            let first = p1.lerp(q1, i as f64 / 400.0);
            for j in 0..=400 {
                best = best.min(first.distance(p2.lerp(q2, j as f64 / 400.0)));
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
            let mut point = || DVec3::new(next(), next(), next());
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
        let o = DVec3::ZERO;
        let point = DVec3::new(0.0, 3.0, 4.0);
        assert_eq!(segment_distance(o, o, point, point), 5.0);
        let (x, half_y) = (DVec3::X, DVec3::new(0.0, 0.5, 0.0));
        assert_eq!(segment_distance(o, x, half_y, x + half_y), 0.5);
        assert_eq!(segment_distance(o, x, 2.0 * x, 3.0 * x), 1.0);
    }
}
