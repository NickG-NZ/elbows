//! State estimation: the robot's joint state from what its devices measure, every RT cycle. Runs on
//! the RT thread: no allocation, no blocking.
//!
//! Positions come straight from the devices. Each joint's velocity is the device's own measurement
//! when it has one (a servo's speed register, a drive's encoder velocity) and `device_velocity` is
//! set, and otherwise the derivative of its position, low-pass filtered at `velocity_cutoff_hz`
//! (`[robotd.estimator]`). A device's estimate can lag: an STS3215's speed register trails a
//! filtered difference of its positions by ~10 ms.
//! Fusing other sensors (IMUs, force-torque) belongs here too, when a robot has them.

use rt_core::msgs::{Joints, MAX_JOINTS};

/// The estimated joint state.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JointEstimate {
    /// rad
    pub positions: Joints,
    /// rad/s
    pub velocities: Joints,
}

pub struct StateEstimator {
    velocity_cutoff_hz: f32,
    device_velocity: bool,
    /// The previous cycle's time and positions, for differentiating.
    previous: Option<(u64, Joints)>,
    /// Differentiated and filtered velocities (used for joints without a measured velocity).
    derived: Joints,
}

impl StateEstimator {
    pub fn new(velocity_cutoff_hz: f32, device_velocity: bool) -> Self {
        Self {
            velocity_cutoff_hz,
            device_velocity,
            previous: None,
            derived: [0.0; MAX_JOINTS],
        }
    }

    /// This cycle's estimate at `now_ns`, from measured `positions` and `velocities` (NaN for joints
    /// whose device doesn't measure velocity).
    pub fn update(
        &mut self,
        now_ns: u64,
        positions: &Joints,
        velocities: &Joints,
    ) -> JointEstimate {
        if let Some((then_ns, before)) = self.previous
            && now_ns > then_ns
        {
            let dt = (now_ns - then_ns) as f32 * 1e-9;
            let time_constant = 1.0 / (std::f32::consts::TAU * self.velocity_cutoff_hz);
            let gain = dt / (dt + time_constant);
            for ((derived, now), before) in self.derived.iter_mut().zip(positions).zip(&before) {
                let raw = (now - before) / dt;
                *derived += gain * (raw - *derived);
            }
        }
        self.previous = Some((now_ns, *positions));
        let velocities = std::array::from_fn(|j| {
            if self.device_velocity && velocities[j].is_finite() {
                velocities[j]
            } else {
                self.derived[j]
            }
        });
        JointEstimate {
            positions: *positions,
            velocities,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MS: u64 = 1_000_000;

    fn joints(first: f32) -> Joints {
        std::array::from_fn(|j| if j == 0 { first } else { 0.0 })
    }

    #[test]
    fn measured_velocity_wins() {
        let mut estimator = StateEstimator::new(20.0, true);
        estimator.update(0, &joints(0.0), &[f32::NAN; MAX_JOINTS]);
        let estimate = estimator.update(5 * MS, &joints(0.1), &joints(3.0));
        assert_eq!(estimate.velocities[0], 3.0);
        assert_eq!(estimate.positions[0], 0.1);
    }

    #[test]
    fn unmeasured_velocity_is_differentiated_and_filtered() {
        let mut estimator = StateEstimator::new(20.0, true);
        let unmeasured = [f32::NAN; MAX_JOINTS];
        assert_eq!(
            estimator.update(0, &joints(0.0), &unmeasured).velocities[0],
            0.0
        );
        // A steady 1 rad/s ramp, 5 ms cycles: the filtered estimate climbs to 1 rad/s.
        let mut velocity = 0.0;
        for k in 1..=100 {
            let t = k as f32 * 0.005;
            velocity = estimator
                .update(k * 5 * MS, &joints(t), &unmeasured)
                .velocities[0];
            if k == 1 {
                assert!(velocity > 0.0 && velocity < 1.0, "filtered: {velocity}");
            }
        }
        assert!((velocity - 1.0).abs() < 1e-3, "{velocity}");
    }

    #[test]
    fn device_velocity_can_be_ignored() {
        let mut estimator = StateEstimator::new(20.0, false);
        estimator.update(0, &joints(0.0), &joints(3.0));
        let estimate = estimator.update(5 * MS, &joints(0.005), &joints(3.0));
        assert!(
            estimate.velocities[0] < 1.0,
            "differentiated, not the device's 3.0"
        );
        assert!(estimate.velocities[0] > 0.0);
    }
}
