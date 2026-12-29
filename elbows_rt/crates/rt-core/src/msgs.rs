//! Messages crossing process boundaries. Fixed size, `#[repr(C)]`, `Pod`, no pointers.
//!
//! The same bytes go through shared memory and over the network, so the layout is the wire format:
//! every message's `#[type_name]` carries a layout version (`elbows.Plan/1`). Change a message's
//! fields and the `wire_layouts` test fails until the version is bumped.
//! See `docs/realtime-control.md` for the plan's semantics.
//!
//! Nothing here is specific to a robot. Messages are fixed-size (they are the bytes in shared memory
//! and on the wire), so joint arrays have a fixed capacity, [`MAX_JOINTS`], and each message says
//! how many slots its robot uses (`n_joints`); the rest are zero. The robot itself (its joints, in
//! order, and their limits) is described in its setup file, not here.

use bytemuck::{Pod, Zeroable};
use iceoryx2_bb_derive_macros::ZeroCopySend;
use iceoryx2_bb_elementary_traits::zero_copy_send::ZeroCopySend;

use crate::stats::CycleStats;

/// Joint slots in every message: covers arms, bimanual rigs, mobile manipulators and humanoids
/// with dexterous hands. A robot uses the first `n_joints`.
pub const MAX_JOINTS: usize = 64;
/// Waypoints per plan.
pub const MAX_WAYPOINTS: usize = 64;

/// One value per joint slot (position, velocity, …), in the robot's joint order.
pub type Joints = [f32; MAX_JOINTS];

/// A timed action chunk of joint positions: waypoint `k` applies at `t0_ns + k * dt_ns` on the robot's
/// `CLOCK_MONOTONIC`. Plans are sampled at the current time, never consumed as a queue.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable, ZeroCopySend)]
#[type_name("elbows.Plan/4")]
pub struct Plan {
    /// Set by the policy; increases with each plan.
    pub seq: u64,
    pub t0_ns: u64,
    /// `stamp_ns` of the robot state this plan was computed from.
    pub obs_stamp_ns: u64,
    pub dt_ns: u32,
    /// Valid waypoints, 1..=MAX_WAYPOINTS.
    pub n: u32,
    /// Joints this plan commands; must match the robot. Slots beyond it must be zero.
    pub n_joints: u32,
    /// 1 when q_ref contains an independent desired state trajectory, otherwise 0.
    pub has_reference: u32,
    /// Position actuator commands.
    pub q: [Joints; MAX_WAYPOINTS],
    pub q_ref: [Joints; MAX_WAYPOINTS],
}

#[derive(Debug, Clone, Copy)]
pub struct PlanLimits {
    /// The robot's joint count: plans must command exactly this many.
    pub n_joints: usize,
    pub q_min: Joints,
    pub q_max: Joints,
    /// Reject a plan computed from an observation older than this.
    pub max_obs_age_ns: u64,
    /// Reject a plan whose target at "now" is further than this from the current target (per joint).
    pub max_jump: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum PlanError {
    #[error("n must be 1..=MAX_WAYPOINTS")]
    Length,
    #[error("wrong joint count for this robot (or unused joint slots not zero)")]
    Joints,
    #[error("invalid state reference flag")]
    Reference,
    #[error("dt must be positive")]
    Dt,
    #[error("non-finite waypoint")]
    NonFinite,
    #[error("waypoint outside joint limits")]
    Limits,
    #[error("observation too old (or from the future)")]
    Stale,
    #[error("jump from current target too large")]
    Jump,
    #[error("plan already over")]
    Expired,
    #[error("robot not enabled")]
    NotEnabled,
    #[error("enable's hold check still running")]
    Settling,
    #[error("a waypoint would bring links closer than allowed")]
    Collision,
    #[error("stopped short: the next target would bring links closer than allowed")]
    CollisionStop,
}

impl Plan {
    pub fn waypoints(&self) -> &[Joints] {
        &self.q[..(self.n as usize).min(MAX_WAYPOINTS)]
    }

    /// Time of the last waypoint.
    pub fn end_ns(&self) -> u64 {
        self.t0_ns
            .saturating_add(self.n.saturating_sub(1) as u64 * self.dt_ns as u64)
    }

    /// Everything the controller checks before accepting a plan from another process.
    pub fn validate(
        &self,
        now_ns: u64,
        current: &Joints,
        current_ref: &Joints,
        lim: &PlanLimits,
    ) -> Result<(), PlanError> {
        if self.n == 0 || self.n as usize > MAX_WAYPOINTS {
            return Err(PlanError::Length);
        }
        let nj = lim.n_joints;
        if self.n_joints as usize != nj || nj > MAX_JOINTS {
            return Err(PlanError::Joints);
        }
        if self.dt_ns == 0 {
            return Err(PlanError::Dt);
        }
        if self.obs_stamp_ns > now_ns || now_ns - self.obs_stamp_ns > lim.max_obs_age_ns {
            return Err(PlanError::Stale);
        }
        if self.n > 1 && now_ns > self.end_ns() {
            return Err(PlanError::Expired);
        }
        if self.has_reference > 1 {
            return Err(PlanError::Reference);
        }
        self.validate_positions(self.waypoints(), current, now_ns, lim)?;
        if let Some(points) = self.reference_waypoints() {
            self.validate_positions(points, current_ref, now_ns, lim)?;
        }
        Ok(())
    }

    fn validate_positions(
        &self,
        points: &[Joints],
        current: &Joints,
        now_ns: u64,
        lim: &PlanLimits,
    ) -> Result<(), PlanError> {
        let nj = lim.n_joints;
        for q in points {
            if q[nj..].iter().any(|&x| x != 0.0) {
                return Err(PlanError::Joints);
            }
            if q[..nj].iter().any(|x| !x.is_finite()) {
                return Err(PlanError::NonFinite);
            }
            // Within the limits, or (for a joint commanded outside them, e.g. resting against a
            // stop) no further out than it is now: a plan may hold it or bring it back, never
            // push it further.
            let outside = |j: usize| {
                let lower = lim.q_min[j].min(current[j]);
                let upper = lim.q_max[j].max(current[j]);
                q[j] < lower || q[j] > upper
            };
            if (0..nj).any(outside) {
                return Err(PlanError::Limits);
            }
        }
        let target = self.interpolate(points, now_ns);
        if (0..nj).any(|j| (target[j] - current[j]).abs() > lim.max_jump) {
            return Err(PlanError::Jump);
        }
        Ok(())
    }

    /// Target at time `t_ns`: linear between waypoints, held at the ends. Call only after `validate`.
    pub fn sample(&self, t_ns: u64) -> Joints {
        self.interpolate(self.waypoints(), t_ns)
    }

    pub fn reference_waypoints(&self) -> Option<&[Joints]> {
        (self.has_reference == 1).then(|| &self.q_ref[..self.waypoints().len()])
    }

    pub fn sample_reference(&self, t_ns: u64) -> Option<Joints> {
        self.reference_waypoints()
            .map(|points| self.interpolate(points, t_ns))
    }

    fn interpolate(&self, w: &[Joints], t_ns: u64) -> Joints {
        if t_ns <= self.t0_ns || w.len() == 1 {
            return w[0];
        }
        let pos = (t_ns - self.t0_ns) as f64 / self.dt_ns as f64;
        let k = pos as usize;
        if k + 1 >= w.len() {
            return w[w.len() - 1];
        }
        let a = (pos - k as f64) as f32;
        std::array::from_fn(|j| w[k][j] + a * (w[k + 1][j] - w[k][j]))
    }
}

/// What the RT thread is doing.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    /// Not commanding the robot (torque off, once there are drivers). The start state; `enable` leaves it.
    Disabled = 0,
    /// Holding the last target. Where `enable` and a finished or stale plan end up.
    Hold = 1,
    /// Following a plan.
    Running = 2,
    /// Latched after a fault (e.g. repeated overruns, device error). Needs a restart for now.
    Fault = 3,
}

impl Mode {
    pub fn from_u32(v: u32) -> Option<Self> {
        [Mode::Disabled, Mode::Hold, Mode::Running, Mode::Fault]
            .into_iter()
            .find(|m| *m as u32 == v)
    }

    pub fn name(self) -> &'static str {
        match self {
            Mode::Disabled => "disabled",
            Mode::Hold => "hold",
            Mode::Running => "running",
            Mode::Fault => "fault",
        }
    }
}

/// Published by the RT thread every cycle.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable, ZeroCopySend)]
#[type_name("elbows.JointState/4")]
pub struct JointState {
    /// `CLOCK_MONOTONIC` time of the cycle this state was measured in. Policies echo it as
    /// `Plan::obs_stamp_ns`.
    pub stamp_ns: u64,
    pub cycle: u64,
    /// `seq` of the plan being followed, 0 if none.
    pub plan_seq: u64,
    /// A [`Mode`] as u32.
    pub mode: u32,
    pub plans_rejected: u32,
    /// Joints the robot has; slots beyond are zero.
    pub n_joints: u32,
    pub _reserved: u32,
    /// Commanded positions.
    pub q_cmd: Joints,
    /// Measured positions.
    pub q_meas: Joints,
    /// Joint velocities (rad/s): measured by the device where it can, else estimated by robotd.
    pub qd_meas: Joints,
    /// Desired joint positions used by tracking supervision.
    pub q_ref: Joints,
}

/// What the RT thread reports about itself, ~10 Hz.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable, ZeroCopySend)]
#[type_name("elbows.Status/5")]
pub struct Status {
    pub stats: CycleStats,
    pub last: JointState,
}

/// Largest image a message carries: 1280×720 RGB.
pub const MAX_IMAGE_BYTES: usize = 1280 * 720 * 3;

/// How an [`Image`]'s pixels are laid out.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PixelFormat {
    /// 3 bytes per pixel, R G B, rows top to bottom.
    Rgb8 = 1,
}

impl PixelFormat {
    pub fn from_u32(v: u32) -> Option<Self> {
        (v == Self::Rgb8 as u32).then_some(Self::Rgb8)
    }
}

/// A camera frame. Megabytes: never put one on the stack; publish with `publish_with` and read with
/// `latest_with`, which work in place.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable, ZeroCopySend)]
#[type_name("elbows.Image/1")]
pub struct Image {
    /// `CLOCK_MONOTONIC` when the driver received the frame.
    pub stamp_ns: u64,
    /// Frame counter since the camera started.
    pub seq: u64,
    pub width: u32,
    pub height: u32,
    /// A [`PixelFormat`].
    pub format: u32,
    /// Bytes of `data` in use (width · height · 3 for RGB8).
    pub len: u32,
    pub data: [u8; MAX_IMAGE_BYTES],
}

impl Image {
    /// The pixel bytes in use.
    pub fn pixels(&self) -> &[u8] {
        &self.data[..(self.len as usize).min(MAX_IMAGE_BYTES)]
    }
}

/// Points one scan can carry.
pub const MAX_SCAN_POINTS: usize = 1024;

/// One turn of a planar lidar, in the sensor's frame: right-handed, x to its front, z up, angles
/// counterclockwise from x. Points are in the order they were measured, evenly spaced in time.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable, ZeroCopySend)]
#[type_name("elbows.LaserScan/1")]
pub struct LaserScan {
    /// `CLOCK_MONOTONIC` time of the first point.
    pub stamp_ns: u64,
    /// From the first point to the last.
    pub duration_ns: u64,
    /// Scan counter since the lidar started.
    pub seq: u64,
    /// Rotation rate the sensor reports (rad/s), negative clockwise.
    pub speed_rad_s: f32,
    /// Points in use; slots beyond are zero.
    pub n: u32,
    /// Radians in [0, 2π).
    pub angle: [f32; MAX_SCAN_POINTS],
    /// Metres; NaN where nothing came back.
    pub range: [f32; MAX_SCAN_POINTS],
    /// Strength of the return, in the sensor's own units.
    pub intensity: [f32; MAX_SCAN_POINTS],
}

impl LaserScan {
    /// The points that returned something, as ([x, y] in metres, intensity).
    pub fn points(&self) -> impl Iterator<Item = ([f32; 2], f32)> + '_ {
        (0..(self.n as usize).min(MAX_SCAN_POINTS))
            .filter(|&i| self.range[i].is_finite())
            .map(|i| {
                let (sin, cos) = self.angle[i].sin_cos();
                (
                    [self.range[i] * cos, self.range[i] * sin],
                    self.intensity[i],
                )
            })
    }
}

// Raw-byte messages assume little-endian peers (x86-64 and ARM64 both are).
const _: () = assert!(cfg!(target_endian = "little"));

#[cfg(test)]
mod tests {
    use super::*;

    const MS: u64 = 1_000_000;
    /// Any robot: 3 joints here.
    const NJ: usize = 3;

    /// `v` in each of the robot's joints, zero beyond.
    fn joints(v: f32) -> Joints {
        std::array::from_fn(|j| if j < NJ { v } else { 0.0 })
    }

    fn limits() -> PlanLimits {
        PlanLimits {
            n_joints: NJ,
            q_min: joints(-3.0),
            q_max: joints(3.0),
            max_obs_age_ns: 500 * MS,
            max_jump: 0.5,
        }
    }

    fn ramp(t0_ns: u64) -> Plan {
        let mut p = Plan::zeroed();
        p.t0_ns = t0_ns;
        p.obs_stamp_ns = t0_ns;
        p.dt_ns = (10 * MS) as u32;
        p.n = 3;
        p.n_joints = NJ as u32;
        for (k, q) in p.q.iter_mut().take(3).enumerate() {
            *q = joints(k as f32 * 0.1);
        }
        p
    }

    #[test]
    fn samples_by_time() {
        let p = ramp(1000 * MS);
        assert_eq!(p.sample(0)[0], 0.0);
        assert!((p.sample(1005 * MS)[0] - 0.05).abs() < 1e-6);
        assert!((p.sample(1015 * MS)[0] - 0.15).abs() < 1e-6);
        assert_eq!(p.sample(5000 * MS), joints(0.2));
        assert_eq!(p.end_ns(), 1020 * MS);
    }

    #[test]
    fn validates() {
        let now = 1000 * MS;
        let cur = joints(0.0);
        assert_eq!(ramp(now).validate(now, &cur, &cur, &limits()), Ok(()));
        let check = |f: fn(&mut Plan)| {
            let mut p = ramp(now);
            f(&mut p);
            p.validate(now, &cur, &cur, &limits())
        };
        assert_eq!(check(|p| p.n = 0), Err(PlanError::Length));
        assert_eq!(
            check(|p| p.n = MAX_WAYPOINTS as u32 + 1),
            Err(PlanError::Length)
        );
        assert_eq!(check(|p| p.n_joints = 2), Err(PlanError::Joints));
        assert_eq!(check(|p| p.q[1][NJ] = 0.1), Err(PlanError::Joints));
        assert_eq!(check(|p| p.dt_ns = 0), Err(PlanError::Dt));
        assert_eq!(check(|p| p.q[1][2] = f32::NAN), Err(PlanError::NonFinite));
        assert_eq!(check(|p| p.q[2][0] = 9.0), Err(PlanError::Limits));

        // A joint commanded past its limit (3.0 here) may stay there or come back, not go further.
        let mut beyond = joints(0.0);
        beyond[0] = 3.2;
        let mut back = ramp(now);
        back.q[0][0] = 3.2;
        back.q[1][0] = 3.0;
        back.q[2][0] = 2.9;
        assert_eq!(back.validate(now, &beyond, &beyond, &limits()), Ok(()));
        back.q[2][0] = 3.3;
        assert_eq!(
            back.validate(now, &beyond, &beyond, &limits()),
            Err(PlanError::Limits)
        );
        assert_eq!(check(|p| p.obs_stamp_ns = 0), Err(PlanError::Stale));
        assert_eq!(check(|p| p.q[0] = joints(0.9)), Err(PlanError::Jump));
        assert_eq!(
            ramp(now).validate(now + 100 * MS, &cur, &cur, &limits()),
            Err(PlanError::Expired)
        );
    }

    #[test]
    fn validates_reference_independently() {
        let now = 1000 * MS;
        let cur = joints(0.0);
        let cur_ref = joints(1.0);
        let mut plan = ramp(now);
        plan.has_reference = 1;
        plan.q_ref[0] = cur_ref;
        plan.q_ref[1] = joints(1.2);
        assert_eq!(plan.validate(now, &cur, &cur_ref, &limits()), Ok(()));
        assert!((plan.sample_reference(now + 5 * MS).unwrap()[0] - 1.1).abs() < 1e-6);
        assert_eq!(
            plan.validate(now, &cur, &cur, &limits()),
            Err(PlanError::Jump)
        );
        plan.q_ref[1][0] = f32::NAN;
        assert_eq!(
            plan.validate(now, &cur, &cur_ref, &limits()),
            Err(PlanError::NonFinite)
        );
        plan.q_ref[1][0] = 5.0;
        assert_eq!(
            plan.validate(now, &cur, &cur_ref, &limits()),
            Err(PlanError::Limits)
        );
    }

    /// Snapshot of every wire message's layout. If this fails, a message's fields changed: bump the
    /// `/N` in its `#[type_name]` (old peers then refuse it instead of misreading it), then update
    /// the numbers here.
    #[test]
    fn wire_layouts() {
        use crate::stats::{CycleStats, Histogram};
        use crate::type_name;
        use std::mem::offset_of;

        assert_eq!((MAX_JOINTS, MAX_WAYPOINTS), (64, 64));
        assert_eq!(type_name::<Plan>(), "elbows.Plan/4");
        assert_eq!(
            (
                size_of::<Plan>(),
                offset_of!(Plan, t0_ns),
                offset_of!(Plan, obs_stamp_ns),
                offset_of!(Plan, dt_ns),
            ),
            (32808, 8, 16, 24)
        );
        assert_eq!(
            (
                offset_of!(Plan, n),
                offset_of!(Plan, n_joints),
                offset_of!(Plan, q)
            ),
            (28, 32, 40)
        );

        assert_eq!(type_name::<JointState>(), "elbows.JointState/4");
        assert_eq!(
            (
                size_of::<JointState>(),
                offset_of!(JointState, mode),
                offset_of!(JointState, plans_rejected),
                offset_of!(JointState, n_joints),
            ),
            (1064, 24, 28, 32)
        );
        assert_eq!(
            (
                offset_of!(JointState, q_cmd),
                offset_of!(JointState, q_meas),
                offset_of!(JointState, qd_meas)
            ),
            (40, 296, 552)
        );

        assert_eq!(type_name::<Image>(), "elbows.Image/1");
        assert_eq!(
            (
                size_of::<Image>(),
                offset_of!(Image, len),
                offset_of!(Image, data)
            ),
            (32 + MAX_IMAGE_BYTES, 28, 32)
        );
        assert_eq!(type_name::<LaserScan>(), "elbows.LaserScan/1");
        assert_eq!(
            (
                size_of::<LaserScan>(),
                offset_of!(LaserScan, n),
                offset_of!(LaserScan, angle),
                offset_of!(LaserScan, range),
                offset_of!(LaserScan, intensity)
            ),
            (32 + 12 * MAX_SCAN_POINTS, 28, 32, 4128, 8224)
        );
        assert_eq!(type_name::<Status>(), "elbows.Status/5");
        assert_eq!((size_of::<Status>(), offset_of!(Status, last)), (1480, 416));
        assert_eq!(type_name::<CycleStats>(), "elbows.CycleStats/1");
        assert_eq!(
            (size_of::<CycleStats>(), offset_of!(CycleStats, exec)),
            (416, 216)
        );
        assert_eq!(type_name::<Histogram>(), "elbows.Histogram/1");
        assert_eq!(
            (size_of::<Histogram>(), offset_of!(Histogram, max_ns)),
            (200, 192)
        );
    }
}
