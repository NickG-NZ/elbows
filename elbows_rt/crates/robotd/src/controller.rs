//! Modes, plan following and the safety checks that apply to every device: accept validated plans,
//! sample the active one each cycle, hold when it ends. Runs on the RT thread: no allocation, no
//! blocking.
//!
//! ```text
//!            enable              valid plan
//! Disabled ─────────▶ Hold ◀──────────────────▶ Running
//!     ▲                │   plan ends / `hold`      │
//!     └──── `stop` ────┴───────────────────────────┘
//! any mode ── fault (overruns, device error) ──▶ Fault (latched until restart)
//! ```
//!
//! Safety ([`Safety`], from `[robotd.safety]`):
//! - **Speed limit.** The commanded target moves toward the plan's at most `max_speed` per joint, in
//!   every enabled mode, so a plan that jumps (or a hold far from the target) is followed at a
//!   bounded speed.
//! - **Hold check at enable.** For `hold_check` after `enable`, the joints are told to stay where
//!   they are and plans are refused. A joint that drifts more than `hold_check_drift` is chasing
//!   something other than its goal (seen on STS servos holding a stale internal target): torque off
//!   and Fault. Power-cycle the servos to clear it.
//! - **Tracking error.** A joint more than `max_tracking_error` from its state reference for
//!   `tracking_error_time` (a collision, too little torque, a servo ignoring its goal) latches Fault
//!   holding where the robot is. If it still doesn't follow for as long again, torque off.
//! - **Collisions** (with a [`Guard`], from `[robotd.collision]`): link pairs may come no closer than
//!   the margin, except pairs already closer at `enable`, which may come no closer than they were
//!   (a robot that rests with links touching can start and return there). A plan with a waypoint
//!   that breaks this is refused; a commanded target that would (between waypoints, or holding)
//!   isn't sent: the robot stops short and holds, and the plan is dropped. Not a fault.
//!
//! Not yet: blending between plans (`realtime-control.md` suggests 50–100 ms).

use rt_collision::{Blocked, Guard};
use rt_core::msgs::{Joints, MAX_JOINTS, Mode, Plan, PlanError, PlanLimits};

/// Safety limits applied to every device's joints.
#[derive(Debug, Clone, Copy)]
pub struct Safety {
    /// rad/s per joint; infinite: no limit.
    pub max_speed: f32,
    pub hold_check_ns: u64,
    /// rad.
    pub hold_check_drift: f32,
    /// rad.
    pub max_tracking_error: f32,
    pub tracking_error_ns: u64,
}

impl Safety {
    /// No checks and no speed limit.
    #[cfg(test)]
    pub const NONE: Self = Self {
        max_speed: f32::INFINITY,
        hold_check_ns: 0,
        hold_check_drift: f32::INFINITY,
        max_tracking_error: f32::INFINITY,
        tracking_error_ns: 0,
    };
}

/// Why a safety check latched Fault. `joint` indexes the robot's joints.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Trip {
    /// A joint drifted while told to hold at enable. Torque off.
    HoldCheck { joint: usize, drift: f32 },
    /// A joint lagged its target too long. Holding where the robot is.
    Tracking { joint: usize, error: f32 },
    /// Still lagging after the tracking fault. Torque off.
    TrackingLost { joint: usize, error: f32 },
}

/// A mode change requested by the supervisor. The controller decides whether to apply it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModeCommand {
    Enable,
    Hold,
    Stop,
}

pub struct Controller {
    limits: PlanLimits,
    safety: Safety,
    mode: Mode,
    plan: Option<Plan>,
    /// Desired actuator command before slew limiting.
    command_goal: Joints,
    /// What is commanded: moves toward `command_goal` within the speed limit.
    command_position: Joints,
    last_step_ns: Option<u64>,
    /// While enabling: the pose to hold, and until when.
    hold_check: Option<(Joints, u64)>,
    /// Since when some joint has been too far from its target.
    lagging_since: Option<u64>,
    rejected: u32,
    /// Why `enable` is refused, if it is (e.g. the devices can't command the joints).
    no_enable: Option<&'static str>,
    /// Enabled since the last `stop`: the joints are being commanded (holding through a fault).
    enabled: bool,
    /// Collision checks on plans and commanded targets, if the robot has shapes.
    guard: Option<Guard>,
    /// What the guard last refused, until the RT loop takes it to report.
    blocked: Option<Blocked>,
}

impl Controller {
    pub fn new(limits: PlanLimits, safety: Safety, initial: Joints) -> Self {
        Self {
            limits,
            safety,
            mode: Mode::Disabled,
            plan: None,
            command_goal: initial,
            command_position: initial,
            last_step_ns: None,
            hold_check: None,
            lagging_since: None,
            rejected: 0,
            no_enable: None,
            enabled: false,
            guard: None,
            blocked: None,
        }
    }

    /// Check plans and commanded targets for collisions between links.
    pub fn with_guard(mut self, guard: Guard) -> Self {
        self.guard = Some(guard);
        self
    }

    /// What the guard refused since the last call: a plan's waypoint (after `offer` returned
    /// `Collision`) or a commanded target (the robot stopped short).
    pub fn take_blocked(&mut self) -> Option<Blocked> {
        self.blocked.take()
    }

    /// Observe only: refuse `enable`, saying `why`. For devices that can't command the joints.
    pub fn observe_only(mut self, why: &'static str) -> Self {
        self.no_enable = Some(why);
        self
    }

    /// The measured pose, every cycle. While disabled nothing is commanded, so the commanded pose
    /// follows the measured one (and `enable` holds it).
    pub fn observe(&mut self, measured: &Joints) {
        if self.mode == Mode::Disabled {
            self.hold_at(measured);
        }
    }

    fn hold_at(&mut self, q: &Joints) {
        self.command_goal = *q;
        self.command_position = *q;
    }

    /// The safety checks, every cycle, on the measured pose at `now_ns`. A trip latches Fault (and
    /// says why, once).
    pub fn supervise(&mut self, measured: &Joints, now_ns: u64) -> Option<Trip> {
        if !self.enabled {
            return None;
        }
        let n = self.limits.n_joints.min(MAX_JOINTS);
        let worst = |a: &Joints, b: &Joints| {
            (0..n)
                .map(|j| (j, (a[j] - b[j]).abs()))
                .fold((0, 0.0f32), |w, x| if x.1 > w.1 { x } else { w })
        };
        if let Some((pose, until)) = self.hold_check {
            let (joint, drift) = worst(measured, &pose);
            if drift > self.safety.hold_check_drift {
                self.fault();
                self.enabled = false; // torque off: the servo isn't obeying its goal
                return Some(Trip::HoldCheck { joint, drift });
            }
            if now_ns >= until {
                self.hold_check = None;
            }
            return None;
        }
        let (joint, error) = worst(measured, &self.reference_at(now_ns));
        if error <= self.safety.max_tracking_error {
            self.lagging_since = None;
            return None;
        }
        let since = *self.lagging_since.get_or_insert(now_ns);
        if now_ns - since < self.safety.tracking_error_ns {
            return None;
        }
        self.lagging_since = None;
        if self.mode == Mode::Fault {
            self.enabled = false;
            return Some(Trip::TrackingLost { joint, error });
        }
        self.fault();
        self.hold_at(measured);
        Some(Trip::Tracking { joint, error })
    }

    /// Apply a mode command, or say why not. `measured` is the current measured pose: enabling holds
    /// where the robot actually is, so it never jumps.
    pub fn command(
        &mut self,
        cmd: ModeCommand,
        measured: &Joints,
        now_ns: u64,
    ) -> Result<(), &'static str> {
        match (cmd, self.mode) {
            (ModeCommand::Stop, Mode::Fault) => {
                self.enabled = false;
                Ok(())
            }
            (_, Mode::Fault) => Err("fault latched; restart robotd"),
            (ModeCommand::Enable, Mode::Disabled) if self.no_enable.is_some() => {
                Err(self.no_enable.unwrap_or_default())
            }
            (ModeCommand::Enable, Mode::Disabled) => {
                self.hold_at(measured);
                let n = self.limits.n_joints.min(MAX_JOINTS);
                if let Some(guard) = &mut self.guard {
                    guard.arm(&measured[..n]); // contact the robot starts in is accepted
                }
                self.mode = Mode::Hold;
                self.enabled = true;
                self.lagging_since = None;
                self.hold_check = (self.safety.hold_check_ns > 0)
                    .then_some((*measured, now_ns + self.safety.hold_check_ns));
                Ok(())
            }
            (ModeCommand::Enable, _) => Ok(()),
            (ModeCommand::Hold, Mode::Disabled) => Err("disabled; enable first"),
            (ModeCommand::Hold, _) => {
                if self.plan.as_ref().is_some_and(|p| p.has_reference == 1) {
                    self.hold_at(measured);
                } else {
                    self.command_goal = self.command_position;
                }
                self.plan = None;
                self.mode = Mode::Hold;
                Ok(())
            }
            (ModeCommand::Stop, _) => {
                self.plan = None;
                self.mode = Mode::Disabled;
                self.enabled = false;
                self.hold_check = None;
                Ok(())
            }
        }
    }

    /// Offer a plan from the policy. Invalid plans are counted and ignored; the old one keeps running.
    pub fn offer(&mut self, plan: &Plan, now_ns: u64) -> Result<(), PlanError> {
        match self.mode {
            Mode::Fault => return Ok(()), // latched: ignore quietly
            Mode::Disabled => {
                self.reject();
                return Err(PlanError::NotEnabled);
            }
            Mode::Hold | Mode::Running => {}
        }
        if self.hold_check.is_some() {
            self.reject();
            return Err(PlanError::Settling);
        }
        if let Err(e) = plan.validate(
            now_ns,
            &self.command_position,
            &self.reference_at(now_ns),
            &self.limits,
        ) {
            self.reject();
            return Err(e);
        }
        if let Some(guard) = &mut self.guard {
            let n = self.limits.n_joints.min(MAX_JOINTS);
            for q in plan.waypoints() {
                if let Err(blocked) = guard.check(&q[..n]) {
                    self.blocked = Some(blocked);
                    self.reject();
                    return Err(PlanError::Collision);
                }
            }
        }
        self.plan = Some(*plan);
        self.mode = Mode::Running;
        Ok(())
    }

    /// Count a plan that couldn't even be read (corrupt buffer).
    pub fn reject(&mut self) {
        self.rejected = self.rejected.saturating_add(1);
    }

    /// This cycle's target. Past the plan's end, holds its last waypoint (the watchdog: a policy
    /// that stops sending plans leaves the robot holding still). Moves toward the plan's target
    /// within the speed limit, unless the guard refuses the next target: then it stays, drops the
    /// plan and holds (`take_blocked` says why).
    pub fn step(&mut self, now_ns: u64) -> Joints {
        if self.mode == Mode::Running
            && let Some(plan) = &self.plan
        {
            self.command_goal = plan.sample(now_ns);
            if now_ns >= plan.end_ns() {
                self.mode = Mode::Hold;
            }
        }
        let dt_s = self
            .last_step_ns
            .map_or(0.0, |t| now_ns.saturating_sub(t) as f32 * 1e-9);
        self.last_step_ns = Some(now_ns);
        let max_step = self.safety.max_speed * dt_s;
        let mut next = self.command_position;
        for (t, g) in next.iter_mut().zip(&self.command_goal) {
            if max_step.is_finite() {
                *t += (g - *t).clamp(-max_step, max_step);
            } else {
                *t = *g;
            }
        }
        let moving = next != self.command_position;
        if moving
            && matches!(self.mode, Mode::Hold | Mode::Running)
            && let Some(guard) = &mut self.guard
        {
            let n = self.limits.n_joints.min(MAX_JOINTS);
            if let Err(blocked) = guard.check(&next[..n]) {
                self.blocked = Some(blocked);
                self.reject();
                self.plan = None;
                self.mode = Mode::Hold;
                self.command_goal = self.command_position;
                return self.command_position;
            }
        }
        self.command_position = next;
        self.command_position
    }

    /// Sample the expected state on the measurement clock. A position-only plan tracks
    /// the applied (slew-limited) command, including while catching up at the end.
    pub fn reference_at(&self, now_ns: u64) -> Joints {
        self.plan
            .as_ref()
            .and_then(|p| p.sample_reference(now_ns))
            .unwrap_or(self.command_position)
    }

    /// Latch Fault: hold the current target and ignore plans and commands until restart.
    pub fn fault(&mut self) {
        let hold = self.reference_at(self.last_step_ns.unwrap_or(0));
        self.hold_at(&hold);
        self.mode = Mode::Fault;
        self.plan = None;
        self.hold_check = None;
    }

    pub fn mode(&self) -> Mode {
        self.mode
    }

    /// Whether the joints should be commanded this cycle: after `enable`, until `stop`. A fault
    /// keeps holding if it came while enabled; one while disabled never starts commanding.
    pub fn commanding(&self) -> bool {
        self.enabled
    }

    pub fn plan_seq(&self) -> u64 {
        self.plan.map_or(0, |p| p.seq)
    }

    pub fn rejected(&self) -> u32 {
        self.rejected
    }

    /// The robot's joint count.
    pub fn n_joints(&self) -> usize {
        self.limits.n_joints
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bytemuck::Zeroable;
    use rt_core::msgs::MAX_JOINTS;

    const MS: u64 = 1_000_000;
    const ZERO: Joints = [0.0; MAX_JOINTS];
    /// Any robot: 4 joints here.
    const NJ: usize = 4;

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

    fn plan(seq: u64, t0_ns: u64, to: f32) -> Plan {
        let mut p = Plan::zeroed();
        (p.seq, p.t0_ns, p.obs_stamp_ns, p.dt_ns, p.n) = (seq, t0_ns, t0_ns, (10 * MS) as u32, 2);
        p.n_joints = NJ as u32;
        p.q[1] = joints(to);
        p
    }

    fn enabled() -> Controller {
        let mut c = Controller::new(limits(), Safety::NONE, ZERO);
        c.command(ModeCommand::Enable, &ZERO, 0).unwrap();
        c
    }

    #[test]
    fn feedforward_lead_is_independent_of_tracking_and_command_slew() {
        let mut c = Controller::new(
            limits(),
            Safety {
                max_speed: 1.0,
                max_tracking_error: 0.1,
                tracking_error_ns: 100 * MS,
                ..Safety::NONE
            },
            ZERO,
        );
        c.command(ModeCommand::Enable, &ZERO, 0).unwrap();
        c.step(0);
        let mut p = plan(1, 0, 0.5);
        p.has_reference = 1;
        p.q_ref[1] = joints(0.2);
        c.offer(&p, 0).unwrap();
        c.step(100 * MS);
        assert_eq!(c.reference_at(100 * MS), joints(0.2));
        assert!((c.step(500 * MS)[0] - 0.5).abs() < 1e-6);
        for now in [500, 700] {
            assert_eq!(c.supervise(&joints(0.2), now * MS), None);
        }
        assert_eq!(c.supervise(&ZERO, 800 * MS), None);
        assert!(matches!(
            c.supervise(&ZERO, 900 * MS),
            Some(Trip::Tracking { .. })
        ));
        assert_eq!(c.reference_at(900 * MS), ZERO);
        assert_eq!(c.step(901 * MS), ZERO);
    }

    #[test]
    fn starts_disabled_and_refuses_plans() {
        let mut c = Controller::new(limits(), Safety::NONE, ZERO);
        assert_eq!(c.mode(), Mode::Disabled);
        assert_eq!(
            c.offer(&plan(1, 100 * MS, 0.2), 100 * MS),
            Err(PlanError::NotEnabled)
        );
        assert_eq!(
            c.command(ModeCommand::Hold, &ZERO, 0),
            Err("disabled; enable first")
        );
        assert_eq!(c.rejected(), 1);
    }

    #[test]
    fn enable_holds_the_measured_pose() {
        let mut c = Controller::new(limits(), Safety::NONE, ZERO);
        c.command(ModeCommand::Enable, &joints(0.1), 0).unwrap();
        assert_eq!((c.mode(), c.step(0)), (Mode::Hold, joints(0.1)));
    }

    #[test]
    fn disabled_commanded_follows_measured_and_holding_does_not() {
        let mut c = Controller::new(limits(), Safety::NONE, ZERO);
        c.observe(&joints(0.2));
        assert_eq!(c.step(0), joints(0.2));
        c.command(ModeCommand::Enable, &joints(0.2), 0).unwrap();
        c.observe(&joints(0.5)); // pushed away while holding: the target stays
        assert_eq!(c.step(0), joints(0.2));
    }

    #[test]
    fn commands_only_once_enabled_even_through_a_fault() {
        let mut c = Controller::new(limits(), Safety::NONE, ZERO);
        c.fault();
        assert!(
            !c.commanding(),
            "a fault while disabled doesn't start commanding"
        );
        let mut c = enabled();
        assert!(c.commanding());
        c.fault();
        assert!(c.commanding(), "holds through a fault");
        let mut c = enabled();
        c.command(ModeCommand::Stop, &ZERO, 0).unwrap();
        assert!(!c.commanding());
    }

    #[test]
    fn observe_only_refuses_enable() {
        let mut c = Controller::new(limits(), Safety::NONE, ZERO).observe_only("read-only");
        assert_eq!(c.command(ModeCommand::Enable, &ZERO, 0), Err("read-only"));
        assert_eq!(c.mode(), Mode::Disabled);
    }

    #[test]
    fn follows_then_holds() {
        let mut c = enabled();
        c.offer(&plan(1, 100 * MS, 0.2), 100 * MS).unwrap();
        assert_eq!(c.mode(), Mode::Running);
        assert!((c.step(105 * MS)[0] - 0.1).abs() < 1e-6);
        assert_eq!(c.step(120 * MS), joints(0.2));
        assert_eq!(c.mode(), Mode::Hold);
        assert_eq!(c.step(500 * MS), joints(0.2));
    }

    #[test]
    fn hold_and_stop_drop_the_plan() {
        let mut c = enabled();
        c.offer(&plan(1, 100 * MS, 0.2), 100 * MS).unwrap();
        c.step(105 * MS);
        c.command(ModeCommand::Hold, &ZERO, 0).unwrap();
        let held = c.step(110 * MS);
        assert_eq!((c.mode(), c.step(200 * MS)), (Mode::Hold, held));
        c.command(ModeCommand::Stop, &ZERO, 0).unwrap();
        assert_eq!(c.mode(), Mode::Disabled);
    }

    #[test]
    fn rejects_bad_plans_and_keeps_old_one() {
        let mut c = enabled();
        c.offer(&plan(1, 100 * MS, 0.2), 100 * MS).unwrap();
        let mut bad = plan(2, 100 * MS, 0.2);
        bad.q[0] = joints(2.0); // jump
        assert_eq!(c.offer(&bad, 101 * MS), Err(PlanError::Jump));
        assert_eq!((c.plan_seq(), c.rejected()), (1, 1));
    }

    #[test]
    fn fault_latches() {
        let mut c = enabled();
        c.fault();
        c.offer(&plan(1, 100 * MS, 0.2), 100 * MS).unwrap();
        assert_eq!(c.mode(), Mode::Fault);
        assert_eq!(c.step(105 * MS), ZERO);
        assert!(c.command(ModeCommand::Enable, &ZERO, 0).is_err());
        assert!(c.commanding());
        for _ in 0..2 {
            c.command(ModeCommand::Stop, &ZERO, 0).unwrap();
            assert!(!c.commanding());
            assert_eq!(c.mode(), Mode::Fault);
            assert!(c.command(ModeCommand::Enable, &ZERO, 0).is_err());
        }
    }

    fn safe(safety: Safety) -> Controller {
        let mut c = Controller::new(limits(), safety, ZERO);
        c.command(ModeCommand::Enable, &ZERO, 0).unwrap();
        c
    }

    #[test]
    fn speed_limit_bounds_the_commanded_target() {
        let mut c = safe(Safety {
            max_speed: 1.0,
            ..Safety::NONE
        });
        c.step(0);
        c.offer(&plan(1, 0, 0.4), 0).unwrap();
        // The plan reaches 0.4 at 10 ms; at 1 rad/s the target is 0.01 there, 0.1 at 100 ms.
        assert!((c.step(10 * MS)[0] - 0.01).abs() < 1e-6);
        assert!((c.step(100 * MS)[0] - 0.1).abs() < 1e-6);
        assert_eq!(c.mode(), Mode::Hold, "the plan ended");
        // Holding keeps moving to the plan's last waypoint, still within the limit.
        assert!((c.step(200 * MS)[0] - 0.2).abs() < 1e-6);
        assert!((c.step(1000 * MS)[0] - 0.4).abs() < 1e-6);
        // `hold` stops where the target is now.
        c.offer(&plan(2, 1000 * MS, 0.0), 1000 * MS).unwrap();
        let at = c.step(1100 * MS)[0];
        c.command(ModeCommand::Hold, &ZERO, 0).unwrap();
        assert_eq!(c.step(2000 * MS)[0], at);
    }

    const CHECK: Safety = Safety {
        hold_check_ns: 400 * MS,
        hold_check_drift: 0.05,
        ..Safety::NONE
    };

    #[test]
    fn hold_check_refuses_plans_then_passes() {
        let mut c = safe(CHECK);
        assert_eq!(c.offer(&plan(1, 0, 0.1), 0), Err(PlanError::Settling));
        assert_eq!(
            c.supervise(&joints(0.02), 100 * MS),
            None,
            "small drift is fine"
        );
        assert_eq!(c.supervise(&ZERO, 400 * MS), None);
        c.offer(&plan(2, 400 * MS, 0.1), 400 * MS).unwrap();
        assert_eq!(c.mode(), Mode::Running);
        // After the check, drift is the tracking check's business.
        assert_eq!(c.supervise(&joints(0.2), 500 * MS), None);
    }

    #[test]
    fn hold_check_drift_turns_torque_off() {
        let mut c = safe(CHECK);
        let mut drifted = ZERO;
        drifted[2] = -0.1;
        assert_eq!(
            c.supervise(&drifted, 100 * MS),
            Some(Trip::HoldCheck {
                joint: 2,
                drift: 0.1
            })
        );
        assert_eq!(c.mode(), Mode::Fault);
        assert!(!c.commanding(), "torque off");
    }

    #[test]
    fn tracking_error_holds_where_it_is_then_lets_go() {
        let mut c = safe(Safety {
            max_tracking_error: 0.25,
            tracking_error_ns: 300 * MS,
            ..Safety::NONE
        });
        c.offer(&plan(1, 0, 0.5), 0).unwrap();
        assert_eq!(c.step(20 * MS), joints(0.5));
        let stuck = joints(0.1);
        assert_eq!(c.supervise(&stuck, 20 * MS), None);
        assert_eq!(
            c.supervise(&joints(0.4), 100 * MS),
            None,
            "caught up: reset"
        );
        assert_eq!(c.supervise(&stuck, 200 * MS), None);
        let trip = c.supervise(&stuck, 500 * MS);
        assert!(
            matches!(trip, Some(Trip::Tracking { joint: 0, .. })),
            "{trip:?}"
        );
        assert_eq!(
            (c.mode(), c.step(510 * MS)),
            (Mode::Fault, stuck),
            "holds where it is"
        );
        assert!(c.commanding());
        // Still not following its target: torque off.
        let pushed = joints(0.5);
        assert_eq!(c.supervise(&pushed, 600 * MS), None);
        let trip = c.supervise(&pushed, 900 * MS);
        assert!(matches!(trip, Some(Trip::TrackingLost { .. })), "{trip:?}");
        assert!(!c.commanding());
        assert_eq!(c.supervise(&pushed, 2000 * MS), None, "once");
    }

    #[test]
    fn no_checks_while_disabled() {
        let mut c = Controller::new(limits(), CHECK, ZERO);
        assert_eq!(c.supervise(&joints(1.0), 0), None);
        c.command(ModeCommand::Enable, &ZERO, 0).unwrap();
        c.command(ModeCommand::Stop, &ZERO, 0).unwrap();
        assert_eq!(c.supervise(&joints(1.0), 0), None);
    }

    /// A tip on two sliders (joints 0 and 1: x and y) beside a ball on the base: the tip's ball is
    /// at (0.1 + q0, q1, 0), both radius 0.01, so they're 0.08 + q0 apart when q1 = 0.
    fn guard(margin: f64, tolerance: f64) -> Guard {
        let dir = std::env::temp_dir().join(format!(
            "robotd-guard-{}-{}",
            std::process::id(),
            std::thread::current()
                .name()
                .unwrap_or("t")
                .replace("::", "-")
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let slider = |name: &str, parent: &str, child: &str, xyz: &str, axis: &str| {
            format!(
                "<joint name=\"{name}\" type=\"prismatic\"><parent link=\"{parent}\"/>\
                 <child link=\"{child}\"/><origin xyz=\"{xyz}\"/><axis xyz=\"{axis}\"/>\
                 <limit lower=\"-1\" upper=\"1\" effort=\"1\" velocity=\"1\"/></joint>"
            )
        };
        let urdf = format!(
            "<robot name=\"r\"><link name=\"base\"/><link name=\"carriage\"/><link name=\"tip\"/>{}{}</robot>",
            slider("a", "base", "carriage", "0.1 0 0", "1 0 0"),
            slider("b", "carriage", "tip", "0 0 0", "0 1 0"),
        );
        std::fs::write(dir.join("r.urdf"), urdf).unwrap();
        let shapes = "[[base.spheres]]\ncenter = [0, 0, 0]\nradius = 0.01\n\
                      [[tip.spheres]]\ncenter = [0, 0, 0]\nradius = 0.01\n";
        std::fs::write(dir.join("shapes.toml"), shapes).unwrap();
        let joints: Vec<String> = ["a", "b", "c", "d"].iter().map(|j| j.to_string()).collect();
        let model =
            rt_collision::Model::load(&dir.join("r.urdf"), &dir.join("shapes.toml"), &joints, None)
                .unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
        Guard::new(model, margin, tolerance)
    }

    fn guarded(at: Joints, tolerance: f64) -> Controller {
        let mut c =
            Controller::new(limits(), Safety::NONE, ZERO).with_guard(guard(0.005, tolerance));
        c.command(ModeCommand::Enable, &at, 0).unwrap();
        c
    }

    fn pose(a: f32, b: f32) -> Joints {
        let mut q = ZERO;
        q[0] = a;
        q[1] = b;
        q
    }

    fn plan_through(seq: u64, t0_ns: u64, points: &[Joints]) -> Plan {
        let mut p = plan(seq, t0_ns, 0.0);
        p.n = points.len() as u32;
        p.q[..points.len()].copy_from_slice(points);
        p
    }

    #[test]
    fn refuses_plans_that_bring_links_too_close() {
        let mut c = guarded(ZERO, 0.0);
        let into = plan_through(1, 0, &[ZERO, pose(-0.1, 0.0)]);
        assert_eq!(c.offer(&into, 0), Err(PlanError::Collision));
        let blocked = c.take_blocked().unwrap();
        assert!((blocked.distance - -0.02).abs() < 1e-6, "{blocked:?}");
        assert_eq!((c.mode(), c.rejected()), (Mode::Hold, 1));
        // Within the margin is too close as well; outside it is fine.
        assert!(
            c.offer(&plan_through(2, 0, &[ZERO, pose(-0.077, 0.0)]), 0)
                .is_err()
        );
        assert!(c.take_blocked().is_some());
        c.offer(&plan_through(3, 0, &[ZERO, pose(-0.07, 0.0)]), 0)
            .unwrap();
        assert_eq!(c.take_blocked(), None);
    }

    #[test]
    fn stops_short_of_a_collision_between_waypoints() {
        // Both waypoints clear the ball; the straight line between them passes through it.
        let mut c = guarded(ZERO, 0.0);
        let past = plan_through(1, 0, &[pose(-0.1, 0.05), pose(-0.1, -0.05)]);
        c.offer(&past, 0).unwrap();
        assert_eq!(c.step(0), pose(-0.1, 0.05));
        let at = c.step(2 * MS);
        assert!(at[1] > 0.0, "{at:?}");
        let held = c.step(5 * MS); // the middle: blocked
        assert_eq!(held, at);
        assert!(c.take_blocked().is_some());
        assert_eq!(c.mode(), Mode::Hold);
        assert_eq!(c.step(20 * MS), at, "holds there; the plan is dropped");
    }

    #[test]
    fn contact_at_enable_may_stay_but_not_deepen() {
        // Enabled overlapping by 1 cm: holding and backing out are fine; deeper isn't.
        let start = pose(-0.09, 0.0);
        let mut c = guarded(start, 0.001);
        c.step(0);
        c.offer(&plan_through(1, 0, &[start, pose(-0.0905, 0.0)]), 0)
            .unwrap();
        assert_eq!(
            c.offer(&plan_through(2, 0, &[start, pose(-0.095, 0.0)]), 0),
            Err(PlanError::Collision)
        );
        c.offer(&plan_through(3, 0, &[start, pose(0.0, 0.0)]), 0)
            .unwrap();
        assert_eq!(c.step(10 * MS), ZERO);
        c.offer(&plan_through(4, 10 * MS, &[ZERO, start]), 10 * MS)
            .unwrap();
        assert_eq!(c.step(20 * MS), start, "back to where it started");
    }
}
