# Lessons learned

Things we learned the hard way. Newest first. Each: what happened, why, and what to do about it.

## 2026-12-01: rate limits after the policy turn a position policy into an integrator (sim-to-real)

**What happened.** The first SO-101 run of `so101_pose_ppo` (PPO, 50 Hz position targets, trained in MuJoCo)
oscillated about ±10° at ~1.2 Hz on shoulder_lift, wrist_flex and wrist_roll and never settled; the same run in
the sim preview converged. In an earlier run wrist_roll lagged its command by 15.5° and tripped robotd's
tracking-error fault.

**What the recording showed** (robotd state at 100 Hz: q_cmd, q_meas, qd_meas):
- The servos tracked their commands on average (command − measured mean < 1°) but lagged up to ~16° in
  each swing. No steady offset; joints the deadband held sat within 0.5° of goal.
- The commands themselves swung as widely as the arm, moving at the 1 rad/s speed cap 65% of the time, plus
  ~15 small reversals per second (the policy's chatter).

**Why.** The policy learned to aim its targets past the goal (bang-bang-like; ±15° step-to-step chatter even
in sim), which works when targets are applied directly. On the robot the targets are clipped every step: the
deploy runner keeps them within `--max-step` of q_cmd and robotd caps commanded speed at 1 rad/s (the servos also
cap speed and acceleration). With the target almost always beyond the clip, the command just slews at a fixed
rate toward the policy's side of the goal: an integrator of sign(target − command). An integrator plus loop lag
(the servo trailing the command, accel-capped at 50 ≈ 7.7 rad/s²; the policy reversing only after the measured
arm passes the goal) is a limit cycle: amplitude ≈ slew rate × lag, period ≈ 4 × amplitude / slew rate
(±10° at 57°/s ≈ 0.7–0.9 s).

**What to do.**
- Anything between the policy and the actuators on the robot (rate limits, step limits, servo speed and
  acceleration caps, latency) must be in the sim during training, or the policy learns a strategy that only works
  without them. Model the deploy chain in the sim, not just the actuator.
- Check a policy's step-to-step target change in sim before hardware: large chatter means it relies on targets
  being applied exactly.
- Record q_cmd and q_meas for every hardware run: "does the command oscillate, or only the measurement?"
  separates policy/loop problems from servo problems in one look.
