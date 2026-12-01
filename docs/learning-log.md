# Learning log

What we learned the hard way, newest first. One entry per lesson: what we found, the evidence, and what
it changes. Say how sure we are; mark a belief as one until it's tested.

## 2026-11-30: SO-101 calibration and first motion

### Matching real joint zeros to the sim needs an external measurement

Our end stops alone couldn't place each joint's zero where the sim's is. A real range wider than the CAD
range tells you the end stops differ, but not how the difference splits between the two ends.

- Evidence: elbow_flex measured 195.0 deg end to end, 7.7 deg wider than the CAD's 187.3. Phone
  inclinometer readings along the arm (upper arm, forearm, wrist, each against gravity) showed the
  midpoint assumption put its zero 3.9 deg off. Corrected, the real upper stop lands exactly on the CAD's
  +90.4 and all 7.7 deg of extra width is at the lower end. wrist_flex was off 1.6 deg; shoulder_lift 0.1.
- The CAD gives the end stops in sim coordinates (`elbows_sim/scripts/hard_stop_sweep.py`), but check
  each contact: shoulder_pan's real range is 24.6 deg wider than the CAD contact, so its real stop is some
  other part (we use the measured stops there), and elbow_flex's folding stop only appears when the sweep
  is limited to the parent link (`--parent-only`), since the folding forearm hits the shoulder first.
- So: `so101-calibrate --align` sets each zero from the CAD stops, then `--correct joint=deg` applies
  inclinometer measurements on top. Renders of every stop are in `elbows_sim/.../so101/cad/`.

### Backlash and compliance limit how accurate the joint zeros can be

There is noticeable play in the joints: printed horns and brackets flex, and the servos' gear backlash is
not seen by their output-shaft encoders. A joint's reading can shift by a degree or more with load
direction, which is as large as the corrections above.

- Consequence: inclinometer corrections are only good to about the play (one pose, one load direction).
  Policies should expect joint-level errors of this size: model it as joint noise in the sim (domain
  randomisation) rather than chasing finer calibration.

### The servos may need a power cycle after their homing offsets change (belief, not isolated)

After calibrating with `--write-servos` (homing offsets and position limits written while powered), the
first `so101-move` run swung shoulder_pan and wrist_flex about 60 deg. Bench tests showed the servos
ignoring goals written with torque on and driving toward stale internal targets instead; a power cycle
cleared it.

- Evidence: before the power cycle, any goal written with torque on (any value, sync or plain write, any
  speed or acceleration setting, position limits opened or not) drove shoulder_pan the same way at the
  speed cap. Across all six joints, each drifted toward where the failed run's abort had last held it. A
  goal written before torque-on held. After the power cycle, the same tests held, and a +300 tick goal
  moved the joint +26 deg as commanded.
- Not yet isolated: whether changing the homing offset causes it, or something in the failed run (its
  abort). Reproduce by writing a homing offset and testing hold before power-cycling.
- Now: `so101-calibrate --write-servos` asks for a power cycle, and `so101-move` runs a 0.4 s hold check
  (goals streamed at the present position; refuse if any joint drifts over 3 deg) before every run.
- Any driver that commands these servos needs the same guard. `elbows_rt`'s Feetech driver is read-only
  (torque off) as of this entry; when it starts commanding, it should write goal = present before torque
  on, run the hold check at enable (fault and torque off on drift), and latch a fault when a joint lags
  its command by more than ~15 deg for ~0.3 s.
