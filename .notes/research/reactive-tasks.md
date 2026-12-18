# Reactive task roadmap

Which reactive manipulation and whole-body tasks to build, in what order, and what each one tests. The aim
([overview](overview.md), [System 1](system-1.md)) is a generally reactive policy trained mostly by RL in
simulation. Each task should exercise a capability that the others don't. Discussed 2026-12-18; task picks are
Nick's.

## Task families

Grouped by what the task asks of the controller. Tasks marked "picked" are the ones Nick chose to build.

| Family | What it needs | Tasks |
|---|---|---|
| 1. Arresting momentum | Prediction and interception, often absorbing an impact | Stop a rolling object (`so101_catch_roll`, built). Catch a falling pole: longer poles fall more slowly and are easier (picked, next). Catch falling objects of various shapes (picked). Catch a bouncing object (picked). Block something moving toward the arm, or thrown at it (picked). Catch something thrown (picked). Rescue a tipping object (catch a toppling glass and set it upright). Absorb an impact without a rebound (heavy or fragile catches). |
| 2. Sustained stabilisation | Continuous feedback against an unstable or underdamped system | **Carry a coffee in a porcelain cup on a saucer** (picked, see below). Balance a pole or a stack on the gripper. Ball on a plate. Damp a swinging pendulum or hanging bag. Keep a tray level while things slide on it. |
| 3. Holding on under disturbance | Grasp and contact maintenance | Keep a held object steady while it is bumped, tugged or loaded. Detect slip and regrasp before a drop. Keep a set force on a moving surface (wiping, pressing). |
| 4. Tracking moving targets | Prediction while acting | **Pick from or place onto a moving target, or pour into one** (picked). Push an object to a goal under disturbance. |
| 5. Impulsive actions | Timing of strikes and releases | **Timed strikes** (picked): batting, paddle juggling. Throwing with release timing. Toss and re-catch to reorient. |
| 6. Avoiding and protecting | Fast refusal and compliance | Dodge a moving obstacle or a person's arm. Recover from an unexpected collision. Yield or withdraw on contact. |
| 7. Interacting with people | Timing set by another agent | Take a handover when offered. Release when pulled. Follow a guiding hand. |
| 8. Whole-body | Families 2, 3 and 6 on the robot's own body | Push recovery (ankle, hip, stepping). Break a fall with the arms. Brace for a heavy catch or a pushed door. Land compliantly. Recover a slipping foot. Manipulate while walking or being bumped. Get back up. |

Families 2 and 3 run all the time rather than as one-off events, which makes them arguably the most fundamental.
Together the families list what a general reactive policy needs: prediction (intercepts), sustained feedback
(balance), compliance (impact and contact), timing (strikes and releases) and refusal (avoiding, yielding).

## Feasibility on the SO-101

The arm's measured servo response is slow: an underdamped second-order response of about 1 Hz (6.7 rad/s natural
frequency, damping 0.43; `actuators_robotd.toml`). That favours the slower tasks: catching long poles, rescuing a
tipping glass, damping a pendulum, ball on a plate, slip recovery, handovers, carrying. Bouncing balls, throws and
batting will mostly be out of reach on this hardware, but are still useful in simulation for a general policy.

From catch-roll: rolls that reach the edge in under ~1 s, or that head sideways or back past the base, are mostly
beyond the arm's speed even for a privileged scripted block (`rl-policies.md`, follow-ups). Expect a similar
speed ceiling for the falling pole and thrown objects; measure it per task before training (fall time against
length, a scripted feasibility check).

Rig limits (2026-12-18): commanded speed 4.0 rad/s, Torque_Limit 800 (80% of the STS3215's ~2.94 N*m stall torque).
The fitted response above was measured at the old 3.0 rad/s and 600; re-fit it later.

## Next: catching a falling pole (`so101_catch_pole`, proposed)

- A thin cylinder stands on its end within reach, starting slightly tilted with a small tip rate in a random
  direction, on high enough friction to pivot about its foot rather than slide.
- A rod tipping from a small tilt takes about sqrt(2L / 3g) times a log factor to fall: roughly 0.45-0.65 s for
  30-60 cm poles. Randomise length (about 25-60 cm, set from a feasibility check), radius, mass, position,
  direction, initial tilt and rate, plus the rig randomisation.
- Success: at the end, the pole has not hit the table (its top above about half its length) and pole and arm are
  still (catch-roll v8's stillness objective). Pinning, holding and propping all count. Reward the top's height while
  still; penalise landing and non-object contact; shape the approach toward the pole's upper half on its falling side.
- Same observation layout as catch-roll (object pose, velocities, size, mass), so one policy could later do both.

## Carrying a coffee (family 2)

Nick's target is the full problem: porcelain cup on a saucer with coffee. Simulation:
- Cup as a free body on the saucer (porcelain on porcelain), so it can slide and rattle.
- Coffee as an equivalent mechanical sloshing model: a pendulum inside the cup tuned to the liquid's first sloshing
  mode (from the cup's radius and fill depth). A spill is the surface at the wall rising above the rim.
- Reactive part: carry to a goal that changes mid-episode while random pushes hit the arm; accelerate and brake
  without sloshing, damp slosh that starts, keep the cup on the saucer. Success: at the goal with cup, coffee and arm
  settled.
- Open: how the gripper holds the saucer (pinch the rim with the soft-fin jaws, or a printed tab or tray).

Payload, from the simulated arm's gravity torques (arm 632 g in the model). The shoulder lift is the limiting joint;
fully outstretched (tip 41 cm from its axis) the arm alone needs 0.86 N*m. Maximum total payload at the gripper,
worst pose within each reach, tip 5-25 cm above the table:

| Reach from shoulder axis | Torque_Limit 800: 67% / 50% static load | 600: 67% / 50% | 1000: 67% / 50% |
|---|---|---|---|
| <= 15 cm | 740 g / 460 g | 470 g / 260 g | 1,020 g / 670 g |
| <= 20 cm | 500 g / 290 g | 290 g / 140 g | 700 g / 440 g |
| <= 25 cm | 340 g / 175 g | 180 g / 55 g | 500 g / 300 g |
| <= 30 cm | 270 g / 130 g | 130 g / 30 g | 400 g / 230 g |

How to read it: if holding the load uses a fraction f of the available torque, the spare torque could accelerate the
load upward at roughly (1 - f) / f times g: 1 g at 50%, 0.5 g at 67%. This is a rule of thumb: it treats all mass
as at one radius (rotation really depends on sum m r^2), ignores the servo's torque falling with speed, and the
thermal margin is a judgement, not measured. A cup held by the saucer's rim sits ~6-7 cm beyond the gripper: read
one row further out. A light espresso set (cup and saucer ~70-80 g each, 30-50 ml) totals ~170-210 g; a full cup
~400-450 g, feasible only close to the body.

Why not Torque_Limit 1000 (Nick): risk of stripping the gearboxes. Other trade-offs of a higher limit: harder
impacts when a policy errs (catching tasks hit things on purpose), more heat and overload cutouts, supply sag,
gear wear, and the fitted servo response would need re-fitting.

## Other picks, not yet designed

- Picking, placing or pouring into a moving target (family 4).
- Timed strikes (family 5).
- Falling objects of various shapes; bouncing objects; blocking or catching thrown objects (family 1).
