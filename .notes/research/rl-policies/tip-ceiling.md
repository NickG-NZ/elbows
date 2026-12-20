# Tip ceiling: is the SO-101's hardware the limit? (2026-12-19)

## Faster servos (2026-12-19)

Is it the SO-101's servo speed or its configuration space (reach, joint layout, 5 DoF) that stops it catching tipping
objects? The same tip starts at three actuator levels: a scripted privileged expert and tip-only RL at each. Code:
`elbows_learn/scripts/so101_reactive/ceiling/` (`levels.py`, the actuator files, `check_actuators.py`,
`modal_tip.py` with `rl/`), and `tip_expert.py --level`. Results and logs: `runs/reactive/tip_ceiling/` (local).

**Actuator levels** (all joints, gripper included; `elbows_sim.core.actuators.PositionServo`):

| | stock (`actuators_robotd.toml`) | fast3 (`actuators_fast3.toml`) | ideal (`actuators_ideal.toml`) |
|---|---|---|---|
| setpoint speed limit | 4.0 rad/s | 12.0 rad/s | none |
| response stage (ω rad/s, ζ) | fitted: 6.73/0.43 shared; per joint 6.65/0.40, 8.28/0.80, 6.78/0.43, 6.69/0.41, 9.74/0.65 | each ω x3 (20.19, 19.95, 24.84, 20.34, 20.07, 29.22), same ζ | none |
| stall torque, torque_limit | 2.942 N m, 0.8 (2.35 N m) | 8.826 N m, 0.8 (7.06 N m) | 23.54 N m, 1.0 (10x stock's 2.35) |
| no-load speed (saturated joint tops out at torque_limit x it) | 4.717 rad/s (3.8) | 14.151 rad/s (11.3) | 20.0 rad/s (20) |
| kp, kv | 17.8, 0 | 160.2 (x9), 1.248 | 500, 6.0 |
| armature, frictionloss, damping | 0.028, 0.052, 0 | same | same |

fast3's kv keeps the stock loop's damping ratio (total damping x3 at bandwidth x3; back-EMF damping stall/no-load is
unchanged at 0.624). ideal also needs the URDF's joint effort limit (10 N m, which MuJoCo turns into a joint force
cap) raised to 100: `levels.urdf_for` writes a copy; and it has no response stage, so the rig randomisation's
`servo_response_scale` is 0 for it. Checked on CPU at the 5 ms timestep (`check_actuators.py`): a 0.3 rad step
reaches 90% in 0.36 / 0.12 / 0.04 s, a 1 rad step peaks at 3.6 / 10.3 / 17.9 rad/s, overshoot 20-25% / 22-25% /
<= 2%; 64 worlds x 10 s of random targets every 0.2 s stay finite (peak joint speeds 4-5 / 14-24 / 22-29 rad/s).

**Scripted expert** (`tip_expert.py --level`, 384 starts, seed 7, `so101_reactive_ppo_v3`'s settings, task v2 so no
falls straight away; all 123 strategies, `plan`'s intercepts now also at 10 and 15 deg). Its servo model gets each
level's speed limit and response (none for ideal); arrival bias 0.08 / 0.04 / 0.02 s, from quick trials.
**Tip-only RL**: the critic lane's best train.py (12f34e2f: asymmetric critic, actor auxiliary state loss,
512-512-256) on the frozen task's settings with only the tip scenario, 80 min on one L4, 2 seeds, evaluated on 4,096
fresh tip starts (eval.py's seed; 1,381 toward, 2,695 sideways, 20 away). Three variants per level: as is; initial
action std 0.09 (log -2.4, with 512 solver rows: fast arms overflowed 256 on Warp); the actor's output bias at the
ready pose's action (`--ready-bias`, std as is); for ideal also ready with std 0.09 and 0.018. The best per level is shown, success / fell (%):

| Level | Held arm | Expert: best single | Expert: any of 123 | RL tip-only (best variant) | RL: other variants |
|---|---|---|---|---|---|
| stock | 4.9 (RL eval 5.5 / 94.3) | 12.8 (paddle 50 deg 0.8 h, cradle) | 34.6 | **31.4 / 67.8** (as is; seeds 31.4, 31.4) | ready 28.3, std 0.09 18.1 |
| fast3 | 5.7 | 29.9 (`plan`/cradle) | 58.6 | **34.8 / 60.7** (ready; 38.4, 31.1) | as is 26.8, std 0.09 33.2 |
| ideal | 6.0 | 32.0 (`plan`/cradle) | 69.8 | 8.1 / 91.1 (ready + std 0.018; 9.0, 7.3): not learnt, see below | as is 0.0, std 0.09 0.3, ready 0.0, ready + std 0.09 6.5 |

| Breakdown (% caught) | stock: expert best / any / RL | fast3: expert best / any / RL | ideal: expert best / any |
|---|---|---|---|
| falls toward the base | 17 / 51 / 44 | 51 / 82 / 55 | 55 / 90 |
| falls sideways | 11 / 27 / 25 | 20 / 47 / 25 | 21 / 60 |
| 12-24 cm tall | 7 / 25 / 9 | 18 / 48 / 22 | 17 / 65 |
| 24-36 cm | 13 / 32 / 31 | 30 / 57 / 36 | 31 / 67 |
| 36-48 cm | 21 / 38 / 42 | 24 / 58 / 42 | 30 / 73 |
| 48-61 cm | 11 / 44 / 43 | 46 / 70 / 38 | 49 / 73 |

- **Speed is the binding limit at stock, up to about 3x.** 3x servos more than double the expert's best single
  strategy (12.8% to 29.9%) and lift its any-of ceiling from 35% to 59%. At stock, 46% of starts have no intercept
  that the servo model reaches in time; at 3x 2%, at ideal none.
- **Past 3x it is configuration space.** ideal adds only 2 points to the best single strategy (32.0%) and 11 to the
  any-of ceiling (70%), with 7x the speed, ~10x the torque and a near-perfect loop. What is left (below).
- **Sideways falls are the configuration-limited ones.** Toward the base, the expert at ideal catches 90% with some
  strategy (55% with one); sideways 60% (21%). Tip-only RL catches 25% of sideways falls at both stock and fast3,
  while its toward catches rise from 44% to 55%.
- **The stock arm allows much more than the multi-task policy gets.** Tip-only RL at stock reaches 31% (both seeds),
  near the expert's any-of ceiling (35%) and 3x the multi-task best (10.7%, critic lane), still rising slowly at 80
  min. fast3 adds only 3 points to RL in 80 min (35%; 27-38% across variants and seeds); RL does not yet show the
  expert's 2x from speed, and training noise matters more for faster arms (next point).
- **RL could not train the ideal arm** with this setup: 0-9% in six variants, with 0 training success throughout (the
  held arm gets 5%). Two causes, both measured. (1) The action is an absolute target with 0 at each joint's
  mid-range, 1.4 rad from the ready wrist: an untrained policy swings an ideal arm through the object on the first
  step (touched 97%; `--ready-bias` fixes this: the initial policy then touches as often as a held arm). (2) Gaussian
  action noise drives a stiff arm with no response stage hard: around the ready pose, noise of std 0.018 / 0.09 /
  0.37 moves the joints at a median 0.3 / 0.7 / 1.5 rad/s at stock, 0.9 / 3.7 / 8.6 at fast3 and 4.2 / 12 / 18 at
  ideal, while success and the rest reward need the arm under 0.2 rad/s. So no exploring episode earns the
  objective. An ideal arm needs filtered, correlated or velocity-space exploration, not more of this PPO. Its
  ceiling here is the expert's.

**What still fails at ideal** (expert, 384 starts; `tip_expert.py`'s last section). No start lacks a reachable
intercept (within 1.5 cm and 15 deg of jaw axis, over 120 grips x tilts x heights), and none lacks one in time.
- 30% of starts no strategy catches: 26% where every in-time intercept's straight joint-space path sweeps through
  the falling object (90 of 260 sideways falls, 9 of 124 toward), and 4% that have a clear, in-time intercept but
  still fail. Even at ideal, only 47% of starts have a clear straight path; the arm starts next to the object, and
  a 5-DoF arm with its fingers in its own vertical plane has to swing its wrist across the fall to face it. Paths
  around the object (not tried by the expert; RL could find them) are the open question.
- `plan`/cradle's outcomes: caught 32%, knocked on the way 24%, in the jaws but slipped out 19%, touched but not
  held 13%, missed 5%, late 5%. Of starts with a clear intercept that still fail: knocked 41%, slipped out 29%,
  touched not held 12%, late 12%. Slipping out and not holding are the gripper's geometry: an open gripper props
  the upper part of an object, and the fixed jaw is a short paddle.

Judgement: the stock servos cost about half the catchable tips (expert ceiling 35% to 59-70%), and a 3x faster arm
gets almost all of that. Beyond it, the SO-101's configuration space bounds the task: sideways falls (two thirds
of the starts) stay at ~60% for any strategy and ~21% for one, because the straight path sweeps through the object
and the wrist can't face the jaw gap to a sideways fall. A 6-DoF arm (the YAM test) is the next check of that.
Meanwhile the stock arm is far from exhausted: a tip-only teacher gets 31%, three times the multi-task policy's tip
score. Spend: 24 L4 runs of ~1.5 h, about $30-35.

## YAM (2026-12-19)

The same tip test on a 6-DoF arm, the I2RT YAM, with (a) its real motors and (b) near-ideal actuators, to set beside
the SO-101's levels above. Code: `elbows_learn/scripts/so101_reactive/ceiling/yam/` (`yam_tip/` the robot and task,
`run/` the Modal train and eval, `launch.py`, `analyze.py`, `reachability.py`, `ready_pose.py`,
`check_actuators.py`). Results and logs: `runs/ceiling/yam/` (local).

**Model**: mujoco_menagerie `i2rt_yam/yam.xml` (MIT, I2RT Robotics; derived from I2RT's URDF), with the linear_3507
parallel gripper, stripped to its collision primitives (no meshes, 9 KB) with its own actuators removed and a
`gripper_frame_link` site at its grasp point. Joints 1-3 DM-J4340 (40:1, 27 N m peak, 52 rpm = 5.45 rad/s at 24 V),
joints 4-6 DM-J4310 (10:1, 7 N m, 200 rpm = 20.9 rad/s); links 0.264 and 0.245 m, ~0.25 m from wrist to fingertips,
4 kg; fingers are triangular plates that open 0-7.5 cm along the arm's vertical plane and reach 4.4 cm to one side
of the grasp point. Bodies are gravity-compensated (as I2RT's driver does).

**Matching the scenario**: `YamReactive` is `So101Reactive` with only the robot swapped (and the robot reads its
links from the MJCF): same table, objects, tip starts (base edge 8-14 cm from the ready gripper, never within 45 deg
of falling straight away from the base at the origin), reward, success (axis within 70 deg of vertical, at rest, arm
under 0.2 rad/s), 200-step episodes, rig randomisation (but `servo_response_scale` = 0: no response stage). Ready
pose: the gripper frame at the SO-101's ready gripper position (0.226, 0, 0.125), tilted 26 deg forward of down like
the SO-101's, fingers ~4.5 cm apart. Start noise halved on the three big joints (links twice as long). A held YAM
saves 8.6% (toward 16%, sideways 5%), close to the held SO-101's 5-6%.

**Actuators** (`yam_tip/actuators_*.toml`; DC-motor model with the back-EMF line, no setpoint limit or response
stage in either): real = the DM torque and speed limits, kp 300 / kv 5 (big joints) and 50 / 0.5 (wrist), within the
driver's MIT range (I2RT's own kp 80 would lag ~0.12 s with the back-EMF damping); ideal = the SO-101 ideal's
definition scaled to the YAM: stall 10x each joint's real peak (270 / 70 N m), no-load 20 rad/s, kp 3000 / 500. No
joint force caps (checked). 0.4 rad steps reach 90% in 100-120 ms (real, big joints; wrist 40-80 ms) and 40 ms
(ideal). The real YAM is already in the SO-101 fast3-to-ideal regime: stiff and unfiltered.

**Tip-only RL** (the critic lane's train.py, 12f34e2f, 80 min on one L4, 2 seeds, 4,096 starts: 33% toward, 67%
sideways). As is, it learns nothing on either YAM, for the reasons the SO-101 ideal run found: action 0 targets
mid-range, and white action noise moves a stiff arm far above the 0.2 rad/s that the rest reward needs. Variants
(training only; evaluation unchanged): `nogate` trains without the stillness gate on the rest reward, `ready`
starts the actor's mean at the ready pose, `std 0.03` starts the action noise at exp(-3.5). Success / fell (%):

| YAM | Held arm | as is | nogate | nogate + ready | nogate + ready + std 0.03 |
|---|---|---|---|---|---|
| real | 8.7 / 90.8 | 0.0 / 100 | 0.0 / 97.3 (saved 2.0) | 0.0 / 98.0 | **23.1 / 75.6** (seeds 23.3, 22.9) |
| ideal | 8.6 / 91.1 | 0.0 / 100 | 0.0 / 100 | 0.0 / 100 | 1.6 / 97.5 (0.5, 2.8) |

| Best RL, success % | toward | sideways | 12-24 cm | 24-36 | 36-48 | 48-61 |
|---|---|---|---|---|---|---|
| YAM real (nogate + ready + std 0.03) | 44.6 | 12.4 | 19.4 | 19.0 | 25.9 | 28.2 |
| SO-101 stock (above, as is) | 44 | 25 | 9 | 31 | 42 | 43 |
| SO-101 fast3 (above, ready) | 55 | 25 | 22 | 36 | 42 | 38 |

- **The real YAM's RL teacher reaches 23%, below the SO-101's 31-35%, and its sideways catches are half the
  SO-101's (12% against 25%)**; toward the base it matches stock SO-101 (45%). Training success was still rising at
  80 min (to 6-9% under noise), so this is not its ceiling; the comparison is across different exploration
  settings, chosen per arm to make RL work at all.
- **RL cannot train the ideal YAM** in any of four variants (best 1.6%), as for the ideal SO-101: exploration noise of
  std 0.03 still shakes a 270 N m arm. It says nothing about the ideal YAM's ceiling.
- **Failures** (real, best variant; first contact by the fingers or by another link, from per-episode records): no
  contact 43%, a non-finger link first 25%, fingers first 32% (of failures; 98% of failures fell). Successes are
  often arm-first (50% of arm-first episodes succeed against 13% of finger-first): the YAM props objects on its
  forearm or wrist rather than in its fingers.
- **Reachability** (`reachability.py`, 512 starts, optimistic: rigid-pivot fall prediction, local IK from the ready
  pose with 5 restarts, no path collision): a point 0.5-0.9 up the object's fall-side face at 20-50 deg tilt that the
  gripper reaches facing the object (within 60 deg), clear of the table, exists for only 48% of starts (72% without
  the facing condition), and in time for 43% (real speeds) / 46% (ideal). Speed hardly matters to it; distance from
  the base does (first 192 starts): 24% of starts whose object is 15-20 cm from the base, 16-39% at 20-30 cm, 74%
  beyond 30 cm; the YAM's fingers and wrist can't get low and close to its own base without touching the table.
  But it is a weak bound: the RL teacher catches 31% of the starts with an in-time intercept and 17% of the rest
  (propping on the forearm or wrist, which the check doesn't consider). It is cruder than the SO-101 expert's and
  not comparable to that one's "no start lacks an intercept".

Judgement: this does not cleanly separate configuration space from speed. The YAM is faster than the stock SO-101
(and its real motors put it near the SO-101's fast3-ideal levels) and has 6 DoF, yet its tip-only teacher catches
fewer tips (23% against 31-35%), sideways falls especially. Under this task's geometry, set by the SO-101, the
bigger arm's configuration space looks worse, not better: the objects start 15-35 cm from its base, where its long
links and wide fingers reach low and turn to face a fall less easily (the reachability check, by distance). Part of
the gap may be the RL setup (smaller exploration noise, still improving at 80 min) rather than the arm. So 6 DoF alone doesn't buy sideways catches; the reach envelope
around where objects start matters as much. A fair 6-DoF test needs either a YAM placement scaled to its size (base
further back) or a smaller 6-DoF arm (the SO-101 6-DoF variant), and an expert (`tip_expert.py` ported to the YAM)
rather than RL for the ideal level, since RL's exploration fails on stiff unfiltered arms. Spend: 4 rounds of 4 L4
runs (~1.6 h each, one preempted and rerun) and a smoke run, ~27 L4 hours, about $25-30.

**Rerun with room to move (2026-12-19)**: the YAM's ready gripper further out, placed for its size, 160 min of
training. `YAM_READY_X` puts the ready gripper frame at x = 0.30-0.50 m (same height and tilt) and moves the
table's far edge out by the same amount, so the table around the objects is the SO-101's. The base stays at the
origin, and the 8-14 cm rule, away-cone, objects, success rule and episode length are unchanged. Reachability
(`reachability.py`, 192 starts each), share of starts with an intercept the gripper reaches facing the object / in
time at real speeds:

| Ready gripper x (m) | 0.226 (SO-101's) | 0.30 | 0.35 | 0.40 | 0.45 | 0.50 |
|---|---|---|---|---|---|---|
| reachable facing (any time) | 49.0 | 68.2 | 76.6 | 77.6 | 79.2 | 82.8 |
| in time, real (toward / sideways) | 45.8 (57 / 39) | 60.4 (71 / 54) | 68.2 (79 / 62) | 75.0 (87 / 68) | 76.0 (79 / 74) | 77.6 (85 / 73) |

It plateaus from 0.40 (differences beyond it are within the sampling noise of 192 starts); 0.45 is used, the middle
of the plateau with margin from full reach (0.50 is near-outstretched). Held arm there: 8.7% (toward 10.9,
sideways 7.6).

Tip-only RL, real motors, the best variant above (nogate + ready + std 0.03), 160 min, 2 seeds, a checkpoint every
20 min, each evaluated on the same 4,096 tip starts (33% toward). Nothing in train.py is scheduled by the budget
(KL-adaptive learning rate, learnt noise), so the checkpoints are what a shorter run would have given. Success %
(seeds):

| Minutes | 20 | 40 | 60 | 80 | 100 | 120 | 140 | 160 |
|---|---|---|---|---|---|---|---|---|
| success | 6.5 | 11.2 | 18.0 | 24.3 (22.9, 25.7) | 29.7 | 33.2 | 37.0 | **40.1** (38.3, 41.8) |
| toward | 10.2 | 18.7 | 28.4 | 34.7 | 40.4 | 43.3 | 45.7 | 48.2 |
| sideways | 4.7 | 7.5 | 12.8 | 19.2 | 24.4 | 28.1 | 32.6 | 36.0 |

| Tip-only RL, success % | all | toward | sideways | 12-24 cm | 24-36 | 36-48 | 48-61 |
|---|---|---|---|---|---|---|---|
| YAM real, x 0.45, 160 min | **40.1** (fell 56.5) | 48.2 | 36.0 | 31.2 | 33.7 | 46.8 | 48.9 |
| YAM real, x 0.45, 80 min checkpoint | 24.3 | 34.7 | 19.2 | | | | |
| YAM real, x 0.226 (SO-101 placement), 80 min | 23.1 | 44.6 | 12.4 | 19.4 | 19.0 | 25.9 | 28.2 |
| SO-101 stock, 80 min | 31.4 | 44 | 25 | 9 | 31 | 42 | 43 |
| SO-101 fast3, 80 min | 34.8 | 55 | 25 | 22 | 36 | 42 | 38 |

- **With room to move the YAM catches 40% at 160 min, and sideways falls 36%**, against the SO-101's 25% at either
  speed. It is still rising (+3 points in the last 20 min), so this is not its ceiling.
- **At equal training (80 min) it is behind the SO-101** (24% against 31-35%): the YAM learns slower with this
  recipe (its small exploration noise, a heavier stiffer arm), so the fair comparison at a budget favours the
  SO-101, and at 160 min the YAM. The SO-101 runs were not run to 160 min.
- Moving out changed little at 80 min overall (23.1 to 24.3) but shifted catches from toward (44.6 to 34.7) to
  sideways (12.4 to 19.2): close to the base, falls toward it land on the arm; further out the arm can get around
  the object to face a sideways fall.
- Failures (160 min): no contact 22%, a non-finger link first 44%, fingers first 34%; 55% of episodes where a
  non-finger link touches first succeed (forearm and wrist props), 27% of finger-first ones.
- Spend: 2 L4 runs of ~3.5 h (training and 9 evaluations) plus the CPU sweep, about $6.

Revised judgement: given room, a 6-DoF arm with fast real motors gets well past the SO-101's tip catches, and the
gain is in sideways falls (36% against 25%), which is where the SO-101's configuration space was the limit. That
supports configuration space over speed for sideways falls, with the caveat that the two arms aren't compared at
equal training, and that the YAM's run hasn't plateaued.
