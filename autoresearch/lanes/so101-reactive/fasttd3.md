# so101-reactive / fasttd3. Focus: off-policy, FastTD3 (Seo et al. 2025) as its paper and code specify it, then tuned

Bar: the global best at the proxy budget, 69.4 (critic lane 12f34e2f), not this lane's first run. No PPO baseline
run in this lane: main's is in the ledger (50.9) and the lane's bar is the global best.

## Log
- 8f153f1 base 53.0 +- 0.5 (ar: KEEP as first run; 16 below the bar, kept only as the lane's FastTD3 base): FastTD3 as
  the reference code (4096 worlds, batch 32768, 4 updates/step, 3-step, 151-atom C51 twin critics on the critic obs,
  noise std U(0.001, 0.4), gamma 0.99, tau 0.1, AdamW wd 0.1, bf16). roll 31.3 (fell 57%), tip 0.25 (fell 99.7%),
  wobble 87.2, still 93.1, false int 4.0. Only 4.6 env steps/s: 44M transitions and 44k updates in 40 min (PPO: ~250M
  transitions). Q still rising at the end. Training success with noise is ~0.04 roll / 0.13 still against 31 / 93
  evaluated: success and the rest reward need the arm still (< 0.2 rad/s), which white noise on position targets
  at std up to 0.4 prevents, so most worlds never see the rest reward.
- f96743d discard 54.2 +- 0.5 (+1.3): noise std U(0.001, 0.1) instead of 0.4. roll 30.0 (fell 57%), tip 1.1, wobble
  90.1, still 95.6, false int 1.6. Learns ~3x faster early (Q and training success level off by ~8 min) but ends at
  the same roll: a plateau, not a shortage of time. Wobble/still gain 3 points. Time per env step: sim 60 ms, the 4
  updates 155 ms (39 ms each), so updates are 72% of the budget.
- 10a9144 discard 51.7 +- 0.2 (-1.2): gamma 0.97 + C51 support -20..40 x 251 atoms (on the 0.4-noise base). roll 25.5,
  tip 0.2, wobble 87.2, still 94.1. Slower to learn, and 251 atoms cost 20% of the updates. Its new log line showed
  the actor's outputs saturated: 45% of joint targets beyond |0.98| at 8 min, 69% at 32 min (mean |action| 0.9).
  Actions are absolute joint targets and the reset pose is at mean |action| 0.27, so the arm goes to its joint
  limits, away from objects (hence wobble/still fine, roll at the ~30 a passive arm gets).
- 576e5fe discard 51.6 +- 0.9 (-1.4): penalty on the actor's tanh input beyond |2| (0.4-noise base). roll 28.0, tip
  0.25, wobble 86.0, still 92.1. Saturation beyond 0.98 fell from 69% to 8% but mean |action| stays 0.85: the actor
  sits just inside the penalty, so the critic's gradient does point at the joint limits.
- 22a8493 discard 40.5 +- 13.7: noise 0.1 + the saturation penalty. Unstable: one seed reached wobble 0.77 / still
  0.81 in training at 8 min and then decayed (Q 9.8 -> 2.5); roll 18 +- 18. Mean |action| 0.8 with low noise too.
  The penalty is not the fix.

- fcea542 discard 51.4 +- 2.9 (-1.5): delta actions + 1-step returns. roll 32.0, tip 0.05, wobble 84.6, still 89.0.
  Targets still at 0.87 with the output ~0.75: the noise-in-the-returns explanation is wrong. A 7-min local CPU run is
  far too slow to reproduce it (257 env steps), so diagnosis has to come from remote runs' logs.
- 77bd6dd discard 52.4 +- 5.5 (-0.6; the first run that learns to catch): delta actions + penalty 1.0 on the actor's
  squared output. roll 49.5 (fell 30%; was ~30 / 55%), tip 3.0 (fell 95.9%), wobble 73.9 +- 13, still 83.1 +- 11,
  false int 3.1. The arm now stays at its start pose (mean targets = the start pose's, gripper unmoved) and quiet-
  world roll success climbs steadily, 0.26 at 8 min to 0.47 at 32 min, with Q still rising: short of time or data,
  not stuck. Wobble/still vary between seeds and score below their quiet-world training success (0.85-0.95).
  Noisy-world success is now half the quiet worlds' (random-walk noise on the targets moves the arm).

## Current beliefs
After 7 runs every FastTD3 variant sits at 40-54 with roll ~30 (what a passive arm gets) and tip ~0: within the first
~8 min the arm leaves its start pose for the joint limits and stays, in absolute or delta actions, 1- or 3-step
returns, noise 0.1-0.4. FastSAC (other lane) is stuck at the same roll. Once pinned at the bounds exploration is
dead (clamping absorbs the noise), so the actor never finds intercepts. Delta actions did make training stable and
noise-proof (noisy = quiet-world success). Found locally (64 CPU worlds, 2 min): the targets are pinned at the bounds after only ~400 updates, so it is
the untrained critic's action gradient that runs the actor into the corners, at once. A penalty on the actor's
squared output (delta actions: the target's change) of 1.0 cuts the mean output from 0.48 to 0.14 over those steps,
10.0 to 0.04. Next: delta actions + output penalty 1.0, default scenario shares, with mean targets and gripper
position logged. After that: tip share (40% of training episodes are tips that almost always fail).
