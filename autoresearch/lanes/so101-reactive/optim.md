# so101-reactive / optim. Focus: separate actor/critic optimisers (own LR bounds, grad clipping), exploration (entropy, action-std floor), failure-weighted scenario sampling

## Log
- 11ef365f/f9156543 infra x2: baseline. Modal runs cancelled when the laptop slept; harness fixed on main (detached runs), merged
- 30fb697f keep 38.6: baseline on current lock (main's 50.9 was an older sim lock). roll 19, tip 0.6, wobble 59, still 76, false int 21%. ~250 iters in 20 min, std 0.19 at end (not collapsed)
- 5e85b0e8 keep 47.6 (+9.0): separate actor/critic Adam (KL-adaptive actor LR, fixed critic LR 1e-3, own clip). roll 34, tip 0.6, wobble 66, still 89, false int 2.2% (vs 21%). Actor LR sat at 4.4e-3, std 0.23->0.11. Within run-to-run noise (see below). Per-scenario training-success log printed 0.00 throughout: logging bug to fix

- c6976733 below bar 54.5+-0.2 (task v1, 40min x2; bar 59.9): separate actor/critic Adam. roll 40, tip 2.9, wobble 80,
  still 95, false int 2.6%. Clearly worse than baseline. Likely cause: the actor LR sat at ~4.4e-3 (KL-adaptive alone),
  while the baseline's shared LR settled near 2.6e-4 because the critic's gradients also drove the KL. Reverted
  train.py to main's baseline. Lesson: the shared KL-adaptive LR implicitly keeps the actor LR low; a separate actor
  needs a much lower upper bound.

- d372209f below bar 59.6+-0.6 (v2, bar 65.6): failure-weighted scenario sampling (0.5 uniform + 0.5 failure EMA).
  roll 47.9 (base 63.5), tip 2.9, wobble 89.9, still 97.5. Training-time scores are ~0 while action std > ~0.07
  (noise keeps the arm from being still), so shares stayed uniform for 20 min; then tip took 0.42, roll 0.29. Tip
  barely learns, so its extra share is wasted and roll pays. Std 0.20 -> 0.012 by 35 min. Reverted.

- a7622420 below bar 65.2 (seeds 66.0/64.4; bar 65.6): action-std floor 0.05. Roll up (71/67 vs base 63.5), tip ~5,
  wobble 91, still 97. Std hits the floor by ~30 min; training success stays low (0.13 vs 0.42) but the deterministic
  eval is fine. +1.1 over baseline: suggestive, under the bar.
- 83a2260f discard 60.9+-4.4: action-std floor 0.1. Worse and noisy (roll 61, still 93): too much noise. 0.05 is
  about the useful end.

- a1b59e33 no gain 67.16+-0.4 (bar 68.6): std floor 0.05 on 512-512-256. Same as size lane's 67.15 without it
  (roll 76.6, tip 5.5, wobble 89, still 97.5). Dropped the floor for simplicity; lane base is now plain 512-512-256.

- 433c209c discard 66.5+-1.0: KL-adaptive LR upper bound 2e-3 (512-512-256). Tip doubled (10.6+-2.1 vs 5.5), roll
  down (68.6 vs 76.6): slower training, std still 0.047 at 33 min. Longer exploration may help tips; rolls need speed.
  Reverted forward to plain 512-512-256 (force-push not allowed, so no reset of pushed commits).

- 988c4a2b discard 68.36+-0.6: entropy coef 0.005, CONFOUNDED (base accidentally included size lane's discarded
  LayerNorm + TF32, which alone scored 67.14). Tip 10.7+-0.5 (vs ~5.5), roll 74.7, std 0.09 at 32 min. Second sign
  that longer exploration doubles tips; this time roll held. Re-running on the clean base (df099cda).

- 91508e31 discard 40.9+-8.1: entropy coef 0.005 on clean 512-512-256. Std held at ~0.21 all run, training success
  ~0, never converged. The 68.4 above relied on LayerNorm, which let std shrink to 0.09 despite the bonus: the
  entropy coefficient's effect depends strongly on architecture. Trying 0.0025.

- a135e1bf discard 63.6+-2.8: entropy coef 0.0025 on clean 512-512-256. Std 0.13 at 32 min, tip 5.3, roll 67.
  A fixed entropy bonus on the clean base only slows convergence.

- adc55b94 discard 67.49+-0.4: initial action std 0.2 (log -1.6) on 512-512-256. Within noise of 67.16; tip 9.4,
  roll 73.9; std 0.03 by 33 min (converges ~5 min earlier).

- b70de2ca discard 64.6+-0.7: separate optimisers v2 (actor KL-LR capped 2e-3, critic fixed 1e-3, 512-512-256). Roll
  64, tip 7. Worse again: the shared KL-adaptive LR (critic up to 1e-2 early) suits this task better. Dropping this
  direction.

- 13f91643 discard 45.5+-8.9: desired KL 0.02 on 512-512-256. Training success 0.27 early while std stayed ~0.23
  and never shrank: likely action means saturated past the env's +-1 clamp (noise no longer matters, bang-bang).
  Next: a bounds loss on action means, with a saturation log to see if the baseline saturates too.

- 3165377d discard 67.94+-0.3: bounds loss 0.1 on action means (512-512-256). +0.8, noise. Roll 77, tip 8.6. Only
  ~1% of action means saturate in a normal run: not a bottleneck.

- 5daa7c3e discard 67.3+-0.7: PPO epochs 3 (512-512-256). Only ~15% more iterations (455 vs ~390): simulation, not
  the update, dominates iteration time. Roll 72.7, tip 9.3.

- 2c26ad6e discard 67.64+-0.6: scenario shares roll .5 tip .3 wobble .1 still .1. Roll 79.6 (+3), tip 3.6 (-5):
  zero-sum trade.
- Ported the critic lane's best (12f34e2f, 69.36: asym critic obs + per-scenario heads + actor aux state
  regression) as my base; bar 70.9.

- 5d343a5e discard 68.6+-0.04: minibatches 4 -> 8 on critic lane best (vs 69.36). Roll 77, tip 10.3.

- 16cac31c discard 63.9+-0.4: state-dependent action std (head on detached actor features) on critic best. It
  worked as intended: at 33 min std was roll 0.08 / tip 0.22 / wobble 0.02 / still 0.015, and training success
  appeared earlier (0.28 at 22 min). But tip didn't improve (4.2): tips are not exploration-limited. Roll fell to
  63.5 because the KL-adaptive LR crashed to ~9e-5 (tiny std on some states inflates the KL of any mean change).

- f2e69498 ar-keep, no gain 69.26+-1.6 (critic base 69.36, bar 70.9): KL-adaptive LR floor 5e-4. Roll 79.7 (best
  yet), tip 10.3+-5.3 (seed-dependent). Reverted forward to the plain critic base.

- b2bb395e discard 68.05+-0.6: grad clip 1 -> 5 on critic best. Pre-clip grad norm grows 0.5 -> 10-15 as std
  shrinks (log-prob grads ~ 1/std^2), so late updates are clipped hard, but Adam is ~invariant to uniform gradient
  rescaling, so the clip matters little. Neutral, as observed.

- bc0e7c69 discard 27.0: AR(1) correlated action noise (rho 0.8) on critic best. Collapse: LR crashed to ~1e-4,
  std stuck ~0.2, never converged. Correlated noise breaks PPO's per-step independence (ratios and advantages are
  biased), the KL estimate stays high and the adaptive LR shuts learning down. Don't use with on-policy PPO.

- 3a4754b9 discard 67.97+-0.03: Adam beta2 0.99 on critic best. Neutral: Adam's lagging second moment isn't the limit.
  (Mirror augmentation ruled out: so101_reactive doesn't support it; the gripper is asymmetric.)

- ac7ba406 discard 46.1+-9.7: PPO clip 0.1 on critic best. Much worse and unstable (roll 22+-14).
- Ported history lane's best (b582eb5e, 71.0: critic best + gamma 0.98) as my base; bar 72.5.

- 8f30c997 discard 69.3+-0.3: PPO clip 0.3 on gamma 0.98 base (71.0). Tip 17.1 vs base 24.2, roll 73.1 vs 73.4:
  worse. (gamma 0.98 itself traded roll 79.9 -> 73.4 for tip 10.7 -> 24.2.)

- 35960ff1 ar-keep, no gain 70.85+-1.6 (base 71.0, bar 72.5): LR cap 2e-3 on gamma 0.98. Tip 20.9+-4.3 (base 24.2),
  roll 75.0 (73.4): the cap's tip effect doesn't stack with gamma 0.98.

- 142d8ee0 discard 65.7+-0.2: initial action std 0.15 on gamma 0.98 base. Roll 66.8, tip 10.8: worse.
- Plumbing: checkpoint every $AR_CHECKPOINT_MIN min for learning curves (program.md rule), on the gamma 0.98 base.

- 7a4ce8a7 discard 70.69+-0.8: tip-heavy shares (roll .35 tip .5 wobble .1 still .05) on gamma 0.98. Tip 24.5 (base
  24.2), roll 73.2: more tip data doesn't help tips. Curve: 48/50 at 10 min, 51/53 at 20, 67/69 at 30, 71 at 40:
  flat 10-20 min (std too high for a still arm), still rising steeply at the end. The budget binds.

- 571d6902 discard 56.2+-0.3: mixed noise levels (25% of worlds at 0.25x std, per-world likelihoods) on gamma 0.98.
  Early learning much faster (55 at 10 min vs 48-50; training success 0.18 by 12 min), then std collapsed to 0.04 by
  12 min and the curve went flat at ~55 to the end: premature convergence (roll 43.7, falls 46%). The early 10-20
  min "flat" phase is exploration the task needs. Next: quiet worlds don't train the std.

- e59a5800 discard 53.6+-0.3: mixed noise with quiet worlds not training the std. Same collapse (std 0.04 by 12 min,
  flat ~54): learning stillness early (critic and mean) makes the normal worlds' std collapse too. Direction closed.
- Ported history lane's best (36bd0bc7, 72.7: gamma 0.98 + tip-only fall penalty); bar 74.2.

- bf90886b discard 72.19+-0.1: std floor 0.05 on history best 36bd0bc7 (72.7). Roll 70.6 (70.3), tip 32.3 (33.6),
  wobble 89.3, still 96.5: neutral. Curve 57-59 / 56-61 / 66 / 71-72 at 10/20/30/40 min.

LANE PAUSED (2026-12-19) by Nick: no progress. No optimiser/exploration change in this lane beat its base by the bar.

## Protocol change (2026-12-18)
Proxy is now 40 min x 2 seeds, min_improvement 1.5. Baseline at 40 min x 3 seeds: 59.9 +- 0.2. Results above (20 min,
1 seed) are not comparable. Bar for my first new-setting run: 61.4, else revert train.py to main's baseline.

## Task version 2 (2026-12-19)
Tipping objects no longer lean away from the arm; standing objects must stay within 70 deg of vertical; smaller
wobbles. Runs are compared only within one task version. v2 baseline 64.13 +- 1.06 (4 seeds x 40 min; roll 63.5, tip 5.9, wobble 89.8, still 97.4). Bar: 65.6.
Old-version cross-lane: size 512-512-256 +3.0 (only clear gain), asym critic noise, history worse, my separate optimisers worse.

## Current beliefs
(Final, 2026-12-19, 32 v2-era runs.) Nothing in this focus gave a gain beyond noise; the lanes advanced through
the return structure (gamma 0.98, tip fall penalty) and the asymmetric critic. For anyone resuming: (1) leave the
KL-adaptive LR in charge and don't mislead its KL estimate; (2) don't try to shorten the early high-noise phase, which
is exploration the task needs; (3) training is budget-bound (curves still rising at 40 min), so true throughput gains
(sim speed, not update speed) are the most plausible optimisation lever left; (4) tips respond to returns and
penalties, not to data share or exploration noise.

(2026-12-19, after 31 v2-era runs) Lanes now lead through the return structure (gamma 0.98, tip fall penalty),
not optimisation. In my focus: the KL-adaptive LR is the real controller, and anything that misleads its KL estimate
(tiny per-state std, correlated noise, separate optimisers, KL 0.02, clip 0.1) is harmful; knobs it compensates for
(clip, epochs, minibatches, LR floor/cap, Adam beta2, std floor at 512) are neutral. Learning curves: flat 10-20 min
while the std is large, then a steep climb still going at 40 min. Shortening that flat phase (mixed noise, lower
initial std) makes it converge early to a worse optimum: that phase is exploration the task needs. Tips respond to
the return structure, not to tip data share or tip exploration noise.

NOISE: main's unmodified baseline scored 50.9 and my unmodified rerun 38.6, so one-seed 20-min proxy runs differ by ~12
points; min_improvement 2.0 is far below that. Keep/discard on these runs is not meaningful. Lanes paused until the
task gets more seeds per run and a new noise floor. Exp 1's +9 is suggestive (false interventions 21% -> 2% is a large,
consistent-looking change) but unproven. Next drafted: failure-weighted scenario sampling (scratch), action-std floor.

Starting point: main's baseline 50.9. Task notes say action std collapses to ~0.01 within 20 min under the
KL-adaptive LR, and tip is the hard scenario. Plan: (1) separate actor/critic Adam with the KL-adaptive LR on the
actor only, (2) floor on action std, (3) failure-weighted scenario sampling (weights from per-scenario success EMA).
