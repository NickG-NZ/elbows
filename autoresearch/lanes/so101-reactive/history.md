# so101-reactive / history. Focus: observation history for the actor (stack ~10 steps / 0.2 s, or a small temporal encoder); clear history on reset

## Log
- 5920fb9 keep 42.0 (lane first; main baseline 50.9): stack 10 obs for actor+critic. roll 25, tip 1.8, wobble 62, still 79. 251 iters in 20 min. Worse than main baseline; kept only because lane had no runs (two INFRA baselines: laptop sleep)
- 7f18664 keep 51.7: unmodified main train.py as lane reference. roll 38, tip 1.2, wobble 74, still 93. 275 iters in 20 min (history run: 251, ~9% slower)


New protocol (2026-12-18): proxy is 40 min x 2 seeds (parallel), min_improvement 1.5. Baseline 40 min x 3 seeds =
59.9 +- 0.2 (20 min x 4 = 50.4 +- 2.5). Entries above were 20-min single seeds and are not comparable. The lane's
first run at the new setting counts as kept only if it beats 61.4; else revert train.py to main's.
- c3cfe28 revert 57.7 +- 0.9 (task v1, 40 min x 2; baseline 59.9 +- 0.2, bar 61.4): stack 10 obs, actor+critic.
  roll 49.9, tip 3.3, wobble 81.6, still 96.0, fi 1.3. ~500 iters/40 min. Ledger KEEP (lane's first at this setting),
  reverted per the protocol. Naive 540-dim stack is ~2 points worse than the baseline: no gain from history as-is.

Task v2 (2026-12-19): baseline 64.13 +- 1.06 (4 seeds x 40 min; roll 63.5, tip 5.9 +- 4.8, wobble 89.8, still 97.4).
Bar 65.6. Only v2 runs below compare. Other lanes on v1: size 512-512-256 +3.0 (only clear gain), asym critic noise,
separate optimisers worse.
- a06bb39 revert 63.4 +- 1.3 (v2, bar 65.6, baseline 64.1): current obs + moving entries of previous 4 frames
  (126 inputs), actor+critic. roll 62.3, tip 3.7 (fell 95.7), wobble 90.3, still 97.3. 533 iters (no slowdown).
  Level with baseline: compact history neither helps nor hurts. Size lane leads at 67.1.
- 913a3b1 discard 62.6 +- 3.0 (v2; size lane 67.1 with the same net, no history): compact history on 512-512-256.
  roll 59.7 +- 10.2, tip 4.7, wobble 89.2, still 96.8. 382 iters (vs 533 at 256x256). History cost ~4.5 points on
  the bigger net. (ar printed reset to a06bb39, the lane-best commit I had already reverted; reset to 1f57079.)
- 57e7d5c discard 61.3 +- 0.2 (v2, bar 65.6): current obs + separately normalised changes (lags 1,2,4) of moving
  entries, 256x256. roll 59.4, tip 0.25 (fell 99.4!), wobble 88.0, still 97.7. 542 iters.
  Pattern over v2: tip 5.9 (baseline) -> 3.7 (compact stack) -> 0.25 (explicit changes). The more visible the
  motion, the worse tips get, below a held arm (saves 5-15%). Reading: history lets the policy see tipping earlier
  and go for it, but going straight in sweeps through the object (the scripted expert's finding).

- 88359a9 discard 62.1 +- 0.0 (v2): compact history for the actor only, critic on current obs. roll 59.5, tip 1.5
  (fell 98.2), wobble 89.8, still 97.4. Same as with critic history: the critic's input is not the problem.
- 6f7f9e2 discard 55.7 +- 0.4 (v2): recurrent actor (encoder 256 -> GRUCell 128 -> head on both, BPTT over 32-step
  rollouts, state zeroed on reset), MLP critic. roll 38.7, tip 1.2 (fell 98.3), wobble 87.3, still 95.7. 475 iters.
  Stable (KL ~0.013) but slower: training success still rising at the end. Not competitive at 40 min.
- 27d2ab0 revert 65.6 +- 0.7 (v2; ar KEEP vs lane 63.4, overridden: below its base 67.26, bar 68.8): critic
  lane best (512-512-256 + per-scenario heads) + object vel/angvel change over 5/10/20 steps. roll 74.8 (critic lane
  76.5), tip 2.5 (4.9), wobble 87.7 (89.6), still 97.2 (98.0). 390 iters. Roll gain is the net; history again cost
  tip and wobble.
- 744bf97 discard 64.9 +- 1.4 (v2; base 67.26): as 27d2ab0 + an input for the fraction of history that is real (not
  reset padding). roll 70.5, tip 5.1 +- 4.3, wobble 87.0, still 96.8, fi 1.5. Tip back to baseline level (noisy),
  roll and wobble lower. No gain.
- 766e9c5 keep 67.3 +- 0.8 (v2; ar KEEP vs lane 65.6; equals its base 67.26, not above 68.8): critic lane best
  (512-512-256 + per-scenario heads) with 8,192 worlds instead of 16,384. roll 75.5, tip 5.8, wobble 90.3, still
  97.8, fi 0.85. 668 iters vs ~390: ~5.5M vs ~6.4M env steps x 32. Same score for ~15% fewer samples and 70% more
  updates; half the worlds isn't half the sim time. Lane now on the leading base for further runs.
- c8e5cef discard 66.2 +- 0.6 (v2; lane 67.3): 4,096 worlds. roll 69.3, tip 6.8, wobble 91.1, still 97.6. 1032 iters
  (~4.2M x 32 steps). Iteration time ~1.05 s + 0.31 s per 1024 worlds. 8,192 is near the sweet spot.
- b2319b0 discard 66.5 +- 0.4 (v2; lane 67.3): tip curriculum (tips start 5-11 cm from the gripper, <=1.5 deg past
  tipping, <=0.1 rad/s; linear anneal to eval settings over the first 60% of the budget), 8192 + critic lane best.
  roll 70.5 (lane 75.5), tip 8.3 +- 1.4 (5.8; best tip in any lane), tip_fell 91.2 (93.7), wobble 89.9, still 97.2.
  Tips helped (+2.5), roll lost ~5 (part noise: roll +- 2-3 per run). Worth a variant that keeps roll.
- dc4e4ea discard 68.0 +- 0.5 (v2; lane 67.3, +0.6 < 1.5): tip curriculum over the first 30% of the budget.
  roll 75.6, tip 8.7 +- 2.0 (fell 90.7), wobble 89.8, still 97.7, fi 0.9. Highest score in any lane, but within noise.
  Roll recovered; the tip gain held (8.3, 8.7 over 4 seeds vs 4.9-5.9 in every non-curriculum run). Each tip point is
  worth 0.25 overall, so +1.5 needs tips at ~12%: push the curriculum further.
- a5abc2f discard 67.3 +- 1.8: 30% tip curriculum with an easier start (5-9 cm, <=0.8 deg, <=0.05 rad/s). roll 75.1,
  tip 6.3 +- 5.0 (one seed ~11, the other ~1), wobble 89.9, still 97.7. Tips are bimodal per seed: a seed either
  finds propping or doesn't. Easier start didn't make it more reliable.
- b3ee230 discard 68.5 +- 0.5 (v2; lane 67.3, +1.16 < 1.5): 30% tip curriculum + tip-heavy shares while easy (roll .25
  tip .6 wobble/still .075 -> .4/.4/.1/.1). roll 74.4, tip 12.6 +- 2.3 (both seeds; fell 86.7), wobble 89.5, still
  97.5, fi 1.35. Best score in any lane; tips doubled vs every non-curriculum run (~5-6). More tip episodes while easy
  makes the propping discovery reliable.
- 61947b8 discard 68.4 +- 0.8: as b3ee230 but tip-heavy shares kept after the curriculum (.35/.5/.075/.075). roll 76.0,
  tip 10.3, wobble 89.9, still 97.3. Same as b3ee230 (68.5): extra tip share after the curriculum adds nothing.
- 9a72eee discard 68.3 +- 0.2 (base: critic lane 12f34e2f, 69.4): tip-heavy 30% curriculum + 8,192 worlds on the
  critic lane's asym critic + actor aux state regression. roll 74.5 (base 79.9), tip 10.8 (base 10.7), wobble 89.8,
  still 97.9. Didn't stack: the aux state prediction already lifts tips to ~11, and roll lost 5 (8,192 worlds or the
  curriculum: confounded).
- 2473c22 keep 68.9 +- 0.5 (ar KEEP vs lane 67.3; ledger relabelled to 0b242b10ec69): tip-heavy 30% curriculum on
  the critic lane's best 12f34e2f at 16,384 worlds. roll 77.4 (base 79.9), tip 10.3 (10.7), wobble 90.4, still 97.5.
  0.5 below its base: on top of the aux state prediction the curriculum adds nothing to tips and costs a little roll.
  Lane now on the critic lane's base + curriculum.
- e175e3e discard 69.0 +- 0.3 (lane 68.9; base 12f34e2f 69.36): 8,192 worlds on the critic lane's best, no curriculum.
  roll 76.8 (79.9), tip 11.3 (10.7), wobble 90.6, still 97.5. Level with its base, like 8,192 on the 512 base.
- ec3277d discard 63.3 +- 0.6 (lane 68.9): actor output bias initialised to the start-pose action (initial policy
  holds the arm; zero drives joints to mid-range). roll 60.6, tip 3.7, wobble 91.2, still 97.8. Much worse: the
  default's arm swing at the start is useful exploration (finds contacts/approach); a 'hold still' prior settles into
  doing nothing. Early exploration drives roll and tip.
- 1061af3 discard 68.7 +- 0.4 (lane 68.9; 8192x32 on same base 69.0): 64-step rollouts x 8,192 worlds on the critic
  lane's best. roll 79.3, tip 8.0, wobble 90.0, still 97.4. 329 iters (half of 8192x32: sim time dominates). Level.
- 7ff332e discard 66.8 +- 1.2 (base 12f34e2f 69.36): gamma 0.995. roll 79.9 (79.9), tip 0.3 (10.7!), wobble 89.4, still
  97.6. A longer horizon kills tips: a fall ends the episode with one -5, and with net-negative per-step terms while
  catching or propping, ending early looks relatively good. Try a shorter horizon for tips.
- b582eb5 keep 71.0 +- 0.3 (lane 68.9; base 12f34e2f 69.36; best in any lane): gamma 0.98 on the critic lane's best.
  roll 73.4 (79.9), tip 24.2 +- 1.8 (10.7; fell 74.7), wobble 88.8, still 97.6, fi 1.2. The discount was what capped
  tips: 0.995 -> 0.3, 0.99 -> 10.7, 0.98 -> 24.2 (near the scripted expert's 27% with any of 123 strategies). Roll pays
  ~6 (it needs a longer horizon). Next: get the tip effect without the short horizon (bigger fall penalty at 0.99),
  or tune between 0.98 and 0.99.
- 9ca4f9d discard 68.1 +- 2.6 (lane 71.0): gamma 0.99 + training fall penalty 15. roll 66.5 (fell 7.6), tip 27.9 +- 4.1
  (fell 69.9), wobble 83.9, still 94.2. Confirms the mechanism (a fall's penalty vs per-step costs sets tips: 27.9 =
  the expert's any-strategy 27%), but overcorrects: the policy grabs things to stop falls, costing roll, wobble, still.
- 94a33b4 discard 71.8 +- 0.9 (lane 71.0, +0.8 < 1.5; highest score in any lane): discount 0.98 for tip episodes only,
  0.99 for the rest (scenario label from the critic observation, training only). roll 76.4 (all-0.98: 73.4), tip 23.8
  +- 0.6 (24.2), wobble 89.7, still 97.3, fi 0.8. Works as intended: tips kept, roll partly back.
- ad60a3a discard 71.5 +- 0.1 (lane 71.0): tip-only discount 0.97, others 0.99. roll 78.9, tip 19.3 (0.98: 23.8), wobble
  90.4, still 97.2. Tips peak near 0.98; roll's spread across these runs (73-80) is mostly noise.
- 625e9f2 discard 72.4 +- 0.8 (lane 71.0, +1.4 < 1.5; best score in any lane): gamma 0.98 + training fall penalty 8.
  roll 75.7, tip 26.3 +- 1.9 (fell 72.7), wobble 89.7, still 97.9. Curves 10/20/30/40 min: 49.9/54.1/68.8/71.1 and
  50.4/46.3/66.1/72.4: still rising steeply at 40 min. Failure diagnostic (final policy, training mix): the arm is
  never the cause (moving 0-0.4%, contact 0%); roll fails by fell 11-13% / object still moving 11-12%; wobble fell
  2.5-3% / 'object moving' 5-7% (suspect: sim-failed episodes have zeroed metrics; check sim_failed); still 1-1.3%.
- 36bd0bc keep 72.7 +- 0.2 (lane 71.0; best in any lane): gamma 0.98 + extra training penalty 10 when a tipping object
  falls (15 total; other scenarios keep 5). roll 70.3, tip 33.6 +- 0.8 (fell 65.1; beyond the scripted expert's 27%),
  wobble 89.6, still 97.3. Curves 49.8/58.4/66.5/71.7 and 53.1/54.4/62.9/71.7: still rising. Diagnostic: sim_failed
  0% everywhere, so wobble's 6% 'object moving' (not at rest or not up at the end) is real; roll fell 15-16%, still
  moving 11-15%. Roll is now the scenario to recover (catch-roll alone: 83-89%).
- 02190bb discard 72.6 +- 0.5 (lane 72.7): + roll-episode discount 0.99 (others 0.98). roll 70.1 (70.3), tip 33.2, wobble
  89.8, still 97.2. Roll didn't recover: the roll loss (77-80 -> 70) comes with training tips hard (shared policy),
  not from the roll horizon.
- a35ad28 discard 70.9 +- 0.4 (lane 72.7): tip-only extra fall penalty 20 (10 kept). roll 63.9, tip 38.1, wobble 86.7,
  still 94.7. Overcorrects (arm moving at the end 3-6%); ~10 is right. Diagnostic with touches: wobble's 6-7%
  'object moving' and still's 1.5% are untouched (objects that don't settle on their own: ceilings ~93% and ~98%);
  roll failures are nearly all touched: reached but not stopped (14-15%) or fell anyway (9-10%). Headroom: roll, tip.
- f939b9f discard 72.6 +- 0.8 (lane 72.7): training shares roll .5 / tip .3 / wobble .1 / still .1. roll 75.0 (+4.7), tip
  29.4 (-4.2), wobble 88.6, still 97.3. Zero-sum: shares move skill between roll and tip. Curves still rising
  (50/57/69/71.5), so the policy is limited by learning within the budget, not by the mix.
- PROMOTE (run 20261219-234946-ae0e6f, 80 min x 3 seeds, lane-best code 36bd0bc + plumbing): 72.68 +- 0.26. roll 72.7
  +- 0.6, tip 31.7 +- 0.4, wobble 89.1 +- 1.6, still 97.3 +- 0.2, false interventions 1.3%. Same as the 40-min proxy
  (72.7): the curves plateau at 40 min (seed 0: 53/59/68/72.1/72.2/71.8/70.9/71.4; seed 1: 52/46/63/71.7/72.0/72.0/
  71.1/73.5; seed 2: 56/57/63/73.2/73.7/72.8/72.8/72.6). So this recipe is not limited by the budget; doubling it buys
  nothing. Failure breakdown at 80 min is the 40-min one: roll fell 15% (8 touched), reached-not-stopped 12%; tip fell
  66% (40 touched, 26 never reached).
- 4ca4938 discard 72.2 +- 0.7 (lane 72.7): sharper rest reward in training (smooth_rest_speed 0.03 vs 0.05). roll 68.8,
  tip 35.3, wobble 87.8, still 96.9. Reached-but-not-stopped rolls did not drop (13.6-14.2%); arm-moving failures
  appeared (3%). The rest term's width is not why balls are left moving.
- 5f4e924 discard 72.6 +- 0.9 (lane 72.7): advantages normalised within each scenario instead of per minibatch. roll
  75.1 +- 3.9, tip 28.1, wobble 89.8, still 97.6. The same roll/tip trade again; the total does not move. Curves
  52/61/71/71 and 53/48/69/70.

## Current beliefs
(final, 2026-12-20, after 40 v2 runs and one promotion; lane best 72.7 at 36bd0bc, promoted 72.68 +- 0.26)
- Observation history is a dead end for this task as posed: 7 forms (frame stacks, compact stacks, short and long-lag
  changes, actor-only, a GRU actor, history-fill input) all scored below the same network without history. The
  observation is nearly Markov (velocities given). History would matter with a position-only tracker.
- What moved the score: the discount and the cost of a fall. A fall ends the episode with one -5; over a long horizon
  that is cheap next to the per-step costs of catching or propping, so the policy lets tipping objects go. Tips: gamma
  0.995 -> 0.3%, 0.99 -> 10.7%, 0.98 -> 24%, 0.98 + 10 extra when a tipping object falls -> 33.6% (the scripted expert:
  27% with any of 123 strategies). 20 extra, or a bigger fall penalty for every scenario, overcorrects.
- The recipe is at a plateau near 72.7, not short of time: 80 min x 3 seeds gives the same score, flat from 40 min.
  Everything since lands within noise of it: training shares, per-scenario discounts, a sharper rest reward,
  per-scenario advantage normalisation, a wider critic + TF32. Each moves ~4 points between roll and tip at a constant
  total, so roll and tip compete inside one policy.
- Wobble (~90) and still (~97.5) are at their ceilings: their failures are untouched objects that don't settle within
  the episode (6-7% and 1.5%), not the arm.
- Remaining headroom, by size: tips that fall although touched (~40% of tips, within 0.6-0.9 s), tips never reached
  (~26%), rolls slowed but left creeping just above the 0.03 m/s bar with the gripper 7-15 cm away (11-15% of rolls),
  rolls that fall (15%, 8-9 touched, late in the episode).
- Neutral or worse: 8,192 or 4,096 worlds, 64-step rollouts, a tip curriculum on top of the actor aux state
  prediction, holding the start pose at initialisation (much worse: the initial arm swing is useful exploration).

## What I would try next
- Creeping rolls: a training-only bonus at the time limit for success (aligned with the metric's hard 0.03 m/s bar),
  or a reward for keeping the gripper on a rolling object until it is at rest; the sharper rest term alone did not
  do it, and the policy lets go 7-15 cm early.
- Touched tips: look at rendered episodes of touched-then-fell tips (they fall at 0.6-0.9 s) to see whether the arm
  pushes them over or arrives a moment late; the scripted expert says propping with an open gripper works and closing
  loses catches, so a training-only penalty on gripper closing in the first second is a cheap test.
- Roll/tip competition: two policies or a two-headed actor switched on an observable (object standing or lying),
  since every single-policy reweighting was zero-sum.
- Stack the other lanes' kept changes (size: wider critic + TF32; critic: future-state aux head) on 36bd0bc at the
  promote profile; each alone is within noise at the proxy, so only 3 seeds can tell.
