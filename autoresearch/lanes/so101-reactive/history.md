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

## Current beliefs
Noise (2026-12-18): unmodified baseline proxy runs scored 50.9 (main), 51.7 (this lane) and 38.6 (another lane), so
single-seed 20-min runs vary by ~12 points, far above min_improvement 2.0. The history run's 42.0 sits inside that
spread: it is NOT evidence that history hurts. Most of the gap is in wobble/still (62/79 vs 74/93: more false
interventions or unsettled arm), not roll/tip. Tip is ~1-2% in every run, so it is the real target for history.
Paused by the launching session until the task gets more seeds per run and a new noise floor. Next, once resumed:
rerun the 10-frame stack under the new protocol; then shorter stack (3-5), actor-only history, current obs + frame
differences, and a small GRU/1D-conv encoder.

Object state is delayed 20-80 ms and joints are noisy; the policy observation already includes object velocity, so
history should mainly help estimate delay, servo lag and tipping dynamics (angular acceleration).
