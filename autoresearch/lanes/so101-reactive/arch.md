# so101-reactive / arch. Focus: network architecture from prior work (SimBa, BRO/BroNet, residual blocks, LayerNorm, dropout, weight decay, resets), each built whole; every run at `--profile long` (80 min, 2 seeds)

## Log
- 58e2562 keep 69.78 (bar): critic lane best 12f34e2f unchanged at long (80 min x 2: 69.9, 69.6). roll 80, tip 11, wobble 90, still 98. ~757 iterations (6.4 s each); 40 min gave 69.4, so the plain 512-512-256 MLP has plateaued: more time alone buys ~0.4
- 66b6e24 discard 60.99 (63.1, 58.9): SimBa whole, actor 256x2 blocks, critic 512x2, AdamW wd 1e-2, 5.3M params. Starved of updates, not worse per update: the update step took 10.8 s against ~1.8 s (rollout 4.6 s), so 313 iterations against 757, and the curve was still climbing ~7 points per 10 min at the end (41 -> 49 -> 59, 47 -> 56 -> 63). Curve dips at 30-60 min (wobble/still fall to ~55-70 while it learns to reach) then recovers
- ffc8197 discard 69.22 (69.7, 68.7): same SimBa with half-precision encoders + TF32. Update 10.8 -> 4.0 s, 593 iterations. Matches the bar, no more: roll 73.9 (bar 80.1), tip 15.7 (bar 11.3). Curve flat at 68-69 from minute 50-60, once action std is ~0.025: the plateau is not for lack of updates or capacity
- 8a6729f discard 68.52 (68.8, 68.3): BroNet whole, critic 1024x2 blocks, actor 256x1 block, AdamW wd 1e-4, fp16 encoders, 4.4M params. Update 6.3 s, 455 iterations. roll 76.0, tip 9.1. Curve flat at 66-70 from minute 60. A 10x wider critic buys nothing
- 64decce discard 46.49 (43.0, 50.0): SimbaV2 whole (unit-norm weights + scalers, LERP blocks, two-hot categorical critic over standardised returns; actor 256x2, critic 512x2, fp16; written from memory of the paper). Update 13.1 s, only 273 iterations, and slower per iteration than SimBa too (44-49 at iteration 273; SimBa was 55-65 at ~297); std still 0.14 at the end. Not worth its cost here
- 21c5bc4 discard 69.21 (69.6, 68.9): SimBa actor only (256x2, fp16, wd 1e-2) with the plain 512-512-256 critic. 824 iterations, at 68 by 40 min and flat after (curve seed 0: 44 40 62 68 68 69 68 69). Same trade as full SimBa: tip 16.7 (bar 11.3), roll 73.6 (bar 80.1); roll_fell is unchanged (9.8 vs 9.0), so the lost rolls are stopped but not judged settled (arm moving or touching at the end)
- 7cb1093 plumbing: merged main, checkpoints every AR_CHECKPOINT_MIN for the harness curve
- f44b053 keep 74.40 (73.4, 75.4) (new bar): port of the history lane's best 36bd0bc7 (gamma 0.98 + tip-only fall penalty, plain 512-512-256), unchanged, at long. roll 74.4, tip 35.3, wobble 90.6, still 97.3. Unlike the gamma 0.99 base it still gains with time: 72.7 at 40 min, curves 70.9/73.1 at 40 min -> 74.1/74.3 at 80. Remaining roll failures: ~15% fell, ~12% object still moving at the end; tips: ~63% fell

## Current beliefs
(after 7 runs; lane paused by Nick on 2026-12-19, not making progress)
No architecture beat the plain 512-512-256 ELU MLP on the gamma 0.99 base. With enough updates, SimBa (69.2),
BroNet (68.5) and a SimBa actor with the plain critic (69.2) all land within ~1 point of the MLP (69.8), and every
curve goes flat at 68-70 once the action std has collapsed to ~0.02. SimbaV2 (46.5) was too slow per update and per
iteration. A wider or residual critic (up to 4.5M parameters) buys nothing. The one consistent architectural effect:
SimBa's actor (4 seeds over two runs) trades roll for tip, tip ~16 against 11, roll ~74 against 80, with the same
share of rolls falling off the table, so the lost rolls are stopped ones not judged settled. What moved the score was
not architecture: the history lane's shorter discount and tip fall penalty give 74.4 at the long budget (tip 35),
which is now this lane's bar and the global best.

Throughput notes for whoever resumes: the rollout is ~3.8-4.4 s of each iteration; fp32 SimBa (5.3M) took 10.8 s
per update, half-precision encoders (autocast fp16 in rollout, update and evaluation alike, heads in fp32, GradScaler)
4.0 s; a SimBa actor with the plain critic runs faster than the baseline MLP in fp32 (824 against 757 iterations).

Untested, in the order I would run them: (1) SimBa actor (256x2, fp16, wd 1e-2) on the new 74.4 base, to see whether
its tip gain adds to the history lane's or is the same effect; (2) LayerNorm/SiLU actor on that base (size lane saw
~70.9 for LN at 40 min on a gamma 0.98 base, no gain); (3) periodic resets, only if a curve shows a plateau on the
new base, which at 80 min it does not yet.
