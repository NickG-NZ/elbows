# so101-reactive / arch. Focus: network architecture from prior work (SimBa, BRO/BroNet, residual blocks, LayerNorm, dropout, weight decay, resets), each built whole; every run at `--profile long` (80 min, 2 seeds)

## Log
- 58e2562 keep 69.78 (bar): critic lane best 12f34e2f unchanged at long (80 min x 2: 69.9, 69.6). roll 80, tip 11, wobble 90, still 98. ~757 iterations (6.4 s each); 40 min gave 69.4, so the plain 512-512-256 MLP has plateaued: more time alone buys ~0.4
- 66b6e24 discard 60.99 (63.1, 58.9): SimBa whole, actor 256x2 blocks, critic 512x2, AdamW wd 1e-2, 5.3M params. Starved of updates, not worse per update: the update step took 10.8 s against ~1.8 s (rollout 4.6 s), so 313 iterations against 757, and the curve was still climbing ~7 points per 10 min at the end (41 -> 49 -> 59, 47 -> 56 -> 63). Curve dips at 30-60 min (wobble/still fall to ~55-70 while it learns to reach) then recovers
- ffc8197 discard 69.22 (69.7, 68.7): same SimBa with half-precision encoders + TF32. Update 10.8 -> 4.0 s, 593 iterations. Matches the bar, no more: roll 73.9 (bar 80.1), tip 15.7 (bar 11.3). Curve flat at 68-69 from minute 50-60, once action std is ~0.025: the plateau is not for lack of updates or capacity
- 8a6729f discard 68.52 (68.8, 68.3): BroNet whole, critic 1024x2 blocks, actor 256x1 block, AdamW wd 1e-4, fp16 encoders, 4.4M params. Update 6.3 s, 455 iterations. roll 76.0, tip 9.1. Curve flat at 66-70 from minute 60. A 10x wider critic buys nothing
- 64decce discard 46.49 (43.0, 50.0): SimbaV2 whole (unit-norm weights + scalers, LERP blocks, two-hot categorical critic over standardised returns; actor 256x2, critic 512x2, fp16; written from memory of the paper). Update 13.1 s, only 273 iterations, and slower per iteration than SimBa too (44-49 at iteration 273; SimBa was 55-65 at ~297); std still 0.14 at the end. Not worth its cost here
- 21c5bc4 discard 69.21 (69.6, 68.9): SimBa actor only (256x2, fp16, wd 1e-2) with the plain 512-512-256 critic. 824 iterations, at 68 by 40 min and flat after (curve seed 0: 44 40 62 68 68 69 68 69). Same trade as full SimBa: tip 16.7 (bar 11.3), roll 73.6 (bar 80.1); roll_fell is unchanged (9.8 vs 9.0), so the lost rolls are stopped but not judged settled (arm moving or touching at the end)
- 7cb1093 plumbing: merged main, checkpoints every AR_CHECKPOINT_MIN for the harness curve

## Current beliefs
(after 4 runs) The plain 512-512-256 MLP (69.8), SimBa (69.2) and BroNet (68.5) all land within ~1 point of each
other at 80 min, and every learning curve goes flat at 68-70 once the action std has collapsed to ~0.025. So neither
capacity nor update count limits this task at the moment; a 4-5M-parameter network is no better than 0.4M. The only
difference between architectures is where the points sit: SimBa's actor got the best tip score (15.7, both seeds
15-16) and the worst roll score (73.9); BroNet's small actor the worst tip (9.1). Throughput: the rollout is ~4.2 s
of each iteration; half-precision encoders cut SimBa's update from 10.8 s to 4.0 s. Every run shows the same shape:
scores fall to ~40 at 20-30 min (wobble/still drop to 55-70 while the arm learns to reach) and recover by 50-60 min.
Next: SimbaV2 whole (hyperspherical normalisation, distributional critic), the last whole architecture on the
list; then components that change learning dynamics rather than capacity (resets, SiLU), on the SimBa actor since it
is the one that moved tip.
