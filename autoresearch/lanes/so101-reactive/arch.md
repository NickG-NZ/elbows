# so101-reactive / arch. Focus: network architecture from prior work (SimBa, BRO/BroNet, residual blocks, LayerNorm, dropout, weight decay, resets), each built whole; every run at `--profile long` (80 min, 2 seeds)

## Log
- 58e2562 keep 69.78 (bar): critic lane best 12f34e2f unchanged at long (80 min x 2: 69.9, 69.6). roll 80, tip 11, wobble 90, still 98. ~757 iterations (6.4 s each); 40 min gave 69.4, so the plain 512-512-256 MLP has plateaued: more time alone buys ~0.4
- 66b6e24 discard 60.99 (63.1, 58.9): SimBa whole, actor 256x2 blocks, critic 512x2, AdamW wd 1e-2, 5.3M params. Starved of updates, not worse per update: the update step took 10.8 s against ~1.8 s (rollout 4.6 s), so 313 iterations against 757, and the curve was still climbing ~7 points per 10 min at the end (41 -> 49 -> 59, 47 -> 56 -> 63). Curve dips at 30-60 min (wobble/still fall to ~55-70 while it learns to reach) then recovers
- ffc8197 discard 69.22 (69.7, 68.7): same SimBa with half-precision encoders + TF32. Update 10.8 -> 4.0 s, 593 iterations. Matches the bar, no more: roll 73.9 (bar 80.1), tip 15.7 (bar 11.3). Curve flat at 68-69 from minute 50-60, once action std is ~0.025: the plateau is not for lack of updates or capacity

## Current beliefs
Starting from the critic lane's best (12f34e2f: asymmetric critic + actor aux state regression, 512-512-256 ELU,
69.4 at 40 min). Its unchanged run at the long budget sets this lane's bar.
