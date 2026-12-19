# so101-reactive / arch. Focus: network architecture from prior work (SimBa, BRO/BroNet, residual blocks, LayerNorm, dropout, weight decay, resets), each built whole; every run at `--profile long` (80 min, 2 seeds)

## Log
- 58e2562 keep 69.78 (bar): critic lane best 12f34e2f unchanged at long (80 min x 2: 69.9, 69.6). roll 80, tip 11, wobble 90, still 98. ~757 iterations (6.4 s each); 40 min gave 69.4, so the plain 512-512-256 MLP has plateaued: more time alone buys ~0.4

## Current beliefs
Starting from the critic lane's best (12f34e2f: asymmetric critic + actor aux state regression, 512-512-256 ELU,
69.4 at 40 min). Its unchanged run at the long budget sets this lane's bar.
