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

## Current beliefs
