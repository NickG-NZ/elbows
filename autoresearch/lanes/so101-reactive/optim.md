# so101-reactive / optim. Focus: separate actor/critic optimisers (own LR bounds, grad clipping), exploration (entropy, action-std floor), failure-weighted scenario sampling

## Log
- 11ef365f/f9156543 infra x2: baseline. Modal runs cancelled when the laptop slept; harness fixed on main (detached runs), merged
- 30fb697f keep 38.6: baseline on current lock (main's 50.9 was an older sim lock). roll 19, tip 0.6, wobble 59, still 76, false int 21%. ~250 iters in 20 min, std 0.19 at end (not collapsed)

## Current beliefs
Starting point: main's baseline 50.9. Task notes say action std collapses to ~0.01 within 20 min under the
KL-adaptive LR, and tip is the hard scenario. Plan: (1) separate actor/critic Adam with the KL-adaptive LR on the
actor only, (2) floor on action std, (3) failure-weighted scenario sampling (weights from per-scenario success EMA).
