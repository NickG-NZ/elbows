# so101-reactive / optim. Focus: separate actor/critic optimisers (own LR bounds, grad clipping), exploration (entropy, action-std floor), failure-weighted scenario sampling

## Log
- 11ef365f/f9156543 infra x2: baseline. Modal runs cancelled when the laptop slept; harness fixed on main (detached runs), merged
- 30fb697f keep 38.6: baseline on current lock (main's 50.9 was an older sim lock). roll 19, tip 0.6, wobble 59, still 76, false int 21%. ~250 iters in 20 min, std 0.19 at end (not collapsed)
- 5e85b0e8 keep 47.6 (+9.0): separate actor/critic Adam (KL-adaptive actor LR, fixed critic LR 1e-3, own clip). roll 34, tip 0.6, wobble 66, still 89, false int 2.2% (vs 21%). Actor LR sat at 4.4e-3, std 0.23->0.11. Within run-to-run noise (see below). Per-scenario training-success log printed 0.00 throughout: logging bug to fix

## Protocol change (2026-12-18)
Proxy is now 40 min x 2 seeds, min_improvement 1.5. Baseline at 40 min x 3 seeds: 59.9 +- 0.2. Results above (20 min,
1 seed) are not comparable. Bar for my first new-setting run: 61.4, else revert train.py to main's baseline.

## Current beliefs
NOISE: main's unmodified baseline scored 50.9 and my unmodified rerun 38.6, so one-seed 20-min proxy runs differ by ~12
points; min_improvement 2.0 is far below that. Keep/discard on these runs is not meaningful. Lanes paused until the
task gets more seeds per run and a new noise floor. Exp 1's +9 is suggestive (false interventions 21% -> 2% is a large,
consistent-looking change) but unproven. Next drafted: failure-weighted scenario sampling (scratch), action-std floor.

Starting point: main's baseline 50.9. Task notes say action std collapses to ~0.01 within 20 min under the
KL-adaptive LR, and tip is the hard scenario. Plan: (1) separate actor/critic Adam with the KL-adaptive LR on the
actor only, (2) floor on action std, (3) failure-weighted scenario sampling (weights from per-scenario success EMA).
