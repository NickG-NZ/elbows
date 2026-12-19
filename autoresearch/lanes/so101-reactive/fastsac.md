# so101-reactive / fastsac. Focus: off-policy, FastSAC (holosoma; Seo et al. 2025, arXiv 2512.01996) replacing PPO

Bar: the global best at the proxy budget, 69.4 (critic lane, 12f34e2f), not this lane's first run. No PPO baseline
was run in this lane (the first run is FastSAC itself, as the launch prompt and the notes' off-policy section say).

## Implementation notes (750e024)
From holosoma's `agents/fast_sac` at HEAD 4a28d70, its whole-body-tracking settings (gamma 0.99, tau 0.05, 4 updates
per step, actor every 2nd, ...). Deliberate differences:
- Action scale 1 (our actions are normalised joint targets). holosoma measures entropy in scaled actions (several
  units per joint), so its targets (0 or -|A|/2) are about -1.5 to -2.2 per dimension in our units: -2/dim here.
- Value support [-10, 100], 251 atoms: rewards here are up to 1 per step and not dt-scaled.
- TaskEnv returns no final observation: time-outs bootstrap from the pre-step observation; terminations don't.
- Observation statistics from the rollout, not from replay batches. No torch.compile; losses in float32.
- n-step 1 (holosoma's default everywhere), uniform sampling over the whole buffer.

## Log
- 750e024 keep 41.7 (first run; bar is 69.7): FastSAC, target entropy -2/dim. roll 29, tip 0.2, wobble 67, still 70.
  Peaked at ~9 min (rollout still 0.88) while alpha was ~0.001, then alpha rose 10x to hold entropy at the target
  and success fell to ~0.5: the policy wants less noise than the target allows (noisy joint targets move the arm,
  which loses the rest reward). 8.1 env steps/s (33k transitions/s), 78k updates, 80M transitions in 40 min.
- a9d4221 discard 38.6 (+-13.6): target entropy -3/dim. Same shape: entropy pinned at the target (-18) from ~8 min,
  alpha 0.003-0.005. One seed peaked at 7 min (still 0.94, entropy -26, below the std floor's -21.5: actions
  saturate at the tanh bounds) then fell; the other climbed slowly to roll 0.38. The simulator is 48% of the time.
  Notebook commits made while a run is in flight are lost by the discard's reset: restore the file afterwards.

## Current beliefs
