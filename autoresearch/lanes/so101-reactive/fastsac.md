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

## Current beliefs
