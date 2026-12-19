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
- 94fa410 discard 39.0: float32 instead of bf16 autocast (target entropy -2). No effect, and no slower (20k steps).
- 7bb7ae4 keep 45.7 (+-10.4): fixed alpha 0.001 (no auto-tuning), bf16. roll 31, tip 1, wobble 71, still 79. Std
  sits at its floor (entropy -28: some action dims also saturate at the tanh bounds). Rollout roll success still
  plateaus at ~0.3 from 10 min on.
- Runs may overlap: `ar run` snapshots the commit and bundle at launch, so the next commit can be made ~2 min later.
- 13ed421 discard 43.0: gamma 0.97 (holosoma's default) on fixed alpha. One seed sat at zero success for 20 min.
  Adds 256 deterministic worlds (the actor's mean): their success matches the exploring worlds', so at the std
  floor it is the mean policy itself that fails to hold still, not the noise.
- A held arm (zero change of targets, 64 worlds locally): roll 0.35, tip 0.15, wobble 0.95, still 1.0, about 61.
  Every run above is worse than doing nothing. The ready pose is not action 0 (it is ~[.05,-.28,.11,.78,-.07,-.19]).
- 7712042 discard 8.8: FastTD3's mixed noise (std 0.001-0.4 per episode) added to absolute targets in the behaviour
  policy. Deterministic worlds learn to hold still by ~13 min (still 0.7-0.8), then lose it (0.1-0.2).
- fbc9e35 keep 54.7 (+-0.5): delta actions, env action = previous action + 0.2 * actor output. roll 37, tip 1.5,
  wobble 88, still 92. Holds still within 5 min and stays there, seeds agree. Still no interception (roll 0.33 ->
  0.40 over the run), and still below the held arm.

## Current beliefs
After 7 runs (best 54.7 vs the 69.7 bar; a held arm is ~61). In absolute joint targets the critic has to resolve a
ridge ~0.003 wide around "same targets as last step" (the rest reward needs arm speed < 0.2 rad/s), and it can't:
the mean policy never holds still reliably, whatever the entropy setting, precision or discount, and broad
behaviour noise makes it worse. With the actor and critic working in target changes, holding still is output 0 and
is learned at once and stably. What is missing now is interception: with a fixed tiny alpha the std falls to its
floor everywhere within minutes, so nothing explores in the roll and tip scenarios. Next: auto-tuned alpha again
(in delta space the entropy target can be met by noise where it costs nothing, i.e. before an interception), and
mixed behaviour noise on the deltas (a random walk in targets). Then n-step returns, more worlds, the critic
lane's auxiliary loss.
