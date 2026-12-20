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
- cc58f7f discard 52.1: delta actions + auto alpha, target entropy -2/dim. alpha 0.003-0.005, roll 38: same.
- 0ae8b42 discard 51.5: delta actions + mixed behaviour noise 0.001-0.4 on the deltas. roll 37: same.
- Held arm, 256 worlds: roll success 0.34 / fell 0.59, tip 0.06 / 0.94, wobble 0.94, still 0.98. FastSAC at 54.7
  has roll fell ~0.42: it stops some rolls a held arm doesn't, but doesn't finish them (success needs the object
  at rest and the arm still and touching nothing else).
- 46ed8ce discard 54.6: delta scale 0.1. 426ff49 discard 54.7 (seeds 58.0, 51.5): delta scale 0.05 (first try
  3d89126 lost a seed to a Warp kernel-cache JSON error at env.reset: infra). The scale doesn't matter in 0.05-0.2;
  seeds differ by +-3 at this level.
- f9492a6 keep 57.9 (+-1.9): 3-step returns (on delta scale 0.05). roll 52 (fell 24), tip 2.2, wobble 86, still 91.
  Deterministic roll success still rising at the end (0.50), fell 0.23-0.27.
- 1015f8b keep 59.4 (+-1.5): dead zone 0.1 on the delta output. roll 52, tip 2.0, wobble 88, still 95, false
  interventions 1.7% (was 5.8%). New readout, deterministic rolls at the end: touched 0.94, object at rest
  0.58-0.59, success 0.52-0.56, fell 0.22. The arm reaches nearly every roll and fails to stop ~40% of them; arm
  stillness costs only ~4%.
- 66dc7a9 discard 58.7: 8-step returns without the dead zone (3-step: 57.9). No gain past 3 steps.
- Merged main (learning-curve checkpoints); train.py saves checkpoints from the next run on.
- 79fa72f keep 63.6 (+-5.0; seeds 67.2 and 60.1): actor auxiliary regression of the exact object state, coef 1.
  roll 59, tip 8.8, wobble 90, still 96. Seed 0: roll 66, tip 14.7, curve 57.6/59.6/64.1/67.2 (still rising);
  seed 1: roll 52, tip 3.0, curve 57.7/52.0/47.9/59.4. Seed 0 also kept more policy noise (entropy -10..-17).
- dc38bd6 discard 56.8: batch 32768 x 2 updates per step, no aux (same without: 59.4). Half the env steps (10k)
  and a quarter of the updates (20k): more, smaller updates are better.
- a95cfe3 discard 59.0: auto alpha (target entropy -2/dim) on aux + dead zone. roll 56, tip 2.6, wobble 86, still
  92. Holding more noise doesn't reproduce seed 0 of the aux run; the noise costs wobble/still points.
- d41f567 discard 60.9: batch 4096 x 8 updates per step (13k env steps, 103k updates). roll 54, tip 4.8.
- 07ebca2 discard 60.8: learning rate 1e-3. roll 60, tip 3.8, wobble 86, still 93; curves flat or dipping.
- The best PPO-lane runs (72-73): roll 70-78 (fell 10-16), tip 22-34, wobble ~90, still ~97. We are ~-17 on roll
  and ~-20 on tip. They use gamma 0.98 and an extra training fall penalty (tip-only +10, or 8 for all).
- dc0e648 keep 65.3 (+-0.7; 64.8, 65.8): gamma 0.98. roll 64 (fell 27), tip 9.1, wobble 91, still 98, false
  interventions 0.7%. Curves 57/61/63/64 and 57/63/65/64. Wobble and still are now at the PPO lanes' level.
- 4691cf0 discard 57.5 (63.4, 51.5): extra fall penalty 10 for tips at gamma 0.99. Tips 13.9 in one seed, the
  other lost wobble/still.
- a5c339a discard 64.3 (63.8, 64.9): gamma 0.97. Same as 0.98 within noise; tip 6.2.
- afdf028 discard 63.6 (68.4, 58.9): extra tip fall penalty 10 at gamma 0.98. tip 16.0 (21.2 and 10.9), but seed 1
  lost roll (49) and some wobble/still. Seed 0's curve 58.5/64.6/65.0/69.4.
- 971d3d7 discard 55.3: delta scale 0.2 with the dead zone (at gamma 0.98, aux, 3-step). roll 38, tip 0.7. Finer
  target changes are better now, the opposite of what faster servo saturation would predict.
- b063767 discard 66.7 (67.5, 65.8): delta scale 0.025. roll 68, tip 11.3. +1.4, under the 1.5 threshold.
- b838bff discard 63.6: delta scale 0.0125. roll 58 (fell 34): too slow. Scale: 0.2 55.3, 0.05 65.3, 0.025 66.7,
  0.0125 63.6.
- 1195c28 discard 65.5 (66.3, 64.8): extra tip fall penalty 5. tip 12.7 (+3.6), roll 62 (-2).
- ef58992 discard 65.5: value support [-10, 55] (returns at gamma 0.98 are <= 50). No change.
- 79c621c discard 63.3 (65.6, 61.0): an actor update with every critic update. 14% fewer steps, no better.
- b4de5c7 discard 66.1 (66.6, 65.5): delta scale 0.025 + extra tip fall penalty 5. roll 67, tip 8.7. +0.8.
- a9c73c9 promote (dc0e648's train.py, 80 min, 3 seeds): 64.8 +- 4.0 (69.5, 62.8, 62.2). roll 61 +- 10, tip 13 +- 5,
  wobble 89, still 96. Curves: seed 0 58/61/64/65/68/69/69/70; seed 1 56/55/54/58/59/63/63/61; seed 2
  56/55/59/56/60/62/61/62. Twice the budget did not raise the mean: the proxy's 65.3 was a favourable seed pair,
  and two of three seeds sit ~8 points under the third at every checkpoint.

## Current beliefs
Final (the task's autoresearch stopped on 2026-12-20, after 33 runs). FastSAC did not reach the bar: lane best
65.3 at the proxy budget (dc0e648) and 64.8 +- 4.0 promoted, against 73.7 for the PPO lanes at 40 min.

What it took to make FastSAC work at all here (41.7 -> 65):
- Target changes instead of absolute joint targets (env action = previous action + scale * output, scale
  0.025-0.05), with a dead zone of 0.1 on the output. In absolute targets the critic has to resolve "the same
  targets as last step" to ~0.003 for the rest reward's still-arm term and never does: the mean policy can't hold
  still, and every such run scored below a held arm (~61). This is the main finding.
- Fixed alpha 0.001. Auto-tuned entropy fights the task (noise moves the arm) at every target tried.
- 3-step returns (+3), the critic lane's auxiliary state regression in the actor (+~2), gamma 0.98 (+~4 over
  0.99 and far tighter seeds).
What did not matter or hurt: bf16 vs float32, mixed FastTD3 behaviour noise, 8-step returns, batch 32768 x 2 or
4096 x 8 instead of 8192 x 4, learning rate 1e-3, an actor update per critic update, the value support's width,
delta scale 0.2 (55) or 0.0125 (64), a tip fall penalty of 5 or 10 (tips +4 to +7, paid for in roll or stability).

Where the gap is: wobble (90) and still (97) match PPO. Roll is 61-68 vs 76: the arm touches ~90% of rolls but
only ~65% end at rest. Tip is 9-13 vs 22-34. Seed variance is large and persistent (seed 0 beats the others in
most runs, by 2-8 points, from the first checkpoints on), so single proxy pairs within ~2 points are not evidence.

What I would try next:
- More seeds per verdict (4) before any more tuning; this lane's +-1.5 threshold is inside its seed spread.
- Why seeds diverge early: log per-seed critic loss, Q and roll object_rest from minute 0; try a longer warm-up
  before the first actor update and a lower initial std, since the split is there by 10 min.
- Roll finishing: the deterministic rolls' touched-but-not-at-rest 25%. An approach-speed term in training, or
  per-scenario gamma (0.99 for rolls) as the critic lane found.
- Throughput: the simulator is ~48% of the time and updates are GPU-bound on the L4; torch.compile for the
  update, a smaller critic (512), or 8192 worlds with 4 updates.
- Tip-heavy scenario shares and a tip curriculum (history lane), now that hold-still is stable.
