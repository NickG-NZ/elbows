# so101-reactive / size. Focus: network size between 256x256 (~0.1M params) and ~5M: width, depth, SiLU vs ELU, layer norm, lower actor LR for bigger nets

## Log
- 11ef365f, 7fd19be4 infra: baseline. Modal runs were cancelled whenever the launching laptop slept (fixed on main:
  detached Modal runs; merged).
- 3892587f keep* 45.5: hidden 512-512-256 ELU (actor and critic). *Kept only because the lane had no reference yet;
  it is 5.4 below main's baseline (50.9). roll 37.2, tip 0.4 (fell 88), wobble 56.4, still 88.2, false int. 2.1.
  198 iterations (104M steps) in 20 min; action std 0.33 -> 0.16, not collapsed. Rolls hurt most: bigger net learns
  slower in this budget.
- c07b3018 keep 50.6 (+5.1): baseline reference (main's 256x256 ELU). roll 41.0, tip 2.2 (fell 86), wobble 68.0,
  still 91.2, false int. 2.4. 276 iterations in 20 min vs 198 for 512-512-256: the bigger net costs ~28% throughput
  (update time, not sim), which alone explains much of its deficit at a fixed 20-min budget.

## Noise (paused here)
An unmodified baseline rerun elsewhere scored 38.6 against 50.9 the first time: single-seed 20-min proxy runs vary
~12 points run to run, far above min_improvement (2.0). So neither verdict above is trustworthy: 512-512-256 at
45.5 vs baseline 50.6 is inside the noise. Paused on the launcher's instruction until the task gets more seeds per
run and a new noise floor.

## New protocol (resumed)
Measured noise: 20 min x 4 seeds 50.4 +- 2.5; 40 min x 3 seeds 59.9 +- 0.2. Proxy is now 40 min x 2 seeds (parallel),
min_improvement 1.5, and the ledger compares only runs at the same budget and seeds. The 20-min results above are not
comparable. Bar: the baseline's 59.9. My lane's first run at the new setting says KEEP regardless: I treat it as kept
only if it beats 61.4, else revert train.py to main's baseline and commit.

## Log, 40 min x 2 seeds (task v1)
- ea371935 keep 62.96 +- 2.25 (+3.1 over baseline 59.9; bar 61.4): hidden 512-512-256 ELU actor+critic. roll 74.4,
  tip 2.5 (fell 86), wobble 78.8, still 96.2, false int. 2.0. ~400 iterations per seed in 40 min. With a 40-min
  budget the bigger net's throughput cost is outweighed: gains in rolls and wobbles; tips still unsolved. Global best
  on v1. Task v2 then changed scenarios (tips no longer lean away, 70 deg standing limit, smaller wobbles), so this
  must be re-measured against the v2 baseline.

## Task v2 (40 min x 2 seeds)
Baseline v2: 64.13 +- 1.06 (4 seeds): roll 63.5, tip 5.9 +- 4.8, wobble 89.8, still 97.4, false int. 1.3%. Bar: keep
only above 65.6. Other lanes on v1 vs 59.9: asym 512 critic 60.5 (noise), 10-step history 57.7, separate optimisers
54.5. Size 512-512-256 (63.0) was the only clear v1 gain.

- df099cda keep 67.15 +- 0.44 (+3.0 over 64.13; bar 65.6): hidden 512-512-256 ELU actor+critic. roll 75.6 (vs 63.5),
  tip 5.1 (fell 94), wobble 90.3, still 97.6, false int. 0.9. ~390 iterations per seed. The gain is all rolls; tips
  unchanged. New lane bar: 68.6.

- 8a3e637c discard 53.23 +- 1.05: hidden 1024-1024-512 ELU (~3.3M). Only ~215 iterations per seed (vs ~390): the
  PPO update dominates at this size and the policy is undertrained (roll 48, still 87, std still 0.12). Size is
  compute-bound here: need cheaper updates (TF32/bf16 matmuls, fewer epochs) before going past ~0.5M. (Reverted by
  a new commit instead of reset --hard: notebook commits after the kept one were already pushed.)

- dfd6d1d4 discard 68.45 +- 1.56 (+1.3): TF32 matmuls in training. ~459 iterations per seed vs ~390 (+18%); tip
  10.2 +- 7.0 (noisy), others unchanged. A near-miss: worth combining with a bigger net later. Implied cost per
  iteration: ~4 s rollout/sim (fixed) + ~2.1 s update at 512 (fp32), ~1.2 s with TF32.

- ac07387d discard 64.95 +- 3.66: SiLU instead of ELU at 512-512-256. roll 64.1 +- 11.3 (one seed collapsed on
  rolls), tip 9.4, wobble 89.4, still 96.8. Same throughput. ELU stays.

- ed676a47 discard 67.91 +- 0.18 (+0.8): LayerNorm after each hidden linear (512-512-256 ELU). tip 9.9 +- 0.4 (vs
  5.1), roll 73.3, wobble 90.8, still 97.6. ~348 iterations per seed (-12%); std reached 0.08 by iter 200 (faster
  collapse). Tips consistently better on both seeds.

### Beliefs after 5 v2 experiments
512-512-256 ELU (~0.45M) is a clear gain over 256x256 (+3, all in rolls). Past that the 40-min budget binds: each
iteration is ~4 s of rollout plus an update that grows with size, so 1024-wide (~3.3M) halves iterations and loses
badly. TF32 (+18% iterations) and LayerNorm (tips 5 -> 10) are each +1 near-misses; SiLU hurt (roll instability).
Next: TF32 + LayerNorm together; then a lower actor LR at 512; then 768-wide with TF32+LN.

- b947631c discard 67.14 +- 0.37 (+0.0): TF32 + LayerNorm at 512-512-256. tip 10.1 (LN's tip gain holds), roll 71.5
  (lower), ~397 iterations per seed. TF32's extra iterations don't add on top of LN; LN trades rolls for tips.

- de530127 discard 66.08 +- 0.27: desired KL 0.005 (the meaningful "lower actor LR" under the KL-adaptive LR, which
  otherwise undoes an actor LR scale). roll 68.6, tip 7.6. LR settled ~1-3e-4; slower learning loses rolls.
- Sideways (after ~7 v2 runs): all lanes plateau at 67-68 on top of 512-512-256 (critic per-scenario heads 67.26,
  optim std floor 67.16, entropy 0.005 68.36 discard). Tips (5-10%) are everyone's bottleneck.

- 029f4ba5 discard 66.95 +- 0.08: hidden 768-768-384 + TF32 (~1M). Same iterations as 512 (~395) and the same
  scores (roll 74.2, tip 5.4). Width past 512 doesn't help at matched iterations: size has saturated at ~0.45M.

### Beliefs after 8 v2 runs
The size gain is one step: 256x256 -> 512-512-256 (+3, rolls). 768-wide at matched iterations is equal, 1024-wide
undertrained. SiLU, LayerNorm (tips up, rolls down), TF32, lower KL target: all within +-1.5. Tips (5-10%, fell
~90%) are the bottleneck and network size doesn't move them. Next: actor vs critic share of the gain (actor 512,
critic 256x256), then depth at fixed width.

- f506d8eb discard 63.24 +- 0.38: actor 512-512-256, critic 256x256. Back to baseline (roll 60.9, tip 3.7) despite
  ~486 iterations.

- 3bbc6d31 discard 65.14 +- 0.63: actor 256x256, critic 512-512-256. roll 70.4, tip 3.4, ~456 iterations. Between
  the two: actor-only 512 63.2, critic-only 512 65.1, both 67.1. Both contribute; the critic more. The faster
  iterations of a small half don't make up for it.

- c8765657 discard 51.26 +- 1.46: depth 512-512-512-256 (4 layers). roll 31.4 (!), wobble 75.8, still 91.4, tip
  6.4; ~320 iterations. Depth hurts far more than its throughput cost (768-wide at ~395 iterations was fine): deeper
  ELU MLPs optimise worse here. Next: 2 layers (512x512).

- 9eaec46a discard 63.16 +- 0.86: hidden 512x512 (2 layers). ~470 iterations; roll 61.7 +- 4.2, tip 2.5: baseline
  level. Width alone (2 layers) gives nothing; 4 layers is much worse; 3 layers is the sweet spot. Next: is the gain
  the third layer? 256-256-256.

- 17bae961 discard 66.69 +- 0.80 (-0.5): hidden 256-256-256 (~0.15M). ~500 iterations; roll 74.0, tip 5.7, wobble
  89.5, still 97.6: the same as 512-512-256. The size gain is the third layer, not width or parameter count.

### Beliefs after 13 v2 runs
Depth, not width: 2 layers (256 or 512 wide) ~63-64, 3 layers (256, 512 or 768 wide) ~67, 4 layers 51 (rolls
collapse). Width past 256 adds nothing at 3 layers. Both actor and critic benefit from the third layer. Activation
(SiLU), LayerNorm, TF32 and a lower KL target are all within the noise bar. Tips stay at 3-10% whatever the network:
not a capacity problem. Open question: does LayerNorm make 4 layers trainable (deep RL nets usually need it)?

- 0c06b784 discard 68.39 +- 0.15 (+1.24, under the 1.5 bar; highest score of any lane so far): hidden 256x4 +
  LayerNorm. roll 76.2, tip 10.0 (fell 89), wobble 89.8, still 97.5; ~411 iterations. LayerNorm makes depth
  trainable (4 layers: 51.3 without, 68.4 with) and keeps its tip gain without losing rolls. Next: deeper with LN.

- f435294c discard 68.05 +- 0.38: hidden 256x6 + LayerNorm. tip 12.0 (best yet), roll 74.6, ~345 iterations.
  4 -> 6 layers adds nothing net. LN + depth is consistently ~68.0-68.4 (three runs), just under the bar.
- Sideways: critic lane leads at 69.36 (12f34e2f: asymmetric critic on the critic observation + per-scenario value
  heads + actor auxiliary regression of the exact object state). Porting 256x4 + LayerNorm onto it next; the
  comparison that matters is against 69.36.

- 7853265e keep 69.69 +- 0.57 (+2.5 over lane best 67.15; global best): 256x4 + LayerNorm ported onto the critic
  lane's 12f34e2f (asym critic, per-scenario heads, actor aux). roll 78.1, tip 12.7 +- 2.1 (fell 87), wobble 90.4,
  still 97.5, false int. 0.9; ~400 iterations. Only +0.33 over the critic lane's 69.36 alone: within noise, so most
  of the gain is theirs; the LN-deep net at least doesn't hurt there. New lane bar: 71.2.

- de70ebc1 discard 70.31 +- 0.07 (+0.62): critic 512x4 + LN, actor 256x4 + LN (on 69.69). roll 79.4, tip 14.0
  (best yet), wobble 90.6, still 97.3; only ~310 iterations (vs ~400). A bigger critic helps per iteration but costs
  throughput. Next: the same with TF32.

- fc45e07a discard 70.10 +- 1.02: + TF32 on the big critic. ~361 iterations (+15%), roll 80.8, tip 12.4. No gain
  from the extra iterations: iteration count is not the limit at this size.

### Beliefs after 19 v2 runs
Depth matters, width doesn't: 3 layers beat 2; a 4th layer needs LayerNorm, and with it 4-6 layers of 256 are
~68.0-68.4 on the plain PPO setup. On the critic lane's setup (asym critic, per-scenario heads, actor aux), 256x4 LN
gives 69.7 (kept) and a 512x4 LN critic ~70.2 (twice, +0.5, under the bar). Rolls climb (78-81), tips stay at
12-14% (fell ~86%). The bigger networks keep helping a little per iteration; the 40-min budget may hide it (on v1
512-512-256 lost at 20 min and won at 40). Promotion skipped: the new arch lane's first run is this lane best (7853265e) at the 80-min budget, and it owns
bigger architectures at long budgets. This lane stays on the 40-min proxy.

- 87689f6a discard 70.78 +- 0.48 (+1.10): SiLU instead of ELU with LayerNorm (256x4 on lane best). tip 16.0 (best
  yet, fell 83), roll 78.9, wobble 90.7, still 97.6. With LN, SiLU no longer destabilises rolls. Next: combine with
  the 512x4 LN critic (+0.6 twice).

- b03c4778 discard 70.10 +- 0.64: SiLU + LN with critic 512x4, actor 256x4. tip 16.1 +- 3.8, roll 76.3 +- 2.5;
  ~318 iterations. The two near-misses don't add. On the asym-critic setup every network variant lands 69.7-70.8.

- 86254be7 discard 69.75 +- 0.05: SiLU + LN, actor 512x4, critic 256x4. roll 76.6, tip 14.4; ~310 iterations.
  Actor width doesn't help either.

### Beliefs after 24 v2 runs
On the asym-critic setup the network is no longer the bottleneck: wider actor, wider critic, SiLU, TF32 and their
combinations all land 69.7-70.8 (best SiLU+LN 70.8, tips 16). The history lane's gamma 0.98 gave 71.0 with tips 24:
the reward horizon matters more than capacity. Next: port gamma 0.98 onto the 256x4 LN lane best; then SiLU+LN on
top if it holds.

- 0439b52c discard 70.84 +- 0.21 (+1.15): gamma 0.98 on 256x4 LN lane best. tip 18.9 (fell 80), roll 77.5, wobble
  89.4, still 97.5. Not better than the history lane's gamma 0.98 on plain 512-512-256 (71.0, tips 24): the LN-deep
  net adds nothing once the horizon is fixed.

- b9717a08 discard 69.51 +- 0.47: 256-256-256 on the history lane's best (b582eb5e: gamma 0.98, asym critic,
  per-scenario heads, actor aux; 71.0 at 512-512-256). roll 73.5, tip 18.0 (vs 24); ~510 iterations. Unlike plain
  PPO, on the stronger setup width helps (-1.5 when halved). Next: wider (768-768-384 + TF32) on the same base.

- bda9acc7 discard 70.74 +- 0.21: 768-768-384 + TF32 on the history lane's best. tip 22.1, roll 74.2; ~368
  iterations. No better than 512-512-256 there (71.0): 512-512-256 is the sweet spot on the frontier too (256-wide
  -1.5, 768-wide -0.3).

- 656482d: checkpoint saving every AR_CHECKPOINT_MIN minutes (plumbing, no behaviour change).
- 1a7d988: ported the critic lane's best a8b14fed (71.28: gamma 0.98, MLP aux head on current + future state,
  512-512-256) with checkpoint saving, as the base for size experiments on the frontier.

- 9ba4ba87 discard 70.86 +- 1.24: LayerNorm in 512-512-256 on the critic lane's best a8b14fed (71.28). tip 22.3,
  roll 74.7 +- 3.5; ~330 iterations (-15%). Curve (both seeds): 10m ~61, 20m ~62, 30m ~69, 40m ~71: still rising.
  LN doesn't help on the frontier.

### Beliefs after 29 v2 runs (size lane summary)
- 3 hidden layers beat 2; a 4th needs LayerNorm. Width: 256 is enough on plain PPO, but on the frontier (asym
  critic, aux, gamma 0.98) 512-512-256 beats both 256-256-256 (-1.5) and 768-768-384 (-0.3).
- At 40 min every larger, deeper or normalised variant on the frontier lands within ~1 of 512-512-256: the network
  is not the bottleneck there. Rewards/horizon (gamma) and representation (aux) moved tips; size didn't.
- Curves still rise at 40 min, so larger networks belong to the arch lane's 80-min budget.

- 94f6ca43 keep 71.64 +- 0.44 (+1.95 over lane best 69.69; new lane bar 73.1): aux head 512-512 MLP (was one 256
  layer) on the critic lane's best a8b14fed. tip 24.3 (fell 75; lane best), roll 75.9, wobble 88.9, still 97.4.
  Only +0.36 over a8b14fed itself (71.28): within noise, mostly the critic lane's gain. Curve: 10m ~47, 20m ~49,
  30m ~66, 40m 71.6: slower start than the LN variant (~61 at 10m), steep rise at the end, so it may gain more
  with a longer budget.

- f7e50947 discard 67.92 +- 3.37: aux head 512-512 MLP on the history lane's best 36bd0bc7 (72.7: gamma 0.98, tip
  fall penalty, linear aux). tip 31.3 (best of any run, fell 66) but roll 63.2 +- 5.6, wobble 83.2, still 93.9.
  Curve 10m ~54, 20m ~51, 30m ~58, 40m ~68: rising steeply, undertrained. The big aux head trades early learning of
  rolls/wobbles for tips; a long-budget (arch lane) question. Next: intermediate aux head (256-256).

- ce1d10d9 discard 72.44 +- 1.16 (-0.3 vs its base 72.7): aux head 256-256 MLP on the history lane's best. tip 35.1,
  roll 69.5: the same as the base (tip 33.6, roll 70.3), so no effect. Curve 10m ~54, 20m ~58, 30m ~63, 40m ~72.
- Next: port my one kept change (aux head 512-512, +0.36 on a8b14fed) onto the critic lane's new best 0e5b814b (72.9:
  per-scenario gamma .99/.97/.98/.98 + fall penalty 8).

- e7c59223 discard 71.25 +- 0.55 (-1.7 vs its base 72.9): aux head 512-512 MLP on the critic lane's best 0e5b814b.
  roll 72.7 (base 76.7), tip 26.6 (base 27.7). Curve dips mid-run (seed 0: 57 -> 40 -> 56 -> 70) and only recovers
  in the last 10 min. So the earlier "keep" of this change (+0.36 on a8b14fed) was noise: on three bases the big aux
  head is +0.4, -4.8, -1.7. It slows learning; not worth having. Lane best 94f6ca43 (71.64) is effectively the
  critic lane's a8b14fed.

### Beliefs after 33 v2 runs
Nothing about network size beats 512-512-256 at 40 min on the frontier: width (256, 768), LayerNorm, deeper/bigger
aux heads all lose or tie. All curves are still climbing steeply at 40 min (often +8-15 in the last 10 min), so
runs are update-limited: throughput is the one size-related lever left. Next: TF32 on the global best (+15%
iterations for free on plain PPO).

- 44be64ac discard 73.07 +- 0.84 (+1.43 vs lane best, under the bar; +0.16 vs its base 72.9): TF32 on the critic
  lane's best 0e5b814b. ~431 iterations (vs ~370 est.); roll 77.5, tip 28.8. Curve reaches ~71 by 30 min (base-like
  runs get there at 40). The highest 40-min score of any lane, but not a significant gain: TF32 is free speed,
  neutral on the score (third time: +1.3, 0.0, +0.2). Worth adopting as plumbing by whoever merges.
- Next: spend TF32's speed on the critic (1024-512-256 on the privileged observation), actor unchanged.

- 1558fffa keep 73.72 +- 0.00 (+2.08 over lane best 71.64; global best; new lane bar 75.2): critic 1024-512-256
  (actor 512-512-256) + TF32 on the critic lane's best 0e5b814b. roll 78.5, tip 28.5 (fell 70), wobble 90.4, still
  97.5, false int. 1.0; ~408 iterations. Honest size of the effect: +0.8 over its base (72.9) and +0.65 over TF32
  alone (73.07), both inside the 1.5 noise bar; the two seeds agree to 0.01. Consistent with earlier: a bigger
  critic was +0.6 twice on the 69.7 base. Small but repeatable gain from critic capacity.
- Next: a bigger critic still (1024-1024-512) on this.

- 21877a87 discard 72.63 +- 0.18 (-1.1): critic 1024-1024-512 + TF32. ~360 iterations (-12%); roll 75.3, tip 28.1.
  Curve at 30 min ~62 vs ~68 for 1024-512-256: slower, same shape. The critic's useful size at 40 min is
  1024-512-256; more costs iterations.
- Next: promote the lane best 1558fffa (80 min x 3 seeds), since it is the global best and its margin is small.

- PROMOTE 1558fffa (run 20261220-020650-bfc907, 80 min x 3 seeds): 73.58 +- 0.21. roll 81.3, tip 25.4 (fell 73.5),
  wobble 90.0, still 97.6, false int. 1.0; ~815 iterations. Curves: 40m 71.5/73.6/73.4, 50m 73.0/73.4/71.7,
  80m 72.5/74.0/71.2 (checkpoint evals). Doubling the budget adds nothing: 73.72 at 40 min, 73.58 at 80. Rolls
  gain (+2.8) and tips lose (-3.1), so the policy plateaus near 73.5 from ~45 min on. The arch lane's 74.40 for the
  history best at 80 min x 2 is within a point. This recipe is not update-limited after 40 min, contrary to what I
  believed from the 40-min curves.
- STOPPED: autoresearch on this task was stopped by the launcher after this run. No further runs or claims.


## Planned experiments (early, superseded by the log above)
1. Re-test 512-512-256 against the multi-seed baseline; if equal or better at matched steps, the throughput loss is
   the cost to beat (e.g. fewer epochs or bigger minibatches for bigger nets).
2. SiLU vs ELU at 256x256 (free: no throughput cost).
3. LayerNorm after each hidden linear.
4. 1024-1024-512 (~2.5M) with the actor LR scaled down (separate param groups, actor x0.3). Draft code with
   configurable activation/LayerNorm/actor-critic sizes/actor LR scale is ready.
5. Bigger critic than actor (critic 1024x3, actor 256x2): critic capacity without slowing the actor.

## Current beliefs
Too noisy to conclude anything. Tips are the hard part (2% score, ~86% fall) whatever the size; rolls ~40%,
still ~90%. The 512-512-256 net trained 28% fewer iterations, so size experiments must account for throughput.

## Final beliefs (lane stopped 2026-12-20)
Lane best and promoted result: 1558fffa = critic lane's 0e5b814b + critic 1024-512-256 + TF32; 73.72 +- 0.00 at
40 min x 2, 73.58 +- 0.21 at 80 min x 3. train.py on this branch is that commit's.

- Network size is not what limits this task. From 256x256 (64.1) the only size change that clearly paid was a
  third hidden layer (+3.0, 512-512-256 or 256-256-256 alike). Everything after that is inside the 1.5 noise bar.
- Actor: 512-512-256 ELU is enough. Wider (768, 1024) loses iterations and scores the same or worse; 2 layers are
  worse; 4+ layers without LayerNorm collapse (51) and with LayerNorm only match 3 layers.
- Critic: 1024-512-256 on the privileged observation was +0.6 to +0.8 three times over, never significant alone.
  1024-1024-512 is worse at 40 min. A critic smaller than the actor hurts (-4).
- SiLU: no gain over ELU, less stable on rolls without LayerNorm. LayerNorm: neutral at 3 layers, required at 4+.
- Lower KL target / lower LR for bigger nets: no help (desired KL 0.005: -1). I never ran a separate actor LR
  scale; the bigger nets failed on throughput, not instability, so I expect little from it.
- TF32 matmuls: +15-18% iterations, score-neutral (+1.3, 0.0, +0.2). Free; adopt as plumbing.
- A bigger aux head (512-512, 256-256) is noise; my one "keep" of it (94f6ca43) did not replicate on two bases.
- The 80-min promotion shows a plateau near 73.5 from ~45 min. More training time, and so more capacity, will not
  move this recipe. The score is capped by tips: 25-30 with ~70% falling, against 80-97 on the other scenarios.
  Tips moved with gamma, fall penalties and the aux target (other lanes), never with capacity.
- Method note: at 2 seeds the std is often tiny while repeats on different bases differ by 1-2 points; only
  effects seen on two or more bases deserve belief.

## What I would try next
1. Merge candidate: 1558fffa (or 0e5b814b plus TF32 only; the wider critic is optional at +0.7).
2. Tips, not size: the tip-only fall penalty from the history lane (36bd0bc7) on top of 1558fffa; these two bests
   were never combined. Then reward/curriculum for the propping behaviour NOTES describes.
3. Since the plateau arrives at ~45 min, trade speed for sample quality: longer rollouts (64 steps) or more
   minibatches with the wider critic, and an entropy/noise floor late in training (tips regress from 40 to 80 min
   while rolls improve, which looks like forgetting, so also try a per-scenario sampling weight favouring tips).
4. Size only where it could matter: a larger actor together with observation history (the history lane's input is
   bigger than what 512-512-256 was sized for), at the 80-min long profile, with TF32.
5. Not worth repeating: SiLU, LayerNorm at 3 layers, actors wider than 512, critics above 1024-512-256, bigger
   aux heads.
