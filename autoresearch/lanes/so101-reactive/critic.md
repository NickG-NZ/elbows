# so101-reactive / critic. Focus: asymmetric critic on the critic observation (exact object state, scenario label), bigger than the actor, per-scenario value heads, advantages normalised across scenarios.

## Log
- 11ef365 infra x2: baseline. Modal "Jwt is expired", then "Function call was cancelled"; every lane hit INFRA at the same times. Using main's baseline (50.9) as reference.
- fe6526b keep* 32.9: asymmetric critic 512x512x256 on the critic obs, shared optimiser. KEEP only because the lane was empty; 18 below main's baseline. roll 46.7, tip 0.2 (fell 88%), wobble 34.7, still 50.2. Full 229 iters. Suspect the shared KL-adaptive lr (~3e-3) is too high for a 3-layer 512 critic, or the critic overfits privileged scenario info.

- 94bc02f keep 53.5: baseline rerun (symmetric 256x256 critic, i.e. reverting the asym critic). roll 46.6, tip 1.1 (fell 87%), wobble 73.6, still 92.7, false intervention 1.8. 280 iters vs 229 for the asym critic (bigger critic costs ~20% throughput).


### Protocol change (2026-12-18)
Proxy is now 40 min x 2 seeds (min_improvement 1.5); the ledger only compares same budget/seeds. Measured baseline:
20 min x 4 seeds 50.4 +- 2.5; 40 min x 3 seeds 59.9 +- 0.2. The 20-min results above are not comparable. Bar: 59.9.
The first run at the new setting will say KEEP regardless: treat it as kept only if it beats 61.4, else revert
train.py to main's and commit.
- 93cd1bb not-kept 60.5 +- 0.4 (40 min x 2, task v1): asym critic 512x512x256 on critic obs + own Adam 3e-4 + own grad clip. vs bar 59.9: +0.6, below 61.4, reverted. roll 64.4, tip 1.5 (fell 86.6%), wobble 80.2, still 96.0, false int 1.3. 461 iters. Fixing the optimiser removed the 20-min wobble/still collapse; the asym critic is roughly neutral and does nothing for tip. (Size lane: 62.96 with bigger nets.)

### Task version 2 (2026-12-19)
Tipping objects no longer lean away from the arm, standing objects must stay within 70 deg of vertical, bases stay on
the table, smaller wobbles. Scripted expert: propping with an open gripper works, closing loses catches. Results
above are v1 and not comparable. Waiting for the new v2 baseline bar.

### Task v2 bar: baseline 64.13 +- 1.06 (4 seeds x 40 min; roll 63.5, tip 5.9, wobble 89.8, still 97.4). Keep only > 65.6.
- 2694ea3 not-kept 62.3 +- 0.1 (v2): per-scenario advantage normalisation (mean 0/std 1 per scenario per minibatch), baseline nets. roll 60.4, tip 3.4 (fell 96%!), wobble 88.3, still 97.3. Reverted. Upscaling tip's mostly-noise advantages to unit variance hurts roll and knocks tipping objects over.
- e9467c2 not-kept 64.5 +- 0.5 (v2): per-scenario value heads (4 outputs, true scenario selects), 256x256 symmetric critic. roll 68.0 (+4.5 vs baseline), tip 2.4 (fell 97%), wobble 90.4, still 97.3, false int 0.9. ar said KEEP vs my 62.3, below my 65.6 bar: reverted. Heads help roll; tip remains noise-level.

## Current beliefs
On v1 the asym critic (with its own optimiser) is about neutral (+0.6); tip stays ~1.5%, so value estimation isn't
the bottleneck there: the actor never finds the catch. The critic's privileged info can only help where advantages
are noisy because of hidden state, which is exactly tip (object delay, mass). Next on v2, in order: per-scenario
advantage normalisation (tip/roll advantages currently dominated by the 0.4/0.4 training shares and reward scales,
cheap, no throughput cost); per-scenario value heads on the asym critic; combine with the size lane's bigger nets
if it holds up.
