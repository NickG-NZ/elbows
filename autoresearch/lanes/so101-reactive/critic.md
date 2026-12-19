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

## Current beliefs
Noise: unmodified baseline single-seed proxy runs scored 50.9 (main), 53.5 (this lane) and 38.6 (another lane), so
run-to-run spread is ~12-15 points and one-seed keep/discard decisions are unreliable. PAUSED by the launching
session until the task gets more seeds per run and a new noise floor.
What may still be signal: the asym critic (32.9) lost almost all of it on wobble (34.7 vs 73.6) and still (50.2 vs
92.7), with roll the same (46.7 vs 46.6) and tip ~0 in both. Hypothesis: a critic that sees the scenario label values
wobble/still states well regardless of the actor's ambiguity, so its advantages there are low-variance and the shared
KL-adaptive lr (~3e-3, high for a 3x512 critic) plus its 20% throughput cost swamp it. Must re-test with seeds.
Queued (drafted in scratch, not committed): asym critic with its own optimiser (fixed 3e-4, own grad clip);
per-scenario value heads; per-scenario advantage normalisation (eval weights scenarios equally, training 0.4/0.4/0.1/0.1).
