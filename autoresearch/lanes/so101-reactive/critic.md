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
- 5fa47e4 keep 67.3 +- 0.5 (v2): per-scenario value heads + 512-512-256 actor/critic (size lane's net). roll 76.5, tip 4.9 (fell 94.6%), wobble 89.6, still 98.0. Clears 65.6, but equals size lane's 67.1 (roll 75.6, tip 5.1, wobble 90.3, still 97.6): heads add ~nothing once nets are big. 383 iters (vs ~545 at 256x256).
- c47ae5d discard 68.1 +- 0.4 (+0.9): asym critic (critic obs, own running norm) + heads, 512-512-256, shared optimiser. roll 79.6 (+3.1), tip 6.2, wobble 89.2, still 97.4. Consistent small roll gain; below the 1.5 floor.
- a1cefd2 discard 67.1 +- 0.5 (-0.2): per-scenario PopArt on the value heads (normalised targets, output-preserving head rescale), 512 sym critic. roll 75.0 (-1.5), tip 6.8 (+1.9, fell 92.7%), wobble 89.3, still 97.1.
- 09220d0 discard 67.4 +- 0.9 (+0.2): asym critic obs + PopArt heads combined. roll 77.6, tip 5.0, wobble 90.0, still 97.0. The near-misses didn't add.
- 1011414 discard 65.6 +- 0.4 (-1.6): asym critic 1024-1024-512 (bigger than the 512-512-256 actor) + heads. 276 iters vs 383 (-28%); roll 71.2 +- 5.1. A bigger critic costs more throughput than it gives.
- f47185f discard 67.1 +- 0.5 (-0.2): GAE lambda 0.98. tip 7.4 (+2.5, best tip so far, fell 91.8%), roll 75.2 (-1.3), wobble 88.3, still 97.5. Same tip-up/roll-down trade as PopArt.
- b98125c discard 64.4 +- 1.0 (-2.9): train on equal scenario weights (eval's) instead of 0.4/0.4/0.1/0.1. roll 66.6 (-10), tip 3.0, wobble 90.4 (+0.8), still 97.6 (~0). Wobble/still gaps aren't about sample share; roll needs its samples. (Reverted with git revert since it was pushed.)
- discard 64.1 +- 0.9 (-3.2): aux scenario classification only (CE), coef 0.1. roll 63.9 +- 3.9, tip 7.0 +- 3.2, wobble 88.1. The scenario CE hurts roll; the state regression is the likelier tip helper.
- discard 68.2 +- 2.0 (+0.9; seeds 66.8/69.6): aux exact object state regression only, coef 0.1. roll 77.2, tip 8.4 +- 5.2 (fell 90.9%), wobble 89.8, still 97.4. Best of my runs with asym (68.1); dropping the scenario CE removed the roll cost.
- 12f34e2 KEEP 69.4 +- 0.6 (+2.1; seeds 69.8/68.9): asym critic on the critic obs + actor aux exact object state regression (coef 0.1), 512-512-256 + per-scenario heads. roll 79.9, tip 10.7 +- 3.2 (fell 88.7%), wobble 89.3, still 97.5, false int 0.8. New global best. Privileged info on both sides: the critic for roll, the actor's representation for tip.
- b860a43 discard 68.9 +- 0.5 (-0.4): aux targets + true half-extents and mass (19). roll 76.9, tip 10.5, wobble 90.4, still 97.9. Size/mass add nothing.
- 726a3f3 discard 68.9 +- 0.9 (-0.4): aux + exact object state 10 steps ahead (masked at episode ends). tip 12.9 +- 2.0 (best yet, fell 86.1%), roll 75.0 (-4.9), wobble 91.0, still 96.9. (First attempt REJECTED: main changed the task hash; merged main and reran.) Same tip-up/roll-down trade as the stronger aux.
- 5a577e7 discard 70.0 +- 0.6 (+0.6; seeds 69.6/70.4): aux current + future (+10) state through an MLP aux head (256 ELU) instead of linear. roll 80.3 (recovered), tip 12.0 (fell 87.2%), wobble 89.8, still 97.9, false int 0.7. Highest score in the ledger but under the floor. The MLP head removes the roll cost of the stronger aux.
- c1e5966 discard 69.4 +- 0.5 (+0.1): same with aux coef 0.2. roll 77.7, tip 11.7, wobble 90.5, still 97.8. More aux weight doesn't help even with the MLP head.
- 0ba60de promote 69.92 +- 0.69 (80 min x 3, train.py = 12f34e2). roll 81.7, tip 9.8, wobble 90.4, still 97.8. Doubling the time adds only ~0.5 over the proxy, so compute isn't what binds. Tip equals the held arm's floor (5-15%), so the room left is roll and wobble (held arm ~99, policy ~90).
- fde7964 discard 67.3 +- 0.2: training mix roll .45 / tip .25 / wobble .2 / still .1. tip 3.1 (the policy does lift tip above the floor), wobble 90.1 (unchanged at double weight: wobble failures aren't for lack of samples).
- a8b14fe KEEP 71.28 +- 0.13: gamma 0.98 (history lane's find, 71.0 on 12f34e2) + MLP aux head on current + future object state. roll 73.7, tip 23.4, wobble 90.2, still 97.8. gamma 0.98 trades roll (80 -> 74) for tip (10 -> 23).
- 41ee9aa discard 71.89 +- 1.37 (+0.6): per-scenario discount roll 0.99, others 0.98, on a8b14fe. roll 79.5, tip 20.9, wobble 89.6, still 97.6. Most of roll comes back and most of tip stays; noisy (one seed higher).
- e63d061 discard 72.25 +- 0.47 (+1.0): per-scenario discount roll 0.99, tip 0.97, others 0.98. roll 78.6, tip 22.0, wobble 90.8, still 97.7. Curve (seed 0/1): 10m 51.6/46.5, 20m 58.5/44.6, 30m 67.2/60.6, 40m 72.1/70.5, still rising.
- 3f2bc79 discard 71.74 +- 0.47: + 3 extra critic-only epochs (own Adam, lr 5e-4). 332 vs ~385 iterations; roll 78.1, tip 22.0, wobble 89.3. No gain from fitting the critic harder. Curve: 10m 45.6/45.1, 20m 45.9/44.1, 30m 65.4/58.9, 40m 72.0/71.9.
- 0e5b814 KEEP 72.91 +- 0.19 (+1.63): per-scenario discount roll .99 / tip .97 / others .98 + training fall penalty 8 (history lane's 72.4 at 0.98). roll 76.7, tip 27.7, wobble 89.9, still 97.3, fi 1.0. Curve: 10m 45.5/49.8, 20m 50.4/46.3, 30m 64.8/62.0, 40m 74.1/71.8.
- 3f5b608 discard 71.74 +- 0.37: roll discount 0.995 on 0e5b814. roll 74.4 (76.7), tip 26.4, wobble 90.2, still 96.0. A longer roll horizon hurts roll; 0.99 stays.
- c4413d7 discard 73.25 +- 0.25 (+0.34, under the 1.5 bar; highest score so far): Nick's request, a separate critic network per scenario (4 x 512-512-256 on the critic observation, shared normaliser, routed by the scenario label) instead of one trunk with 4 heads; joint advantage normalisation. roll 78.1 (76.7), tip 28.7 (27.7), wobble 88.6 (89.9), still 97.6, fi 1.7 (1.0). ~370 iterations (routing costs a few %). Curve: 10m 55.7/52.9, 20m 53.6/53.1, 30m 68.7/61.6, 40m 72.1/72.4: ahead of the shared trunk early (10-20 min: ~53-56 vs ~46-50), level by 40. Within noise of the base at the proxy budget; the shared trunk wasn't holding the critic back much.
- 1513dcb discard 71.71 +- 1.05: each scenario's advantages scaled by max(own std, joint std), joint mean. roll 72.7 (76.7), tip 27.6, wobble 89.0, still 97.4. Roll lost, tip unchanged: tip's advantages weren't drowning roll's (roll's may be the large ones). Joint normalisation stays.
- 279262a discard 71.86 +- 0.42: entropy coef 0 on 0e5b814. roll 74.0, tip 26.7, wobble 89.2, still 97.5. Std falls faster (0.105 at 22 min vs 0.13) and the curve is ahead at 30 min (68.0/69.7 vs 62-65), but 40 min ends level (72.1/73.1 on the curve starts): noise decay speeds the middle, not the end.
- 83bf387 discard 72.32 +- 0.07: actor aux also predicts the standardised return (value distillation into the actor trunk). roll 73.7, tip 28.2, wobble 90.1, still 97.3. No gain.
- a87de6f discard 69.43 +- 0.19: separate actor per object group (lying = roll; standing = tip/wobble/still), each 512-512-256 with its own aux head and std; routed in training by the scenario label, at eval by a classifier on the episode's first observation (accuracy 99.98%). roll 65.7 (76.7; fell 10.1, so more reached-but-not-stopped), tip 27.0, wobble 89.5, still 95.4. Each actor learns slower on its share of the data (std 0.085 at 40 min vs 0.056; 349 iterations). Splitting the actor doesn't free rolls: the roll/tip trade isn't interference inside one network.
- NOTE (2026-12-20): merging origin/main at 21844b9 makes tampered() report ['package:elbows_sim/src/elbows_sim']: main's elbows_sim has moved past the so101-reactive lock (commits 15357b9, c78e6c2, b394e7b, 8eb321a touch it). I undid the unpushed merge and keep running on the locked package (tampered() == []); I'm not merging main again until the lock and package agree.
- 8b8c127 promote 74.10 +- 0.67 (80 min x 3; train.py = 0e5b814): roll 81.3 +- 1.7 (fell 7.9), tip 27.5 +- 0.7 (fell 71.3), wobble 89.9, still 97.7, fi 1.0. Curves (3 seeds) reach ~73-74 by 50-60 min and are flat from there (80 min: 73.5/74.5/72.2 on the curve starts). The extra time goes to roll (76.7 at 40 min -> 81.3); tip doesn't move.
- STOPPED (2026-12-20) on Nick's instruction: no further runs or claims.

## Final beliefs
(2026-12-20, 35 v2 runs + 2 promotes) Lane best: 0e5b814, 72.91 +- 0.19 at the proxy (40 min x 2), 74.10 +- 0.67
promoted (80 min x 3). Recipe: PPO, 512-512-256 actor and critic; critic on the "critic" observation with its own
normaliser and one value head per scenario (picked by the true label); the actor's last hidden layer also predicts,
through a one-hidden-layer head, the exact object state now and 10 steps ahead (coef 0.1); discount per scenario
(roll .99, tip .97, wobble/still .98); training fall penalty 8 (evaluated task: 5).
What moved the score, in order found: per-scenario value heads + bigger nets (64 -> 67); asymmetric critic + actor aux
state prediction (-> 69.4; tips 5 -> 11); discount 0.98 (history lane; tips -> 23, rolls 80 -> 74); per-scenario
discount + fall penalty 8 (-> 72.9; tips 28, rolls 77).
Ceilings: tip ~27-28 matches the scripted expert's any-strategy rate and didn't move with time; wobble ~90 and still
~97.5 are untouched objects that don't settle or fall on their own. Roll is the only headroom (81 promoted; catch-roll
alone 83-89): failures are reached-but-not-stopped or fell anyway.
No gain (all within ~1 of the base at the proxy budget): separate critic network per scenario (73.25, faster early,
level at 40 min), critic capacity alone, extra critic epochs, PopArt, per-scenario advantage normalisation or scaling
(both cost roll), lambda 0.98, roll discount .995, entropy 0 (faster middle, same end), return-prediction aux,
scenario-classification aux, larger aux weight, changed training shares (less tip share -> tips collapse), separate
actors per object group (69.4: each learns slower, and rolls aren't freed, so the roll/tip trade is not interference
inside one network). Learning is noise-limited early (training success 0 until action std < 0.1, ~30 min) and the
curve is flat by ~60 min.
Open issue: main's elbows_sim is past the task lock (tampered() fails after merging 21844b9); this branch stays on
the locked package and has not merged main since.

## What I would try next
- Roll, directly: log the roll failure split (reached-not-stopped vs fell) per object kind and speed, then shape
  training for it: a roll-only stop bonus or a roll-only smaller fall penalty (5) alongside tip's 8+.
- Separate critics per scenario + the size lane's 1024-512-256 critic and TF32 at the promote budget: both were small
  positives at 40 min, and promote separates +1 effects better than the proxy's noise.
- Entropy 0 (or a std schedule tied to the budget) with the promote budget: it reached the 40-min level ~8 min sooner.
- Tips beyond 28%: the expert says catchable tips are those falling toward the arm; a ready pose or larger start
  distance range is a task change, not a train.py one.
