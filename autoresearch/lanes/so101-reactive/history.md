# so101-reactive / history. Focus: observation history for the actor (stack ~10 steps / 0.2 s, or a small temporal encoder); clear history on reset

## Log
- 5920fb9 keep 42.0 (lane first; main baseline 50.9): stack 10 obs for actor+critic. roll 25, tip 1.8, wobble 62, still 79. 251 iters in 20 min. Worse than main baseline; kept only because lane had no runs (two INFRA baselines: laptop sleep)

## Current beliefs
Object state is delayed 20-80 ms and joints are noisy; the policy observation already includes object velocity, so
history should mainly help estimate delay, servo lag and tipping dynamics (angular acceleration).
