# so101-reactive / history. Focus: observation history for the actor (stack ~10 steps / 0.2 s, or a small temporal encoder); clear history on reset

## Log

## Current beliefs
Object state is delayed 20-80 ms and joints are noisy; the policy observation already includes object velocity, so
history should mainly help estimate delay, servo lag and tipping dynamics (angular acceleration).
