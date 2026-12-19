# so101-reactive / critic. Focus: asymmetric critic on the critic observation (exact object state, scenario label), bigger than the actor, per-scenario value heads, advantages normalised across scenarios.

## Log
- 11ef365 infra x2: baseline. Modal "Jwt is expired", then "Function call was cancelled"; every lane hit INFRA at the same times. Using main's baseline (50.9) as reference.

## Current beliefs
Main baseline 50.9. Plan: (1) critic on the "critic" observation, bigger; (2) separate critic optimiser;
(3) per-scenario value heads; (4) per-scenario advantage normalisation.
