# so101-reactive / size. Focus: network size between 256x256 (~0.1M params) and ~5M: width, depth, SiLU vs ELU, layer norm, lower actor LR for bigger nets

## Log
- 11ef365f infra: baseline. Modal `AuthError('Jwt is expired')` mid-run (~20 min in).
- 7fd19be4 infra: baseline retry. Modal `RemoteError('Function call was cancelled by user or a failure.')`.
  Every lane's runs since 21:14 ended INFRA too (history, optim, critic, size): Modal auth/infra is down for all
  lanes, not this lane's code. Paused until a human fixes Modal credentials.

## Planned experiments (in order)
1. hidden 512-512-256 ELU (~0.45M actor+critic): does capacity help tips at all within 20 min?
2. SiLU vs ELU at the best width.
3. LayerNorm after each hidden linear (stabilises bigger nets under a high KL-adaptive LR).
4. 1024-1024-512 (~2.5M) with an actor LR scaled down (separate param groups, actor x0.3).
5. Bigger critic than actor (critic 1024x3, actor 512x3).

## Current beliefs
Nothing measured yet. Main's baseline (256x256 ELU, shared Adam, KL-adaptive LR) scored 50.9.
