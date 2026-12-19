# so101-reactive / optim. Focus: separate actor/critic optimisers (own LR bounds, grad clipping), exploration (entropy, action-std floor), failure-weighted scenario sampling

## Log

## Current beliefs
Starting point: main's baseline 50.9. Task notes say action std collapses to ~0.01 within 20 min under the
KL-adaptive LR, and tip is the hard scenario. Plan: (1) separate actor/critic Adam with the KL-adaptive LR on the
actor only, (2) floor on action std, (3) failure-weighted scenario sampling (weights from per-scenario success EMA).
