# so101-righting / dapg. Focus: bootstrap multi-shape righting with DAPG (set use_dapg=True first, then improve expert.py demos across all 5 shapes + BC/critic-warmup/fade schedule in train.py)

## Log
- cce26b40 keep 1.47: baseline (scratch PPO, use_dapg=False). cyl=0.0 box=0.0 cup=5.0 mug=2.4 bottle=0.0, standing_free=21.4% (arm/object still moving or tilted); curves seed0: 10m 1.3 -> 20m 6.6 -> 30m 1.3, seed1: 10m 0.4 -> 20m 1.9 -> 30m 1.8. Confirms scratch PPO struggles badly to bootstrap grasping & righting across all 5 shapes.
- b0dac19b discard 2.10 (+0.63): Enable DAPG (use_dapg=True) with default expert.py & train.py. cyl=0.0 box=0.0 cup=7.1 mug=3.4 bottle=0.0, standing_free=11.1%; curves seed0: 10m 0.0 -> 20m 1.4 -> 30m 1.9, seed1: 10m 0.3 -> 20m 2.7 -> 30m 2.5. HUGE diagnostic findings: (1) Zero-shot BC gets 0% even on bottle because copying `previous_action` (obs[12:18]) achieves MSE=0.00017 (causal confusion) + 128 demos are sparse/unbalanced (0% cyl, ~60% bottle); (2) `dapg_init_log_std=-2.1` (std=0.12) + `desired_kl=0.005` + `bc_w=2.0` slammed `actor_lr` down to 1e-5 at iter 20 and kept std frozen at 0.12 for all 545 iters, starving RL.

## Current beliefs
Baseline scratch PPO gets only 1.47 righting_score (0% on cylinder, box, bottle; tiny cup/mug). Next step is enabling DAPG (`use_dapg=True`) with the default expert.py to establish the DAPG baseline, then drastically improving `expert.py` demo quality/balance across all 5 shapes (including smooth cylinders, cup body/rim, mug handle, box, and bottle) and tuning DAPG BC/warmup/fade/RL in `train.py`.
