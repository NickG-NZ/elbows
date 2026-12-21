# so101-righting / dapg. Focus: bootstrap multi-shape righting with DAPG (set use_dapg=True first, then improve expert.py demos across all 5 shapes + BC/critic-warmup/fade schedule in train.py)

## Log
- cce26b40 keep 1.47: baseline (scratch PPO, use_dapg=False). cyl=0.0 box=0.0 cup=5.0 mug=2.4 bottle=0.0, standing_free=21.4% (arm/object still moving or tilted); curves seed0: 10m 1.3 -> 20m 6.6 -> 30m 1.3, seed1: 10m 0.4 -> 20m 1.9 -> 30m 1.8. Confirms scratch PPO struggles badly to bootstrap grasping & righting across all 5 shapes.

## Current beliefs
Baseline scratch PPO gets only 1.47 righting_score (0% on cylinder, box, bottle; tiny cup/mug). Next step is enabling DAPG (`use_dapg=True`) with the default expert.py to establish the DAPG baseline, then drastically improving `expert.py` demo quality/balance across all 5 shapes (including smooth cylinders, cup body/rim, mug handle, box, and bottle) and tuning DAPG BC/warmup/fade/RL in `train.py`.
