# so101-reactive: task notes

Read alongside `autoresearch/program.md`. Humans own this file.

## The task
- One policy for an SO-101 arm and one object per episode: stop rolling cylinders and spheres before they leave the
  table, catch tipping poles, bottles and blocks before they hit it (or prop or hold them), and leave wobbling objects
  that settle on their own, and objects at rest, alone. No task label or goal is observed: the policy must tell from
  the object's state whether its motion needs a response. Simulator: elbows_sim's `so101_reactive` on MuJoCo Warp
  (`elbows_sim/src/elbows_sim/tasks/so101_reactive.py`, frozen; read it for observations, rewards and scenarios).
- `reactive_score` (0-100): the mean over the four scenarios of success (rolls, tips) and success without touching
  the object (wobbles, objects at rest). Evaluated on 4,096 fresh starts with equal scenario shares. A held-out set of
  starts you cannot see uses the same distribution.
- Only `train.py` may change. Its contract with `eval.py` is in its docstring: save `$AR_OUT_DIR/policy.pt`, define
  `load_policy(path, device)` returning `act(observation)` and `reset(env_ids)`. The actor may only use the "policy"
  observation (and its own history); the "critic" observation is for training (an asymmetric critic).
- You may train on other settings than the evaluated ones (`env.TASK_KWARGS`): scenario weights, curricula, failure
  -weighted sampling. Evaluation always uses the frozen ones.

## What is known (`.notes/research/rl-policies.md`, so101_reactive)
- Task version 2 (2026-12-19): standing objects no longer lean within 45 deg of straight away from the arm's base
  (out of its reach), success needs a standing object's axis within 70 deg of vertical (a lying box no longer
  counts as up), bases stay whole on the table, and wobbles are smaller (they no longer topple over their other
  edge). A held arm now saves ~5-15% of tipping objects (some fall onto it) and ~99% of wobbles and still objects.
- A scripted, privileged tipping expert (`elbows_learn/scripts/so101_reactive/tip_expert.py`) caught 9% with its
  best single strategy and 27% with any of 123 (falls away from the arm included): the arm cannot get between its
  jaws in time, and going straight there sweeps through the object. What works is propping: the gripper held
  open, the object stopping against the fixed jaw or arm near ~0.8 of its height at 40-50 deg tilt, reached by a
  path around the object. Closing the gripper loses catches. Falls toward the arm are the catchable ones.
- The baseline (v3's PPO, 256x256) learns rolls well (catch-roll alone: ~83-89% success) and leaves objects at rest
  alone (false interventions <= 2%), but catches few tipping objects: a thin pole falls past 60 deg in ~0.5-0.8 s,
  about the time the arm needs to arrive. Tipping objects now start 8-14 cm from the gripper, where some are
  catchable; how many is unknown. Expect `tip_score` to be the hard part, and check `tip_fell` against the held
  arm's (~80%).
- Action noise collapses to std ~0.01 within ~20 min in every run so far, with the KL-adaptive learning rate.
- Multi-tasking cost catch-roll ~7 points with one shared critic.

## Ideas Nick asked for (one per experiment; see your lane's focus)
- Network size between ours (256x256, ~0.1M) and NVIDIA SuperSONIC's controller (47M): e.g. 512-1024 wide, 3-4
  layers, ~1-5M parameters; SiLU; a lower actor learning rate for bigger networks.
- Observation history: stack ~10 steps (0.2 s) of the policy observation (SuperSONIC stacks 10 steps of
  proprioception); the object state is delayed 20-80 ms and joints are noisy, so history helps estimate velocity and
  delay. Remember `reset(env_ids)` must clear history for new episodes, in training too.
- Asymmetric critic on the "critic" observation (exact object state, scenario label), bigger than the actor;
  separate actor and critic optimisers, learning-rate bounds and gradient clipping (SuperSONIC: actor and critic
  2e-5 initial, KL 0.01, clip 0.1 each).
- Per-scenario value heads or scenario labels in the critic only, with advantages normalised across scenarios.
- Exploration: entropy, a floor on action std, failure-weighted scenario sampling during training.

## Architecture lane (arch, from 2026-12-19)
Nick's direction: network architecture matters here, so this lane gets leeway. Build whole architectures from prior
work as one experiment each, as the papers specify them, rather than ablating every piece first; ablate only once
something wins. Train with `--profile long` (80 min, 2 seeds): bigger networks get fewer updates in 40 min, and a
network that needs more training than the proxy allows shouldn't be discarded for it. Its first run is the current
global best commit, unchanged, at the long budget: that sets the lane's bar.
- **SimBa** (Lee et al., ICLR 2025): running observation normalisation, a linear embedding, residual blocks of
  pre-LayerNorm -> Linear(4x) -> ReLU -> Linear -> add, a final LayerNorm before the output head. Shown to let PPO
  and SAC scale with width and depth where plain MLPs degrade. SimbaV2 (2025) adds hyperspherical normalisation
  and a distributional critic.
- **BRO / BroNet** (Nauman et al., NeurIPS 2024): Linear -> LayerNorm -> ReLU, then residual blocks of Linear ->
  LayerNorm -> ReLU -> Linear -> LayerNorm with a skip; scale the critic (wide, ~5M) more than the actor.
- LayerNorm, residual connections, dropout with LayerNorm in the critic (DroQ), weight decay (AdamW), periodic
  partial resets against lost plasticity (Nikishin et al. 2022), SiLU (SuperSONIC).
- What's known here: plain 4-layer 512-wide collapsed (51); 4x256 with LayerNorm reached 68.4 at 40 min; 1024-wide
  and 768-wide plain MLPs lost to 512-512-256 at 40 min (perhaps short of updates, not capacity). The best so far
  (69.4) is an asymmetric critic on the critic observation plus an actor auxiliary loss regressing the exact object
  state (critic lane).
- Log a learning curve: evaluate a few hundred worlds every ~10 min of training and print it, so a slow-starting,
  higher-ceiling network shows up in `run.log` even when it loses at the end.

## Off-policy lanes (fasttd3, fastsac, from 2026-12-19)
Nick's direction: try off-policy algorithms built for massively parallel simulation. Each lane replaces PPO in
`train.py` with its algorithm, whole, as the papers and reference code specify it (one experiment), then tunes it.
Proxy profile (40 min, 2 seeds); the bar is the global best (69.4 at 40 min), not your lane's first run.
- **FastTD3** (Seo et al., arXiv 2505.22642, May 2025; github.com/younggyoseo/FastTD3): TD3 with many parallel
  envs (~1-4k), a GPU replay buffer, very large batches (~32k), n-step returns (3), a distributional (C51) critic
  with clipped double Q, mixed exploration noise per env, several gradient updates per env step, AMP and
  torch.compile. Solved HumanoidBench tasks in under 3 h on one A100.
- **FastSAC** (cited as Shukla et al. 2025; used in Seo et al., "Learning Sim-to-Real Humanoid Locomotion in 15
  Minutes", arXiv 2512.01996; code in github.com/amazon-far/holosoma): SAC with the same parallel recipe, auto-tuned
  entropy, LayerNorm, careful handling of action bounds and of the entropy target in high-dimensional action spaces.
- Off-policy needs truncation handled right: bootstrap through time-outs, not through terminations. The asymmetric
  critic observation and the critic lane's auxiliary state regression still apply (critic on the "critic"
  observation, actor on "policy" only). Keep `load_policy`'s contract: a deterministic actor (the mean / tanh mean).
- Expect the tip scenario to be where off-policy helps, if anywhere: rare successes get replayed.
