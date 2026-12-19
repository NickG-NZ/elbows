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
