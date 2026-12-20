# Conditional intervention during a reach

Can one 50 Hz controller learn **when** to interrupt the commanded reach and **how** to stop
a rolling cylinder, release it and finish? Each trial trains one actor. A separate frozen tracker
and catcher are available only for initialization or training support. Deployment and scoring load
the actor alone. See the [research log](../../../.notes/research/system-1.md) for baselines.

## Common experiment

- A random curved reach lasts 1.4–2 s after a short pause. In a five-second episode the cylinder
  stays still, rolls to a safe stop, or rolls fast toward a tray. Fast rolls require a save under
  the keep goal and no intervention under the pass goal. The plan continues throughout.
- The actor gets the 64-dimensional plan token from a sliding preview, ten joint and command
  samples, the hand position, privileged cylinder pose features, linear and angular velocity,
  size, hand-relative position and keep/pass intent. No mass, case ID, launch time, assistance
  status or intervention label is visible to it. The object inputs will eventually come from vision.
- Initialize the motion, history and motor decoder weights from the saved tracker. The added MLP
  injects six unconstrained corrections from the same features plus scene and intent. Its final
  layer starts at zero. Both paths are trainable and their sum gives all six absolute commands.
- Use the existing execution reward with joint tracking weight zero. This includes object rest,
  approach progress, release, joint settling, a sustained final hold, and contact, command-change
  and speed penalties. Reward measured gripper pose and opening on ordinary reaches. From launch
  on save trials, suppress this tracking term and reward endpoint recovery only once the cylinder
  is released and at rest on the table. No action imitation loss.
- Each proxy uses 40 fresh synchronous batches of 2,048 five-second episodes (20,480,000 simulator
  steps) with a 600 s training cap after warm-up. Stop and reject an incomplete run. Seeds,
  total simulated steps and PPO batch count are matched. The reverse curriculum has fewer learner
  steps because it excludes expert prefixes. PPO can stop epochs early on KL.

## Training methods

Edit only `train.py`. The default is unassisted PPO. Use a separate commit per candidate. In both
curricula select 80% of save trials for assistance and leave the others entirely unassisted.
The initial linear schedule fades across 28 batches and leaves 12 fully autonomous batches.

- **plain** runs unassisted from reset.
- **reverse** simulates the frozen tracker until launch and the catcher for up to 100 ticks, ending
  the prefix progressively earlier until the actor starts at reset. This preserves servo state,
  contact, history and the advancing plan. A prefix may fail. Keep every resulting start. The actor
  controls the entire suffix. Exclude prefix samples from both losses. Backward GAE on the suffix
  cannot depend on earlier prefix rewards.
- **residual** shifts the learner's Gaussian mean by the scheduled fraction of the frozen catcher
  minus frozen tracker command for the first 100 ticks after launch on selected trials. Store the
  detached shift in the rollout and use it in both old and new action likelihoods. Store the action
  before simulator clipping. Only the critic sees the assistance context. Each batch ends before
  the strength changes. This optimizes the assisted policy during the fade.

To reproduce a trial, set `METHOD` to the quoted method name in `train.py` and use seed 0.
With `FOCUSED = False` assistance decreases linearly. With `FOCUSED = True` the reverse prefix
ends 45 ticks after launch at batch index 0 and at launch at index 21. The residual fraction
falls from 0.82 to 0.45 over those same updates. Both schedules reach zero by index 28.

## Scoring and artifacts

`intervention_score` is the percentage of 128 matched starts where **all four** trials succeed.
`paired` counts the save/pass pair alone. Success requires a valid object outcome and a settled
reach for the last 300 ms. Check `save_touch`, `stopped_released`, `save_reach`, harmless touches,
clean joint RMSE and pre-launch divergence. A change in a diagnostic alone cannot win a trial.
The visible suite uses seed 31 and the hidden suite uses an independent salted seed. During scoring
both experts are absent, and every trial starts at the beginning of the reach.

The two checkpoints are hash-checked by `curriculum.py`. CPU tests use their original paths under
`runs/`. Modal reads `tracker.pt` and `catcher.pt` from `autoresearch-cache/so101-intervention-v1/`
and retains final actors under `actors/` there. The final log line of training identifies the file.
For local evaluation place one actor at `$AR_OUT_DIR/policy.pt` and run the task's `eval.py`
from the root workspace with uv.

Run `uv run python autoresearch/tasks/so101-intervention/probe.py` to calibrate the initial
actor with varying durations and fractions of assistance. Add `--seed 71 --actors path/to/actor.pt`
for an independent check of the saved actor alone. This measures the peak hand displacement
between save and still at fixed keep intent, and the largest absolute change across the six
normalized commands when flipping just the goal from keep to pass at launch.
For the assisted handoff diagnostic use `--seed 31 --actors path/to/actor.pt --handoff 10`
or `--handoff 25`. The tracker runs until launch and the catcher takes 10 or 25 steps before
the selected actors take over. The probe compares the initial tracker on the same starts and
reports prior contacts separately from those made after handoff.
