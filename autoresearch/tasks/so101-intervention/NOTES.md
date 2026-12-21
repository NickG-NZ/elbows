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
  is released and at rest on the table. The environment reward is independent of expert actions.
- Each proxy uses 40 fresh synchronous training batches of 2,048 five-second episodes (20,480,000
  simulated training steps) with a 600 s cap after warm-up. Stop and reject an incomplete run.
  Seeds, training steps and PPO batch count are matched. Reverse curricula have fewer learner
  steps because they exclude expert prefixes. PPO can stop epochs early on KL. Set the GAE
  horizon to all 250 ticks so the final reward can influence decisions after launch.
- Discard the entire training rollout if the simulator truncates any world. Allow at most two
  retries with the same starts and new action noise, charged to the training budget. Record the
  retry count. Other errors and all final scoring failures abort the run.

## Training methods

Edit only `train.py`. Use a separate commit per candidate. During assistance select 80% of save
trials for help. Other saves and all still, settle and pass trials run from reset unaided.

- **plain** runs unassisted from reset.
- **bc_ppo** starts from a goal-conditioned behaviour cloning checkpoint and uses ordinary
  PPO for all 40 updates. Every action in each rollout comes from the learner.
- **dapg** starts from exactly the same checkpoint. Each PPO minibatch also samples 1,024
  examples from a separate demonstration dataset. Regress the six actor means against the
  demonstrated commands with a fixed Gaussian scale of 0.08. The initial likelihood coefficient
  of 0.1 fades linearly over 28 batches, then stays at zero. The demo gradient only trains actor
  weights. The critic, advantage calculation, probability ratios and exploration variance use
  learner experience. This is a PPO adaptation of DAPG.
- **competence** (default) uses the reverse curriculum with an initial handoff ten ticks
  (200 ms) after launch. After every three updates and at the end, compare the deterministic
  actor and the initial tracker on 2,048 fresh matched save starts using the same prefix.
  Exclude pairs where the prefix has already touched the object on either replay. Require at
  least 128 eligible pairs, a first contact and full save on at least half of them, and a
  ten percentage point gain over the tracker. After two consecutive passes, shorten the
  prefix by two ticks. After passing at launch, remove the entire prefix. A failed check clears
  the streak. A truncated simulation during a check discards that check and clears the streak.
  No deadline forces progress. Checks use extra simulation time within the cap, and their
  samples never enter PPO.
  The exported actor always runs from reset without help.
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
`INITIAL_STD` controls exploration at initialization. PPO learns the six log standard deviations.
For `reverse` and `residual` the default fade is linear and the last 12 batches have no help.
With `FOCUSED = True` the reverse prefix
ends 45 ticks after launch at batch index 0 and at launch at index 21. The residual fraction
falls from 0.82 to 0.45 over those same updates. Both schedules reach zero by index 28.

## Paired demonstrations

The two demonstration methods share `paired-20261221-a` under the task's Modal cache directory.
Both files are verified against the SHA-256 digests in `train.py`. To generate a new set, run
`uv run python autoresearch/tasks/so101-intervention/prepare_demos.py paired-<new-name>` from
the repo root. Use the directory name and printed hashes for both trials. Data generation and
the single shared warm start are additional costs outside the PPO budget.

Replay 1,024 initial conditions in each of five ways. On a save the catcher controls the first
75 ticks after launch. On an abort it controls ten ticks, then the tracker must deliver a
clean pass. The tracker handles all remaining actions, including the ordinary pass, still and
settle episodes. Retain only starts with all five outcomes correct, contact on the save and
zero contacts otherwise. Take 48 examples per episode, concentrating the fast-roll samples near
launch. Never imitate the forced approach on an abort. The first command at takeover has the
same incoming motion as a save, but the opposite goal. Fit the scene MLP for 5,000 steps while
keeping the tracker fixed. Both paths are trainable in PPO. No expert runs at deployment.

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

For the 200 ms check, use `--episodes 128 --seed 405 --handoff 10`. Add `--noise 0.08 0.04 0.02 0.01`
to test the initial actor with Gaussian command noise after takeover. Add `--paired --actors
path/to/actor.pt` to replay the same prefix on pass trials too. Only the goal changes at
handoff. Count first contacts, full saves, and pairs with a full save plus a successful
untouched delivery. The probe also counts how often the original tracker could deliver
without contact on those same saves. This tests whether both outcomes were possible.
Ordinary pass trials during training and official evaluation always run from reset.
