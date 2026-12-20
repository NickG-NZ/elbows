# SO-101 nominal motion tracking

Start from `so101_tracking_token_ppo`. See `.notes/research/system-1.md` for the four free-space
motion families, warm start and ablations. Every 20 ms the
actor turns ten desired joint position and velocity frames into a continuous 64-value token, then
combines it with ten steps of measured joint state and previous commands. The motor decoder has
full authority over all six normalized position commands.

The tracking benchmark builds 4,096 clips for the teacher roll-in and switches to a fresh bank of
12,288 clips before the first PPO rollout. Both banks depend on the training seed. Half of the PPO
bank consists of general arm motions with two to ten waypoints. The rest splits evenly between
pick and place, door and drawer paths. Sampling defaults to these proportions. These are free-space
references. Door and drawer paths use inverse kinematics at three handle positions, with a joint
spline between them. Pickup and placement have separate wrist poses. A clip can end early at a
waypoint or show a stationary preview until a continuation arrives at a stop.

The quintic segments last 0.4 to 1.6 seconds, with up to 0.8 seconds of dwell or nonzero velocity
through an intermediate waypoint. Generation rejects clips that exceed the position, reference
velocity or feedforward slew limits, take over 10.4 seconds including settling, or bring the tool
frame below 35 mm. This does not guarantee collision-free execution. Frequency and damping vary
independently per joint within 10% of the fitted values. The feedforward labels use the nominal fit.

Only `train.py` is editable. The baseline uses the fitted servo feedforward commands to warm start
and decreases imitation weight from 10 to zero over 120 PPO iterations. Preserve at least 120
iterations of outcome-only PPO at the end. Save the **last** actor, including the iteration counts,
under `$AR_OUT_DIR/policy.pt`. Use the token interface in `MLPPolicy`. The scorer receives no expert
labels. Keep deployment independent of the simulator, teacher, motion index and evaluation seed.

The proxy uses one L4 for 180 seconds of PPO, after the warm start. The noise profile uses four seeds.
The keep threshold is 1.25 points, twice the observed standard deviation across the four seeds
on `fcb6a09`. Promotion checks longer training with three seeds. The short proxy can reward a model that
barely changes from imitation. Compare with the imitation-only controls in the research notes.

The first search kept separate gradient norm limits of 0.1 for the actor and critic, with fixed
learning rates of 1e-7 and 2e-5. The four-seed repeat scored 83.40 versus 82.18 for joint clipping.
Adaptive actor rate and equal family sampling each scored below the baseline in a single trial.
The time budget allows different numbers of updates, even on repeated runs with the same seed.

The score is 100 times the mean per-step outcome reward, averaged equally over the four families.
Each uses 64 distinct clips from a fresh motion library. Half use the training distribution.
The other half combine fast timings, late continuations on multi-segment paths and per-joint
response deviations of 15 to 20% in either direction. The reward pays for measured tool
position (40%), orientation (30%) and jaw opening (30%). A collision, simulator failure or incomplete
clip scores zero. The separate pass rates use the original joint, tool and settling thresholds.
The visible and held-out motion libraries are generated independently. The visible evaluation also
scores the warm start on the same clips as the final actor.

The research question is whether PPO can improve on the warm start while keeping the ability to follow
different plans from the same state. Check for loss of accuracy well after the fade. The separate
`elbows_learn/scripts/so101_tracking/evaluate.py --paired` diagnostic tests opposite pan plans and
the original reaching task. Physical grasping and roll interception are outside this benchmark.
