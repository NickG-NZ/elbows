# Reactive control research

## First question

Can a local policy use the first two frames of an unexpected tip to put the fingers where the object will be when they close? A VLA or WAM supplies the nominal approach, grasp timing and chunk. The first experiment assumes an object already inside the gripper's recovery envelope. Full-arm interception and recovery planning would be separate capabilities.

## Initial experiment

Run `uv run python elbows_learn/scripts/tip_intercept.py`. Each controller sees the same 1,000 disturbed and 1,000 clean approaches. A simulated kick tips a 12 cm rod about its base 70–190 ms before the scheduled grasp. Score lateral fingertip alignment within 12 mm at closure. The hand can move up to 0.4 m/s and deviate up to 60 mm. These are experimental assumptions. The one-axis model omits vertical drop, contact, occlusion, image noise, actuator acceleration and grip retention. Clean trials have exactly zero motion.

With seed 17, the fixed target aligned on 5.2% of disturbed trials. Tracking exact tip position every 33 ms with 20 ms delivery delay gave 33.4%. Extrapolating the last two samples to the planned close time gave 83.2% with identical sensing and motion limits. Increasing delivery delay to 60 ms reduced the nonpredictive tracker to 9.9%. All controllers left clean approaches unchanged. Repeat with noisy stationary objects before interpreting false interventions.

## Model and next experiment

- Freeze the nominal policy. Start with a scripted approach in the SO-101 tabletop sim so perturbations and nominal commands can be replayed identically. Then replay a recorded G0.5 or GR00T chunk through the same interface.
- Fit a small causal temporal network locally deployable on CPU. Inputs are recent timestamped wrist/front object features, joint state, previous corrected command and upcoming nominal commands. Encode frame ages separately from control ticks. Start with a few tracked image points for object and fingers. Before contact, joint state alone cannot reveal an object tipping independently.
- Predict a bounded correction to the nominal SO-101 joint targets, initialized to zero. Limit the combined command using the existing command path. Give one policy node ownership of published plans. Expire corrections on stale observations, invalidate obsolete nominal chunks after a recovery and request a fresh plan. Measure the executed command and the resulting finger motion to capture both software and mechanical latency.
- Generate supervised residual targets with a privileged short-horizon intercept controller in sim. Mix clean approaches, disturbances and unrecoverable tips, then collect rollouts under the learner to cover its own state distribution. Keep exact poses, impulses and future trajectories out of model inputs. Reserve unseen objects, starting poses and disturbance magnitudes for evaluation.
- Compare nominal only, last-position tracking, constant-velocity prediction, the learned policy and a privileged controller on paired seeds with the same sensing delays and command limits. Test lifting and retaining the object after contact. Report perturbed and clean success separately, unnecessary corrections, and p50/p95 event-to-measured-motion time. Sweep camera and command delays against the measured rig distribution. Advance to hardware only once the learned policy improves held-out retention over the predictive controller without degrading clean grasps.

## Related work

[Reactive Diffusion Policy](https://reactive-diffusion-policy.github.io/) demonstrates within-chunk correction using tactile or force observations. Its feedback modality is especially relevant once the fingers make contact. [πR²](https://arxiv.org/abs/2607.26055) updates proprioceptive conditioning within a chunk while slower vision-language features arrive asynchronously. Our pre-contact tip experiment specifically needs fresh external observations while the nominal model is busy. The existing camera and servo measurements in [lessons.md](lessons.md) motivate measuring the full response path.
