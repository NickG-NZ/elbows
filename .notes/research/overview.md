# Robotics research overview

How can a robot learn useful tasks from limited data and stay in control as the world changes? Picking up a mug while steadying a bottle it accidentally knocks is one test.

## Ideal core outcome

A well-executed project demonstrating:

- Train a modern visuomotor policy using imitation learning.
- Implement RL fine-tuning or post-training.
- Design meaningful experiments and evaluate policy performance.
- Diagnose failures and improve generalisation.
- Deploy the resulting policy on physical hardware.

## Core ML Skills

- **Ablations.** Isolate the contribution of a design choice through controlled comparisons.
- **Evaluations.** Measure task success and generalisation on held-out scenarios in simulation and on hardware.
- **Architectural judgement.** Choose representations, architectures and learning algorithms that fit the task, available data and control latency budget.

## Nick’s hypotheses

1. Better simulation and sim-to-real transfer will make skills learned in simulation useful on hardware.
2. RL in a good simulator will let robots explore and discover better strategies.
3. People demonstrating tasks with their own hands can show viable maneuvers, especially fast ones, without teleoperation.
4. Robots should learn new tasks from a handful of examples.
5. Reactive System 1 policies should pursue a goal while responding to unexpected changes in the scene.

Public datasets are available, but collecting large amounts of our own robot data is impractical. Closing the sim-to-real gap could make simulated interaction our main source of practice. Keep two routes open: use simulation RL to post-train a pretrained behavior model (VLA, WAM or video-action model), or train the full policy with RL in simulation. Evaluate both by what transfers to hardware and how much real data that takes.

[System 1 investigation](system-1.md) · [Latent video-action project](latent-video-action.md) · [RL policies from vision](rl-policies.md) · [Dataset notes](datasets.md)
