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
6. Most learning should come from RL, not behavior cloning. BC has worked poorly here so far. Demonstrations of a
   specific task belong in the policy's context, or at least in separate weights updated online, not baked into the
   base weights. (Added 2026-12-10.)
7. A learned System 0 router, a cheap model that runs on every fresh observation, could switch between low-level
   skills (e.g. hand control from a pickup to a catch the moment something starts to fall). See the router in
   [system-1.md](system-1.md). (Added 2026-12-11.)

Public datasets are available, but collecting large amounts of our own robot data is impractical. Closing the sim-to-real gap could make simulated interaction our main source of practice. Keep two routes open: use simulation RL to post-train a pretrained behavior model (VLA, WAM or video-action model), or train the full policy with RL in simulation. Evaluate both by what transfers to hardware and how much real data that takes.

## Lines of work

Each line compares its own architectures and training methods. Code paths are relative to the repo root; shared
simulator tasks live in `elbows_sim/src/elbows_sim/tasks/`, generic training methods in `elbows_learn/src/elbows_learn/`.

| Line of work | Method | Notes | Code |
|---|---|---|---|
| System 1 reactive control | Imitation; small CNN that compares the scene with a video or joint reference | [system-1.md](system-1.md), [reactive-control.md](reactive-control.md), [adaptive control](system-1-adaptive-control.md) | `elbows_learn/.../reactive/policy.py`, `elbows_learn/scripts/reactive_arm_latency.py`, `elbows_learn/scripts/tip_intercept.py` |
| Latent video-action | Imitation; action head on a frozen FLUX video VAE, recorded LEGO pickups | [latent-video-action.md](latent-video-action.md) | `elbows_learn/.../reactive/latent_head.py`, `elbows_learn/scripts/so101_latent_head/` |
| RL policies from vision | PPO teacher on privileged sim state, then distil into a vision student | [rl-policies.md](rl-policies.md) | `elbows_learn/.../rl/` (PPO), `elbows_learn/.../rl/recipes/so101_catch_roll_ppo.py`, task `so101_catch_roll` |
| WAM post-training (paused) | Imitation then sim RL; FastWAM with a frozen or LoRA video branch | [wam-post-training.md](wam-post-training.md) | `elbows_learn/scripts/fastwam_so101/` |
| Deformable materials | Open; candidate single-arm cloth and cable tasks, sim options, data | [deformables.md](deformables.md) | |
| Datasets | Public data to pretrain or fine-tune on | [datasets.md](datasets.md) | |
| Reactive task roadmap | Which reactive tasks to build next and why: task families, picks, SO-101 feasibility | [reactive-tasks.md](reactive-tasks.md) | `elbows_sim/.../tasks/so101_catch_roll.py` (built) |

`elbows_learn/.../` is `elbows_learn/src/elbows_learn/`. Recipes are run with `uv run elbows-learn train <recipe>`
and write to `runs/<recipe>-s<seed>/` (local, not committed).

## Research direction plan

Added 2026-12-17. A second strategy alongside [bootstrapping RL from human
videos](rl-policies.md#strategy-bootstrap-rl-from-human-videos):

1. **Pretrain on large-scale video.** A model learns general image features for robotics from video. Starting from an
   existing pretrained video model is probably the first step, rather than pretraining our own.
2. **Train privileged teachers with RL.** Separately, PPO teachers on privileged sim state learn reactive tasks (as in
   [rl-policies.md](rl-policies.md)).
3. **Fine-tune the video model from the teachers.** Distil the teachers' behavior into the pretrained model, which then
   acts from images.
4. **Optionally bootstrap from human video.** Human demonstrations can start reactive RL or policy learning, as in the
   human-video strategy.

Open question: how the fine-tuned model outputs actions.

- **Flow matching** (or diffusion): expressive, multimodal action chunks; what π0 and most video-action models use.
  Several denoising steps per action add latency, and RL fine-tuning needs workarounds (e.g. steering the noise, as in
  DSRL).
- **Discrete action tokens:** fit an autoregressive backbone and give exact log-probabilities for PPO or GRPO.
  Quantisation costs precision, and decoding token by token is slow for fast reactive control.
- **Gaussian policies:** one forward pass, direct log-probabilities, and the same form as the PPO teachers, so
  distillation and later RL are simplest. Unimodal, which matters for tasks with several valid strategies.
- **Something else:** e.g. a deterministic head trained by DAgger, or a small Gaussian head on frozen video features.
