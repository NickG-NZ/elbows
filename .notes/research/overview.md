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

The [sim-to-real transfer notes](sim-to-real.md) cover how to measure gaps in actuation, contact,
perception and timing, with SO-101 results and reference ranges from other robots.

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

## Reactive policy plan

Discussed 2026-12-18. Task picks are in [reactive-tasks.md](reactive-tasks.md).

### Reactive execution (2026-12-19)

Nick wants the same fast policy to execute the nominal plan and depart from it as far as needed to preserve
or achieve a desired environment state. Start with one reactive RL task and aim for three or four. Use object
state first, then train perception into the controller. [System 1](system-1.md#reactive-execution-2026-12-19)
describes the proposed mid-reach interception experiment and how to distinguish intended rolls from accidents.
The existing unconditioned benchmark and its planned version 3 below measure the underlying skills separately.

### Initial skill benchmark and conditioning options (2026-12-18)

Nick's scope for the first stage: one policy trained by RL across a range of reactive tasks (catch-roll, the falling
pole, rescuing a tipping glass, carrying a coffee on a saucer), without one-shot learning from a demonstration. The
core problem is **conditioning: how does the robot know what to do?** What it learns is when an object's motion is
undesirable and what to do about it.

Proposal (not yet tested):

- **Condition on desired object states, not task names.** Each object in the scene carries a goal: stay where it is
  and at rest (the default), stay upright, reach a region, or be carried with constraints (level, no spill). Motion is
  undesirable when it predictably leads away from that goal, and the critic learns to predict that. A task ID is a
  baseline only: the human, not the robot, decides what is happening. Goals stay runtime inputs, as in deployment.
- **Train on contrasts.** The same motion should sometimes need a response and sometimes not: a roll toward the edge
  against a roll into a target zone, a pole falling onto a cushion it may land on, a harmless wobble against an
  impending fall, an object a person slides toward the robot on purpose. Without these pairs the policy can learn to
  grab everything that moves.
- **Score outcomes, not strategies.** Pinning, holding and propping all count when the goal holds. Report false
  interventions next to saves.
- **One observation layout for every task:** per-object slots (state, size, goal) plus proprioception and the
  ongoing command. For vision, the goal is given with a mask or a point, as in the mask-conditioned SO-101 placements.
- **Shared undesirable-event terms in the reward:** off the support surface, tipped past an angle, liquid over the
  rim, impact speed, moving when it should be at rest. Each task adds its goal term on top.
- **Before training each task,** run a scripted check that the arm can physically succeed (the ~1 Hz servo response
  rules out the fastest cases), so impossible starts are not read as training failures.

Evaluate on held-out combinations: goal types with objects they were not trained together on, and contrast cases.
Ablations: object-goal conditioning against task IDs and against no conditioning (inferring intent from the scene).

#### Ways to give the goal, without a language input

Goal images alone don't work: a picture of the cylinder at rest fixes one exact pose when any rest pose is fine, and
it can't say "carry it level", "don't spill" or "brace until it settles", which are about the motion, not the end.
They suit placement (location is the point), hindsight relabelling and goals imagined by a planner. So split the
goal: where (a goal image, mask or point, only when location matters), how (constraint flags that hold throughout:
at rest, upright, level, no spill), and which object (a mask). No goal image means "stay at rest where it is".

π\*0.6's RECAP conditions on an advantage passed as a language token. That tells a model to act like its better
data, not what the task is, and our PPO teachers don't need it. If we post-train on mixed-quality real data,
advantage-weighted regression or a scalar advantage embedding (FiLM, dropped at random for classifier-free guidance)
does the same without a token.

Candidate conditioning signals, each removable as an ablation:

1. **Desirability maps.** An image channel or top-down map marking where objects may rest and where they must not
   go (the table edge, inside a bin, a fragile zone). Solves the rolling cylinder ("anywhere on the table, not off
   it"), works with state or vision, and a person or planner can draw it.
2. **Reward-term weights.** A vector of how much each undesirable event matters (off the surface, tipping, spill,
   impact force, moving at all), injected with FiLM. Zero weight on "at rest" lets a cylinder roll; a high impact
   weight means catch softly. With successor features, new weight combinations need no retraining. Also a single
   aggressiveness dial.
3. **Event predictors, in two layers.** "What will happen" (falls, tips, spills) is physics: small heads at 30 Hz
   that read state or images plus the proposed action and output each event's probability in the next second,
   trained in simulation on exact labels, like ReAP's action-conditioned risk prediction
   ([arXiv 2610.16309](https://arxiv.org/abs/2610.16309)). "Do we care" (was the push intended, is it fragile, may
   it roll into the bin) is a slow judgement about the scene, suited to a VLM decision model: typed answers with
   calibrated probabilities (Jev and RoboJev, and models from Google, OpenAI, Laya, OpenJev and others). The slow
   judge sets the maps and weights at ~1-2 Hz, labels real video offline, and could score real episodes; the fast
   heads are trained in sim and checked against the judge's labels on real video. Train with proper scoring rules
   and check calibration, since the policy and a router act on thresholds.
4. **A nominal object trajectory with a tolerance.** A planner says what each object should do over time (stay
   still, follow this carry path); leaving the tube is undesirable. Covers carrying and stabilising, and matches the
   nominal plan as intent in [reactive-control.md](reactive-control.md), but can't say where a caught object should
   end up, so it pairs with option 1. Listed for completeness; not planned.
5. **No goal input.** Default goals only, with intent visible in the scene in contrast cases. The baseline that
   shows whether conditioning is needed.

Leading combination: 1 for where, 2 for what matters, 3 for when.

**Judge benchmark.** Choose the slow judge by our own test, not by model docs, since the models keep changing:
rendered sim clips with exact outcomes plus 20-30 real SO-101 clips labelled by Nick, typed questions (did the object
leave the table, did the glass tip, did liquid spill, was intervention needed, was the push intended, did it
succeed), and one interface (question and clip in, typed calibrated answer out) with an adapter per model. Score
agreement, calibration, the sim-to-real gap, latency and cost per 1,000 clips. What separates candidates: video
versus stills only (tipping and sloshing are events over time), open weights for LoRA tuning on event questions,
calibration out of the box, and whether sending rig video to an API is acceptable. RoboJev (open weights, LoRA on
JEV-27B-VL, ~0.26 s per episode on an H100) reports 95.2% balanced accuracy and 0.993 AUROC on 268 held-out SO-101
success judgements and 0.890 AUROC on unseen robots ([arXiv 2610.33718](https://arxiv.org/abs/2610.33718); authors'
numbers, judged after the fact, untested for policy learning).

Open: what happens when goals conflict (a falling pole while carrying a coffee); priorities between objects, and
whether a [System 0 router](system-1.md) decides them.

#### Decision: start without conditioning (2026-12-18)

Nick: start with no goal input (option 5) and add conditioning only if it is needed. Catch-roll, the falling pole and
the tipping glass share one implicit goal (keep objects on the table, standing ones up, and at rest), so the policy
can learn when motion is undesirable from physics alone. The contrast cases then come from outcomes, not goals: a
wobble that settles against a real fall, an object at rest against a roll. False interventions on those are the key
extra score. The observation keeps an empty goal slot so conditioning can be added by fine-tuning. The coffee's
destination is a command (the robot's ongoing target), not conditioning.

Add conditioning when a task arrives where motion is intended (a handover, placing onto a moving target, letting
something roll into a bin), or when false interventions on harmless motion stay high. Righting a fallen object is an
early trigger: a cylinder lying on its side is fine, a glass on its side is not, so the policy must know which
objects should stand (a goal-slot flag, or inferred from what the object is).

Steps (Nick approved training on Modal for 1-4):
1. Shared observation layout (catch-roll's privileged object slot plus the empty goal slot) and shared
   undesirable-event reward terms. Built as `so101_reactive` (`elbows_sim/src/elbows_sim/tasks/so101_reactive.py`).
2. Harmless-motion episodes: `wobble` (a pole below its tipping angle that settles) and `still` (an object at rest).
3. The falling pole, after a feasibility check (`elbows_learn/scripts/so101_reactive/pole_feasibility.py`).
4. A pole-only teacher, a roll-only teacher and one policy for both, compared per scenario
   (`elbows_learn/scripts/so101_reactive/evaluate.py`). Results in [rl-policies/reactive-teacher.md](rl-policies/reactive-teacher.md) and [rl-policies/reactive-autoresearch-v2.md](rl-policies/reactive-autoresearch-v2.md).
5. Next: picking up and righting a tipped or fallen cylinder, even after a missed catch. A separate teacher first,
   with episodes starting from the states missed catches leave (object lying still on the table, a tipped glass),
   merged into the multi-task policy later. Check the gripper's opening against the widest cylinders (10 cm).

### Planned: task version 3, more general starts (2026-12-19, not implemented yet)

Nick: the task is too narrow. Every episode starts with the arm at the same ready pose (small noise), and every
tipping object is already past its tipping angle at step 0. Version 3 generalises the starts; implement it once
the speed and configuration-space questions below are understood. It resets the autoresearch bars (new task version,
new baseline from the then-best `train.py`).
- **Arm start, every scenario:** a random collision-free pose (not intersecting the object, the table or itself), at
  rest or still moving from a previous motion, gripper opening random. Keep some share near the ready pose. In
  `so101_reactive.py` only: catch-roll's own `_start_arm` (the real-robot session's task) stays as is.
- **Tips and wobbles:** the object starts standing and at rest, then gets a push at a random time (0-1.5 s), at a
  random height and direction. Its size sets the outcome: past the tipping barrier (tip) or below it (wobble), labelled
  from the energy at the push. The policy must wait without reacting (false interventions) and can respond as soon as
  the push lands. The window from the tipping point to impact is unchanged; what it gains is reacting to the push.
  Keep wobbles that don't tip (Nick): draw push sizes densely near the barrier on both sides (near-tips that settle,
  bare tips that go over), and include wobbles that rock several times before settling, so the policy can't decide
  from the first swing. Wobbles score only untouched, as now.
- **Rolls:** a random delay before the roll starts, and the random arm start.
- **Tip success requires righting** (Nick, 2026-12-19): today a pole left leaning on the arm at 35 deg counts as
  caught (axis within 70 deg, arm still), and every RL catch is that: the open gripper as a paddle, the object
  propped on it. Version 3's tip success: the object stands upright on its base again (axis within ~10 deg, at rest,
  not touching the arm) by the episode's end, with time to push it back; a prop is an intermediate step for
  shaping, not success. This folds step 5 (righting) into the tip scenario for objects still in reach.
- **Wider friction** (Nick, 2026-12-20, after SuperSONIC's static U[0.3, 1.6], dynamic U[0.3, 1.2], restitution
  U[0, 0.5]). Version 2 draws object sliding friction U[0.2, 1.0], robot links U[0.25, 0.5], a standing object's base
  U[0.6, 1.0], rolling U[1e-4, 4e-4] m, and contact damping ratio U[0.3, 1.0] (MuJoCo's stand-in for restitution,
  roughly 0 to 0.3; lower ratios are unstable). MuJoCo has one coefficient per contact and takes the larger of the two
  surfaces, with the table set to 0.1. Version 3: object U[0.2, 1.3]; robot U[0.25, 1.0] if the gripper may get grip
  pads; bounce unchanged. Our top end under-represents grippy objects, which matters most for tips and righting (the
  object rests on one contact against the arm). Better still, measure a few test objects (tilt the table until they
  slide; the tangent of the angle is the coefficient) and centre the range on that.
- Expect scores to drop; the starts that were easy (arm already beside the object) become a minority.

### Open questions before version 3 (2026-12-19)

- **Speed against configuration space** ([rl-policies/tip-ceiling.md](rl-policies/tip-ceiling.md)). SO-101 at 3x speed lifts the scripted
  expert's ceiling from 35% to 59%, ideal actuators to 70%; past 3x what's left is configuration space, mostly
  sideways falls (a straight joint path sweeps through the object; the 5-DoF wrist can't face the jaw gap to a
  sideways fall). The YAM did worse than the SO-101 (23% tip-only RL, sideways 12%), but under the SO-101's
  geometry: objects 15-35 cm from its base, where its long links can't get low. A fair 6-DoF test: the YAM with
  placement scaled to its size, or the SO-101 6-DoF variant (forearm roll, `~/Documents/so101-6dof`), and an expert
  rather than RL on stiff arms.
- **Exploration on fast, stiff arms fails**: RL learned nothing on ideal actuators (both arms) and on the real YAM
  until the actor started at the ready pose with tiny action noise. White Gaussian noise on position targets moves
  a stiff arm at ~12 rad/s, so no exploring episode ends still, and success needs a still arm.
- **Warm start by behaviour cloning** (Nick: "learn the base skill so it has some successes to learn from"): clone
  the scripted tip expert, keeping for each start the strategy that catches it (35% of starts at stock, 59% at 3x;
  13% and 30% for its best single strategy), into the actor; warm up the critic on those rollouts; then fine-tune
  with PPO while a BC loss on the demonstrations anneals away (DAPG-style), so RL starts with successes instead of
  needing to find them. Also gives stiff arms sensible motion. Alternatives: residual RL on the expert; a
  goal-conditioned reach-and-hold skill with hindsight relabelling; smooth exploration (low-pass or delta actions).

### Workstreams that can run in parallel

1. The shared conditioning and observation layout, and the per-task feasibility check.
2. New tasks on that layout, one per session: falling pole first, then the coffee and the tipping glass.
3. Autoresearch on the task suite once each task's evaluation is fixed by a person. Use a versioned suite with a
   held-out score per task, not one task, so lanes cannot overfit a single reward.
4. A vision student distilled from the teachers with plain MuJoCo rendering, to find out early whether cameras at
   30 Hz carry enough information (a pole's fall rate, slosh seen only through the cup's motion). Realistic rendering
   ([real-to-sim note](../real-to-sim-and-distillation.md)) pays off only after that.
5. Feed the measured camera-to-command latency from the hardware tests into every task's randomisation.

### Later: real video, demonstrations and online adaptation

The eventual goal is a reactive policy that does a new, highly reactive task from a single demonstration in context,
or by learning online (test-time training). Kept for after the first stage:

- **One video-to-episode pipeline** serves checking the simulator, warm-starting RL from human demonstrations, and
  giving the deployed policy its demonstration. From real video it extracts the scene, the object's 6D trajectory,
  the hand or arm trajectory and contact events, in the format the simulator logs.
- **Check the simulator against real video,** starting with objects alone (rolling, falling poles, tipping glasses,
  a cup sliding on a saucer, sloshing). Fit friction, restitution, rolling resistance and the slosh pendulum to the
  recordings, and give each task a sim-to-real fidelity score. Use high-speed video: a 0.5 s pole fall is 15 frames
  at 30 fps.
- **Demonstrations as an embodiment-free summary** first (object trajectory, contact place and time, approach
  direction relative to the object). Simulation produces it exactly from teacher rollouts and real video with
  measurable error. Pixels or hand poses later.
- **Demonstration-conditioned training** pairs each episode with a demonstration of the same task from different
  initial conditions, and needs task variants that only the demonstration resolves; otherwise the policy ignores it.
- **Human demonstrations** (hypothesis 6) supply start states, exploration priors (approach side, contact region) and
  test-time context, rather than behavior cloning into the base weights. Compare a human demonstration, a teacher
  demonstration and none.
- **In context first, then online updates.** A sequence model with the demonstration and its own history in context
  is the baseline. Compare fast weights updated from prediction error ([adaptive control](system-1-adaptive-control.md)).
  A demonstration says what to do; online updates adapt to how this object responds.
