# so101-righting: task notes

Read alongside `autoresearch/program.md`. Humans own this file.

## The task
- Stand a lying object upright on the table with its **target `+z` end up** (within 10° of vertical), `-z` flat base
  resting on `z = 0`, object at rest, and the SO-101 arm still and **completely free of contact** (neither propping
  the object nor touching the table/self).
- **5 graspable object families** on the desk rig's SO-101 with XLeRobot soft-fin jaws (`so101_soft_fin.urdf`,
  6 s / 300-step episodes at 50 Hz, rig domain randomisation including action/object delays, servo response noise,
  joint offsets, size noise, and wide friction `U[0.35, 1.3]`):
  - `cylinder`: resizable smooth cylinder (23–31 mm diameter, 11–20 cm tall, solid to hollow), target end `+z`.
  - `box`: resizable rectangular block (24–33 mm wide, 11–20 cm tall), resting on one of 4 flat faces, target end `+z`.
  - `cup`: hollow open-top hexagonal cup (46 mm outer width, 4.6 mm wall, 11 cm tall), open rim at `+z`, solid base `-z`.
  - `mug`: hollow open-top cup (44 mm outer width, 10 cm tall) with protruding 9 mm D-handle on `+x`.
  - `bottle`: stepped bottle (47 mm wide lower body at `-z`, narrow 27 mm graspable neck + 30 mm cap at `+z`, 15 cm tall).
- **Score (`righting_score`, 0–100):** unweighted mean over the 5 shapes of strict standing-free success on 2,048 fresh
  starts (equal shape shares, deterministic actor), plus a hidden held-out set drawn from the secret salt.
- **Editable files:** `train.py` and `expert.py`. Frozen: `env.py`, `eval.py`, `righting_tabletop.xml`, `elbows_sim`.
  `eval.py` never imports `expert.py`; the policy only ever observes `observation["policy"]` (54-D) at evaluation.
- You may use custom training rewards, curricula, shape weights, or auxiliary losses in `train.py` (e.g. subclassing
  or wrapping `RightingTask` / overriding `RightingConfig` kwargs during training), while `eval.py` always scores on
  the frozen task.

## What is known from the initial feasibility check
- The XLeRobot soft-fin jaws close down to 0 mm (pinching thin 4.6 mm cup rims and 9 mm mug handles) and open cleanly
  to ~52 mm before the moving fingertip retreats. Because the gripper is a single revolute hinge, jaws are parallel
  below ~32 mm width and diverge into a V-wedge above ~35 mm.
- Initial open-loop 5-DoF scripted expert (`expert.py`, 150 rig-randomised starts) confirmed physical feasibility with
  0% upside-down placements:
  - `bottle` (neck grasp): 47.5–73% standing free (up to 92% upright).
  - `cup` (4.6 mm open rim pinch): 26.1% free.
  - `box` (24–33 mm body grasp): 19.4% free.
  - `mug` (9 mm D-handle grasp): 14.8% free.
  - `cylinder` (smooth): 0% open-loop because MuJoCo turns `finger.stl` into a rigid convex hull (2-point pin contact
    pivots during wrist flip); closed-loop RL or table-pivot / cradle maneuvers can likely solve smooth cylinders!
- Max solver rows (`nefc`) observed during multi-geom grasps was 164 (budget 256), with 0 simulator failures.

## Lane directions
- **`ppo` lane (RL from scratch):** keep `use_dapg = False`. Explore reward shaping (stage progression, contact/grasp
  shaping, disengagement bonus, avoiding propped local optima), curricula (easier/closer starts, shape weighting,
  upright-angle annealing), observation history / recurrence, architecture, exploration, and PPO hyperparameters.
- **`dapg` lane (demonstration-augmented RL):** start by turning on `use_dapg = True` as the first experiment, then
  iterate on BOTH `expert.py` (higher demo success across box/cup/mug and adding table-pivot or multi-attempt righting
  for smooth cylinders, balanced per-shape demo counts) AND DAPG training in `train.py` (BC loss type, critic warmup,
  actor LR / separate grad clipping during fade, fade schedule, residual or advantage-weighted demo updates, ensuring
  strong pure-RL improvement after BC fades to zero).
