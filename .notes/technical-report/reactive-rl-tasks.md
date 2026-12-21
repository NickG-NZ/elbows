# Reactive & Recovery RL Tasks (SO-101)

Concise summary of the privileged-state SO-101 RL tasks trained in MuJoCo Warp on Modal (L4 GPUs), using the fitted rig servo model (`actuators_robotd.toml`) and full rig domain randomisation (action/object delays, servo response spread, joint bias, friction, gripper compliance, contact bounce, size noise, unobserved mass). Local video paths below live under `runs/` (gitignored).

| Task | Scope | Best Policy | Training Method | Best Videos |
|---|---|---|---|---|
| **Multi-shape righting** (`so101-righting`) | Stand lying cylinders, boxes, cups, mugs, bottles upright (+z within 10°) & release | **87.0% ± 0.6%** strict (92.9% standing-free; retrained seed 1: 83.4%) | DAPG (250 cached demos) + fading RSI + shaped PPO + late cosine polishing (30 min, 1× L4) | [2×5 multi-shape grid](../../runs/righting/afcae951/videos/righting_successes_grid.mp4) |
| **Cylinder roll catch** (`so101_catch_roll`) | Stop rolling cylinders (r 1.5–5 cm, L 4–30 cm, 20–800 g, hollow/bouncy) before edge | **87.6%** v9 any-cylinder (89.3% v8 narrower range) | Scratch PPO (16k Warp worlds, stillness objective, 40 min, 1× L4) | [v9 diverse cases grid](../../runs/catch_roll/warp_v9/v9-16k-s0/cases/grid.mp4) |
| **Tipping catch & unified reactive** (`so101_reactive`) | Catch tipping poles/boxes (axis < 70°), catch rolls, ignore wobbles & still objects | **74.1%** combined (roll 81%, tip 28%, wobble 90%, still 97%); **31.4%** tip-only RL | Multi-lane PPO (512-512-256, asymmetric critic, aux state head, per-scenario γ; 80 min, 1× L4) | [4-scenario grid](../../runs/reactive/best_policy_videos/best_policy_successes.mp4), [tip-only RL](../../runs/reactive/tip_ceiling/rl_stock_videos/tip_rl_stock_realtime.mp4) |
| **Reactive intervention on reaches** (`so101-intervention`) | Execute a tracked reach while deciding whether to interrupt for a rolling cylinder (`keep` vs `pass`) and resume | **109/128 (85.2%)** all-four matched starts on Warp (`127/128` on CPU; `46/128` BC→PPO control) | Paired BC (761 matched 5-case groups, 182k samples) + PPO with fading demo loss (20.48M steps) | [when-to-intervene showcase](../../runs/reactive_execution/dapg-988c100535eb/responses/when-to-intervene.mp4), [keep vs pass](../../runs/reactive_execution/dapg-988c100535eb/dapg-keep-pass.mp4) |

---

## 1. Multi-Shape Object Righting (`so101-righting`)

- **Task**: Stand a lying object upright on its −z base with its target +z end up across 5 families — resizable cylinders, resizable rectangular boxes, hollow open-top hexagonal cups, mugs with a protruding D-handle, and stepped narrow-neck bottles. Strict success requires tilt < 10°, base on table, object at rest (< 0.03 m/s, < 0.2 rad/s), arm still (< 0.2 rad/s), and zero robot contact (`autoresearch/tasks/so101-righting/env.py`, `eval.py`).
- **How it was trained**: Autoresearch `dapg` lane, best commit `afcae951` on `ar/so101-righting/dapg` (`2× L4 × 30 min`, ~130M env steps/seed, 8,192 Warp worlds):
  1. **Demo bootstrap (DAPG)**: Collect 250 balanced closed-loop demonstrations (50/shape via `expert.py`, cached on Modal), then pretrain a shared `(512, 512, 256)` actor + privileged-state auxiliary head via de-confounded BC (`previous_action` dropout/noise, Huber loss) and warm up a 5-output shape-indexed asymmetric critic.
  2. **Fading RSI + shaped PPO**: Initialize a fading fraction of rollouts (`0.50 → 0` over 40% of budget) from mid-demo states while fading BC loss (`0.10 → 0` over 12%), using an 82-D robot-centric geometric observation augmentation, state-dependent action `log_std` head, GAE timeout bootstrapping (`γ = 0.993`), and ungated multi-stage righting/settling shaping.
  3. **Late-stage cosine polishing**: Over the final 35% of training, cosine-anneal `desired_kl` (`0.020 → 0.008`), actor LR bounds, entropy (`→ 0`), and `critic_lr` (`1e-3 → 1.5e-4`) to eliminate late-stage oscillation.
- **Results**: **86.99% ± 0.64%** strict `righting_score` across 2,048 eval starts (`cylinder 82.2%`, `box 90.9%`, `cup 85.4%`, `mug 87.0%`, `bottle 89.5%`; `standing_free 92.9%`, `propped 0.3%`, `upside_down 0.0%`, `fell_off 3.6%`), vs `1.47%` for baseline scratch PPO. Retrained seed-1 checkpoint (`runs/righting/afcae951/policy.pt`) scored `83.42%` (`89.3%` standing-free).
- **Videos**:
  - Multi-shape 2×5 grid: [`runs/righting/afcae951/videos/righting_successes_grid.mp4`](../../runs/righting/afcae951/videos/righting_successes_grid.mp4) ([final frame](../../runs/righting/afcae951/videos/righting_grid_final.png))
  - Individual clips (2/shape): `runs/righting/afcae951/videos/{cylinder,box,cup,mug,bottle}_*.mp4`
  - Re-render any saved policy + `examples.json`: `autoresearch/scripts/render_righting.py`

---

## 2. Cylinder Roll Catch (`so101_catch_roll`)

- **Task**: Intercept a cylinder rolling across the tabletop before it falls off, leaving it on the table at rest (< 0.03 m/s) with the arm still (< 0.2 rad/s) and clear of table/self contact (`elbows_sim/src/elbows_sim/tasks/so101_catch_roll.py`). v9 spans radius 1.5–5 cm, length 4–30 cm, mass 20–800 g (solid to hollow), bouncy contacts (damping ratio 0.3–1), and 30% far-side rolls aimed at the base.
- **How it was trained**: Scratch PPO (`elbows_learn/src/elbows_learn/rl/recipes/so101_catch_roll_ppo.py`), 16k MuJoCo Warp worlds on 1× L4 for 40 min (~183k env steps/s, adaptive KL target `0.01`, no mirror augmentation in v9). Key reward ingredients: smooth rest reward gated by arm stillness and zero non-object contact, potential-based lead-point approach shaping, table-contact force penalty, and action-rate/velocity regularisation.
- **Results**:
  - **v9 (any cylinder, full rig randomisation)**: **87.6%** success on 2,048 starts (`5.9%` fell, `5.4%` still moving, `1.0%` arm moving; held arm stops `47%`). Generalises evenly across size, mass, and hollowness; remaining misses concentrate in fast rolls (< 1.05 s to edge) and very bouncy contacts.
  - **v8 (narrower cylinder range)**: **89.3%** with mirror augmentation / **87.3%** without.
  - Detailed progression: [catch-roll-teacher.md](../research/rl-policies/catch-roll-teacher.md), [training-throughput.md](../research/rl-policies/training-throughput.md).
- **Videos**:
  - v9 diverse cases (fast, heavy, hollow, bouncy, thin rod, tape-roll): [`runs/catch_roll/warp_v9/v9-16k-s0/cases/grid.mp4`](../../runs/catch_roll/warp_v9/v9-16k-s0/cases/grid.mp4) (individual clips in `runs/catch_roll/warp_v9/v9-16k-s0/cases/`)
  - v9 fast tape-roll stress tests: [`runs/catch_roll/warp_v9/v9-16k-s0/tape_roll_fast/grid.mp4`](../../runs/catch_roll/warp_v9/v9-16k-s0/tape_roll_fast/grid.mp4), [`runs/catch_roll/warp_v9/v9-16k-s0/tape_roll/grid.mp4`](../../runs/catch_roll/warp_v9/v9-16k-s0/tape_roll/grid.mp4)
  - Earlier v4 clean barrier-blocking reference: [`runs/catch_roll/cpu_v1-v7/so101_catch_roll_ppo_v4-s0/examples/grid.mp4`](../../runs/catch_roll/cpu_v1-v7/so101_catch_roll_ppo_v4-s0/examples/grid.mp4)

---

## 3. Tipping Catch & Unified Reactive Policy (`so101_reactive`)

- **Task**: One goal-free policy across four scenarios (`roll`, `tip`, `wobble`, `still`) inferred purely from object motion (`elbows_sim/src/elbows_sim/tasks/so101_reactive.py`). Tipping objects (cylinders & boxes 12–60 cm tall, 2–8 cm wide) start past their tipping angle 8–14 cm from the ready gripper and count as caught when left at rest with axis < 70° from vertical and arm still (most catches prop the object against the open gripper; righting it back to < 10° free-standing was split into Task 1 above). Wobbles and still objects must never be touched.
- **How it was trained**: Multi-lane autoresearch PPO (`autoresearch/tasks/so101-reactive/`, best promoted commit `0e5b814b` on `ar/so101-reactive/critic`, 80 min × 3 seeds on L4): `(512, 512, 256)` ELU actor & asymmetric critic with 4 per-scenario value outputs, actor auxiliary head regressing current + future exact object state, per-scenario discounts (`γ = 0.99` roll, `0.97` tip, `0.98` wobble/still), and higher tip fall penalty (`8`–`15`). Tip-only hardware ceiling runs trained the same recipe on tips alone (80 min × 2 seeds).
- **Results**:
  - **Unified 4-scenario policy**: **74.1% ± 0.7%** combined (held-out `74.5%`): `roll 81%`, `tip 28%` (up to `34–35%` with tip fall penalty 15, trading ~7 pts on roll), `wobble 90%`, `still 97%` (< 1.5% false interventions).
  - **Hardware ceiling**: Stock SO-101 tip-only RL hits **31.4%**, near the 123-variant privileged expert ceiling (**34.6%**). 3× faster servos lift the expert ceiling to **58.6%** (RL `34.8%`); beyond ~3× speed, 5-DoF geometry limits sideways falls. Full analysis: [reactive-autoresearch-v2.md](../research/rl-policies/reactive-autoresearch-v2.md), [tip-ceiling.md](../research/rl-policies/tip-ceiling.md).
- **Videos**:
  - Best unified 4-scenario successes (roll, tip, wobble, still): [`runs/reactive/best_policy_videos/best_policy_successes.mp4`](../../runs/reactive/best_policy_videos/best_policy_successes.mp4) ([t=0.8s grid](../../runs/reactive/best_policy_videos/best_policy_grid_t0.8s.png))
  - Stock SO-101 tip-only RL catches (real-time & slow-mo): [`runs/reactive/tip_ceiling/rl_stock_videos/tip_rl_stock_realtime.mp4`](../../runs/reactive/tip_ceiling/rl_stock_videos/tip_rl_stock_realtime.mp4), [`runs/reactive/tip_ceiling/rl_stock_videos/tip_rl_stock.mp4`](../../runs/reactive/tip_ceiling/rl_stock_videos/tip_rl_stock.mp4)
  - Privileged tipping expert (stock vs 3× servos): [`runs/reactive/tip_ceiling/expert_stock/tip_expert_stock.mp4`](../../runs/reactive/tip_ceiling/expert_stock/tip_expert_stock.mp4), [`runs/reactive/tip_ceiling/expert_fast3/tip_expert_fast3.mp4`](../../runs/reactive/tip_ceiling/expert_fast3/tip_expert_fast3.mp4)

---

## 4. Reactive Intervention During Motion Tracking (`so101-intervention`)

- **Task**: Track a nominal reaching motion while deciding online whether to interrupt for a rolling cylinder (`autoresearch/tasks/so101-intervention/`, `elbows_sim/src/elbows_sim/tasks/so101_reactive_execution.py`). Each reset start is evaluated on four matched scenarios (`still`, `settle`, `save` under a `keep` goal, and `pass` under a `pass` goal into a side bin) — primary score requires passing all four with the same actor, including finishing the reach and holding for 300 ms.
- **How it was trained**: Paired demonstrations + DAPG-style PPO (seed 0, `20.48M` on-policy Warp steps; [system-1.md](../research/system-1.md)):
  1. **Paired BC init**: Collect 761 matched 5-case groups (`still`, `settle`, `save`, `pass`, and `abort` after 200 ms of approach; 3,805 episodes, 182,640 samples) and fit the added scene MLP for 5,000 Adam updates with the motion tracker frozen.
  2. **PPO with fading demonstrations**: 40 PPO batches (`std = 0.08`, critic from scratch) adding a decaying demo MSE term (weight `0.1 → 0` over batches 0–28, pure PPO for the final 12 batches).
- **Results**: **109/128 (85.2%)** passing all four matched scenarios on Warp (`still 128`, `settle 122`, `save 116`, `pass 126`, `both fast goals 114`), vs `46/128` for BC→PPO without fading demonstrations (`127/128` vs `51/128` on 128 fresh CPU starts). Demonstrates graded responses: staying on course for slow rolls, detouring/withdrawing without contact when a roll stops early, and stopping & releasing fast threats before resuming the reach.
- **Videos**:
  - 4-part showcase (roll speeds, contact-free detours, early external stop, 60 ms timing boundary): [`runs/reactive_execution/dapg-988c100535eb/responses/when-to-intervene.mp4`](../../runs/reactive_execution/dapg-988c100535eb/responses/when-to-intervene.mp4) (parts `01-roll-speeds.mp4` .. `04-timing.mp4` in the same folder)
  - Paired `keep` vs `pass` rollouts: [`runs/reactive_execution/dapg-988c100535eb/dapg-keep-pass.mp4`](../../runs/reactive_execution/dapg-988c100535eb/dapg-keep-pass.mp4)
