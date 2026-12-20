# Reactive autoresearch, task version 2 (2026-12-18 to 12-20)

Autoresearch lanes improving one SO-101 policy for all four `so101_reactive` scenarios: roll, tip, wobble and still.
The harness, task and rules are in `autoresearch/` (task `so101-reactive`; lane rules in `autoresearch/program.md`,
task notes in `autoresearch/tasks/so101-reactive/NOTES.md`). Each lane's own notebook is
`autoresearch/lanes/so101-reactive/<lane>.md` on its branch `ar/so101-reactive/<lane>`. The ledger
(`autoresearch/.ledger/so101-reactive.jsonl`) is local and gitignored; snapshots are in
[ledger/](ledger/).

## Setup

- **Task version 2** (5e8d035): no leans away from the arm, a standing object counts as up when its axis is within 70°
  of vertical, bases wholly on the table, smaller wobbles. The version is a hash of the frozen files' lock
  (`task.toml` excluded, so adding a profile doesn't reset the bars): `0b242b10ec69`.
- **Policy**: one actor for all scenarios. It isn't told the scenario; it infers it from the object's motion. Only
  the critic sees the scenario label and the exact object state, in training.
- **Score** (`reactive_score`): the mean over the four scenarios of each one's success rate. Roll and tip succeed when
  the object ends at rest (standing objects up) and the arm is still; wobble and still succeed only if the object is
  never touched. Evaluated on 4,096 fresh starts (about 1,024 per scenario), deterministic actor, plus a held-out set
  drawn from a secret salt.
- **Profiles**: proxy 40 min × 2 seeds (the inner loop), long 80 min × 2 seeds (bigger networks), promote 80 min × 3
  seeds. One L4 per seed on Modal. A change is kept only if it beats the lane's bar by 1.5 points.
- **Noise**: evaluation ±0.35; seed to seed ±1.06, which dominates. Differences under about 1.5 points between single
  proxy runs are not meaningful.
- **Learning curves**: from 2026-12-19 18:00, `train.py` saves a checkpoint every 10 min and the harness scores each on
  1,024 episodes after the main evaluation; the curve is kept in the ledger.

## Lanes

| Lane | Model | Focus | Best (proxy unless noted) | State |
|---|---|---|---|---|
| critic | Opus 5.5 → Fable 5.2 | critic design, discounts, value heads | 72.9 (promote **74.1**, held-out 74.5) | stopped 12-20 03:00 |
| history | Opus 5.5 → Fable 5.2 | observation history, then reward and discount | 72.7 (promote 72.7, held-out 73.1) | stopped 12-20 03:00 |
| size | Opus 5.5 → Fable 5.2 | network size, auxiliary heads | **73.7** (promote 73.6, held-out 73.6) | stopped 12-20 03:00 |
| optim | Opus 5.5 → Fable 5.2 | optimisers, learning rate, noise, sampling | 70.8 | paused 21:15, not progressing |
| arch | Fable 5.2 | SimBa, BroNet, SimbaV2, LayerNorm at the long budget | 74.4 (long, see below) | paused 21:15 |
| fasttd3 | Fable 5.2 | FastTD3 (off-policy) | 59.0 | paused 21:15, flat |
| fastsac | Fable 5.2 | FastSAC (off-policy) | 65.3 (promote 64.8) | stopped 12-20 03:00 |

All lanes were switched to Fable 5.2 on 2026-12-19 21:50. Until then the model was whatever Claude Code's default
was at launch; `autoresearch/scripts/launch.sh --model` now sets it.

About 210 runs and about 290 L4 GPU-hours (roughly $240) over the two days.

## Progress

| When | Score | Roll | Tip | Wobble | Still | Change (lane) |
|---|---|---|---|---|---|---|
| 12-18 19:34 | 50.9 | 43 | 2 | 72 | 87 | baseline: PPO, 256×256, task version 1 |
| 12-19 01:50 | 67.1 | 76 | 5 | 90 | 98 | 512-512-256 actor and critic, version 2 (size) |
| 12-19 03:16 | 67.3 | 76 | 5 | 90 | 98 | + one value head per scenario (critic) |
| 12-19 11:08 | 69.4 | 80 | 11 | 89 | 98 | + asymmetric critic on the critic observation, actor auxiliary loss regressing the exact object state (critic) |
| 12-19 16:27 | 71.0 | 73 | 24 | 89 | 98 | + γ 0.98 instead of 0.99 (history) |
| 12-19 17:50 | 71.3 | 74 | 23 | 90 | 98 | + auxiliary head predicting current and future object state (critic) |
| 12-19 20:08 | 72.7 | 70 | 34 | 90 | 97 | + fall penalty 15 on tips only (history) |
| 12-19 20:47 | 72.9 | 77 | 28 | 90 | 97 | + γ per scenario (roll 0.99, tip 0.97, others 0.98) and fall penalty 8 (critic) |
| 12-19 23:58 | **73.7** | 79 | 28 | 90 | 97 | + critic 1024-512-256 and TF32 matmuls (size, commit 1558fffa) |

Checks on the best setups:

- **Critic promotion** (12-19 16:23, the 69.4 setup): 69.9 on 3 seeds × 80 min, held-out 69.5. Held up.
- **History promotion** (12-19 23:49, the 72.7 setup): 72.7 on 3 seeds × 80 min (roll 73, tip 32), held-out 73.1.
  Held up, but 80 min gave nothing over 40 min.
- **History's setup at 80 min, 2 seeds** (arch lane, 21:42): 74.4 (roll 74, tip 35). The 3-seed promotion of the same
  setup scored 72.7, so this was partly a lucky draw.
- **Critic promotion** (12-20 02:40, the 72.9 setup: γ per scenario and fall penalty 8): **74.1 ± 0.7** on 3 seeds ×
  80 min (roll 81, tip 28), held-out **74.5**. The best verified result of version 2.
- **Size promotion** (12-20 02:06, the 73.7 setup: the same plus critic 1024-512-256 and TF32): 73.6 ± 0.2 (roll 81,
  tip 25), held-out 73.6. The bigger critic and TF32 add nothing over the critic lane's setup at 80 min.
- **FastSAC promotion** (12-20 02:48, the 65.3 setup): 64.8 ± 4.0 (roll 61, tip 13), held-out 65.0. No gain from
  80 min, and seeds vary widely.

All lanes were stopped on 2026-12-20 at about 03:00, after these runs. The best version-2 policy is the critic
lane's commit `0e5b814b` on `ar/so101-reactive/critic`.

## Findings

- **Tip went from 2% to 28-35%**, about the stock SO-101's tip-only ceiling (RL 31%, scripted expert 35%;
  [tip-ceiling.md](tip-ceiling.md)). What moved it, in order: the asymmetric critic plus the actor's auxiliary state
  regression (5% → 11%), γ 0.98 (→ 24%), and a larger fall penalty on tips (→ 34%). Lower γ and the penalty both make
  a fall cost more in the near term.
- **Roll and tip trade off inside one policy.** Setups built on history's tip penalty catch 31-35% of tips and 69-73%
  of rolls; setups on critic's per-scenario γ catch 77-79% of rolls and 28% of tips. A tip penalty of 25 gave tip 38%
  and roll 64%. Nothing has lifted both. The roll-only teacher reached about 83% (v1), so the combined policy gives up
  some roll.
- **Wobble and still are at their ceilings** (about 90% and 97%, under 1.5% needless moves) since the first hours.
- **Scores levelled at 72-74 from 12-19 20:00.** Since then every change has landed within seed noise of the best.
- **More training time helps little at this setup.** The 69.4 setup scored 69.8 at 80 min; the 72.7 setup's 3-seed
  promotion scored 72.7 at 80 min. Curves still rise at 40 min (typically 10 min 52 → 20 min 58 → 30 min 67 →
  40 min 72), but the gain from doubling is within noise.
- **Separate value outputs per scenario help; fully separate critics are a maybe.** Four outputs on one critic was
  kept early. Fully separate 512-512-256 critics per scenario, as in SuperSONIC, scored 73.2 against 72.9 (roll 78,
  tip 29): best proxy score at the time, but within noise. Per-scenario PopArt and per-scenario advantage scaling were
  worse; joint advantage normalisation stays.
- **Network size**: 512-512-256 beat 256×256 by 4-6 points. A bigger critic (1024-512-256) with TF32 gave the best
  score; 1024-1024-512 was worse (72.6). LayerNorm, BroNet (68.5), SimBa (61-69) and SimbaV2 (46.5) never beat the
  plain ELU MLP at the long budget.
- **Optimisation tweaks are spent**: separate optimisers, learning-rate bounds, an action-noise floor, scenario
  shares and failure-weighted sampling all landed within noise. Mixed noise levels per world collapsed (54-56).
  Removing the entropy bonus: 71.9.
- **Off-policy didn't catch PPO at this budget.** FastTD3 peaked at 59.0, FastSAC at 65.3 (66.7 unkept with smaller
  action steps); both stay under 16% on tips. What helped them: delta actions with a dead zone, the actor's auxiliary
  state regression, 3-step returns, γ 0.98. Their published wins use far more updates than 40 min on one L4 allows.
- **Trained weights are not kept.** Modal runs return only scores; to get a lane's policy, retrain its commit (one
  seed, 40 min, about $1).

## Righting baseline (2026-12-20)

Nick wants tips put back upright, not just caught. Measured on the size lane's best (1558fffa, retrained on seed 0,
score 73.3; 1,024 starts, 246 tips):

| Tip outcome | Share of tips |
|---|---|
| Success under version 2's rule (axis within 70°, at rest, arm still) | 27.6% |
| Final tilt under 30° | 8.5% |
| Final tilt under 10° | 0.4% |
| Final tilt under 10° and arm not touching | **0%** |

- 88% of successes still touch the arm at the end (propped); their final tilt has quartiles 28/36/45°. Only 12% show
  any push back toward upright.
- Success by object height: 12-24 cm 7%, 24-36 cm 37%, 36-48 cm 33%, 48-62 cm 34%.
- Videos (local): `runs/reactive/best_policy_videos/`.

Proposed, **not approved or started**: a righting task as a subclass in `elbows_learn/scripts/so101_reactive/righting/`
(outside the frozen files); success = axis within 10°, at rest, arm not touching; 6 s episodes; an upright reward term
plus a bonus for standing free; warm start from the best policy; a second variant that starts from propped states.
Two tip-only runs on Modal, about $6-8.

## What's next

Hill-climbing version 2 further is likely worth a point or two. The bigger levers, none started:

- Warm-start tips by behaviour cloning from the scripted expert, then RL (DAPG-style annealed BC loss).
- Task version 3: random arm starts, tips and wobbles from pushes after a wait, wobbles that don't tip, righting
  required for tip success ([overview](../overview.md), "Planned: task version 3").
- One promotion combining the best pieces: separate critics, the bigger critic, TF32, γ per scenario and the fall
  penalty.

## Continuing this work

- **State at handoff (2026-12-20):** all seven lanes are stopped with notebooks written and branches pushed. Nothing
  is training. Spend so far is about $370 of a ~$1k Modal budget. Ask Nick before any training run.
- **Best policy:** `0e5b814b` on `ar/so101-reactive/critic` (its `train.py` is the recipe). No weights are stored;
  `autoresearch/scripts/retrain.py so101-reactive <commit> <out_dir>` retrains one seed and saves `policy.pt`.
- **Restarting lanes:** `autoresearch/scripts/launch.sh [--model <model>] so101-reactive <lane>[:<focus>]`. Lanes
  cannot merge `main` at present: later commits changed `elbows_sim`, which the task lock hashes, so the harness
  rejects them. Re-lock together with version 3 (new task version, new baseline).
- **Decisions waiting on Nick:** the righting runs above; implementing version 3; the BC warm start for tips; the YAM
  run to 320 min; a 6-DoF SO-101 simulation; early stopping on checkpoint curves (held off); saving trained policies
  from harness runs.
- **Read first:** this file, [tip-ceiling.md](tip-ceiling.md), [reactive-teacher.md](reactive-teacher.md), the
  version-3 plan in [overview](../overview.md), then `autoresearch/program.md` and
  `autoresearch/tasks/so101-reactive/NOTES.md`.
