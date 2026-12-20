# Training throughput: CPU, Modal and MuJoCo Warp (2026-12-17/18)

Each v6/v7 seed took 40-60 min on the laptop. To run more seeds, longer runs and later vision students, we looked for
speed.

**CPU.** The MuJoCo CPU backend stepped envs one at a time in Python. MuJoCo releases the GIL while stepping, so
envs now step in groups on threads, each with its own model copy (`ELBOWS_SIM_THREADS`, default 4), bit for bit
the same results. At 128 envs: 7.3k env steps/s on one thread, 11.6k on four (M-series laptop). Most of the rest is
Python bookkeeping in the task and backend.

**Modal CPU containers** (`rl_modal_train.py`, one seed per container) were slower, not faster: Modal's cores step
MuJoCo at about half the laptop's speed (3.4k env steps/s single-threaded), and threading made it worse there (2.6k
on four threads). v7 trained this way at ~2.2k steps/s per seed against ~3.2k for three seeds sharing the laptop.
Useful only for running many seeds without the laptop.

**MuJoCo Warp port.** Catch-roll needed five things the Warp backend lacked: free-body state, per-world object size
and mass, per-world friction and contact softness, and the robot's contact force. MuJoCo Warp reads a model field
whose leading dimension is "*" from row `world % rows`, so giving such a field a row per world makes it vary per
env; every field we randomise is of that kind (except `dof_length`, unused here). Validation: the backend-facing
task tests run on both backends (Warp's per-env friction reads 0.2 and 0.5 off a sliding deceleration), and over 256
randomised starts v4 stops 82% on Warp against 83% on the CPU, hold-still 30% on both. Single episodes diverge by
millimetres to centimetres within a second (float32 against float64), so compare statistics, not trajectories.
Two problems found on the way (details in `.notes/lessons.md`, 2026-12-17):
- The default 64 constraint rows per world dropped contacts; the CPU backend needs up to 76, so catch-roll asks for
  128 (`SceneSpec.max_constraint_rows`).
- Warp's convex collision occasionally turns a world non-finite from an ordinary state (about once per 1-2.5M
  world-steps, after an "EPA_HORIZON" overflow; the horizon is a compile-time constant). `TaskEnv` now ends such
  episodes as truncated with no reward and counts them as `sim_failed`, so one NaN cannot reach a PPO update.

**GPU throughput (one L4, 22 GB, ~300 GB/s).** Catch-roll v8 settings, random actions:

| Worlds | Env steps/s | ms per step | Physics alone | GPU memory |
|---|---|---|---|---|
| 4,096 | 190k | 22 | 7.5 ms (540k steps/s) | 2.0 GB |
| 8,192 | 283k | 29 | 12 ms (680k) | 3.8 GB |
| 16,384 | 364k | 45 | 22 ms (740k) | 7.5 GB |
| 32,768 | 354k (before the last overhead cut) | 93 | 46 ms (710k) | 14.8 GB |
| 65,536 | out of memory | | | |

- Physics saturates the L4 at ~700k steps/s from ~16k worlds (`nvidia-smi dmon`: SM busy 100%, bandwidth ~2/3 in
  physics-only timing). Below that, a fixed ~15-20 ms per step of CPU work dominates and the GPU idles.
- Memory is ~0.45 GB per 1,000 worlds, far above a back-of-envelope estimate: measure, don't estimate.
- `nvidia-smi` utilisation only says a kernel was running; time per step against world count is the simpler
  saturation test. Warp's kernel compile takes ~4 min per fresh container unless its cache persists.
- Overhead cuts so far, keeping task code plain PyTorch: forward passes and resets replay as CUDA graphs like the
  step (16k to 45k env steps/s at 1,024 worlds), per-world model writes are queued and applied once before physics,
  and per-step constant tensors are gone (4,096 worlds: 146k to 190k). The rest is mostly the task's reset path
  (Python per-env randomisation). We chose not to graph-capture or `torch.compile` task code, to keep it easy to
  change.

**Batch size and PPO settings.** Our budgets were in env steps (`total_steps`); PPO's iterations follow as
steps / (envs x 32). One iteration is up to 5 epochs x 4 minibatches = 20 Adam steps (fewer if the KL early-stop
fires), on a batch doubled by mirror augmentation. At 128 envs a minibatch was 2,048 samples; at 4,096 envs the same
settings give 65,536 and only ~150 iterations in 20M steps, so on GPUs budgets should be set by updates, not steps
(v4 had ~4,000). Literature, from memory, to check: McCandlish et al., "An Empirical Model of Large-Batch Training"
(2018), where gains from bigger batches stop past the gradient noise scale, which is large in RL and grows during
training; Rudin et al., "Learning to Walk in Minutes Using Massively Parallel Deep RL" (2021): 4,096 envs x 24
steps, 4 minibatches, 5 epochs, learning rate adapted to a KL target of 0.01, with short per-env rollouts hurting
and gains flattening past ~100k-sample batches; Stooke and Abbeel (2018) and Andrychowicz et al. (2020) on large-batch
and on-policy settings. PPO now has that KL-adaptive learning rate (`desired_kl`) and a wall-clock limit
(`max_minutes`).

Plan (Nick: don't trust the paper blindly): 4k, 8k and 16k worlds, 32-step rollouts, 4 minibatches, KL-adaptive
learning rate from 1e-3 at desired KL 0.001, 0.01 and 0.1 (an order of magnitude either side), each run on its own
L4 for the same wall-clock time, compared by v8 success against time.

## Grid results and the plateau (2026-12-18)

All nine runs used catch-roll v8 on Warp, seed 0, one L4 each (runs in `runs/catch_roll/warp_v8_grid/`, on the `elbows-rl-runs`
volume). Training throughput including PPO updates: 101k, 136k and 160k env steps/s at 4k, 8k and 16k worlds.

- **KL target 0.1 collapsed** at every world count: the learning rate rose to its 1e-2 cap, the policy jumped (KL
  ~100), and success fell to ~0 after peaks of 23-84%. Stopped at ~20 min.
- **KL target 0.001 never learned** (2-8%): see the mirror-augmentation floor below. Stopped at ~20 min.
- **KL target 0.01 learned at every world count** and was cut at 40 min (Nick: enough). Success on v8's stillness
  measure, 1,024 starts under v8's conditions (`failures.py`): 86% at 4k, 87% at 8k, 89% at 16k worlds. All three
  passed ~75% within 5-10 min and changed little after ~20.

Why it plateaus (diagnosed on the three KL 0.01 policies):
- **In-training evaluation read ~10 points low.** `evaluate()` averaged whichever episodes finished first; envs whose
  object fell early could finish a second short episode before others' 200-step successes, so failures were
  over-counted (76-80% during training against 86-89% on fixed starts). Fixed: each env's episodes now count in
  order. This also skewed best-checkpoint choice and plateau stopping in v1-v7.
- **Learning stops by ~20 min: exploration noise collapses and the adaptive learning rate pins at its floor.** The
  policy's action std falls from ~0.25 to ~0.02-0.03 (normalised actions). Mirror augmentation reuses each sample's
  old log-probability for its mirror image, so any asymmetry in the policy counts as KL, and that grows as 1/std^2:
  at the trained std the mirrored half alone adds ~0.046 approximate KL, against 0.0005 at std 0.25, though the
  policy is nearly symmetric (mean actions differ by 0.002 from their mirror). The logged KL then stays above twice
  the 0.01 target even at lr 1e-5 (0.015-0.022, with 8-11% of ratios clipped), so the learning rate sits at 1e-5 from
  ~20 min on. The same floor (~0.004 at mid-training std) is why target 0.001 never learned.
- **What still fails is mostly hard geometry, not the randomisation.** At 16k worlds: 89% success, 6.0% fell
  untouched (the arm never changed the roll's path), 2.3% fell after a touch, 1.4% still moving, 1.1% at rest with
  the arm moving. A held arm would also have lost ~100% of the rolls that fell, and the policy fails only ~1% of starts
  a held arm stops. Failures concentrate in fast rolls (shortest quartile of time to the edge, < 1.06 s: 21-27% fail
  against 4-8% in the slowest) and rolls heading sideways or back toward the base (heading > 92 deg off straight away:
  15-21% fail against 4-9%), at large bearings. Distance, size, mass, friction and both delays barely matter (within a
  few points across their ranges). Whether those rolls are physically reachable in time is not yet measured.

Next: measure the KL for the learning-rate schedule on the original samples only (or compare the mirror against its
own collection-time log-probability), keep a floor on exploration, and bound what is reachable: for the missed
rolls, how close the gripper could get to the roll's path before the edge at the servos' speed limits.

Follow-ups (2026-12-18):
- **No mirror augmentation** (Nick: not needed, and no symmetry loss either). 16k worlds, KL target 0.01, 40 min:
  the learning rate stayed around 1e-3 to 4e-3 instead of pinning at its floor. On the same 1,024 starts: 87.3%
  success against 89.3% with mirroring, but fewer falls (7.4% against 8.3%; untouched falls 3.8% against 6.0%, and
  slow rolls caught more often), with more episodes ending with the arm still moving or the object creeping (5.2%
  against 2.5%). One seed each. Runs: `runs/catch_roll/warp_v8_grid/grid-v8-16k-kl0.01/` (mirror), `runs/catch_roll/warp_v8_grid/v8-16k-kl0.01-nomirror/`.
- **Hardcoded blocking expert** (`elbows_learn/scripts/so101_catch_roll/expert.py`): a feasibility probe, not a
  controller. It reads the object's initial state, solves IK for a gripper pointing down just ahead of the roll's
  path, and holds that pose; a start counts as stoppable if any of 8 variants (intercept time, wrist roll) stops it.
  On 512 starts the mirror policy failed 66 (54 fell). The expert stopped 19 of the 66 with the servos as modelled
  and 27 with a 4.7 rad/s speed cap (Nick: 4.7 is the servo's real cap; the ~1 Hz response is real). The block poses
  are reachable; the gripper just arrives too late (0.6-1.9 s against the roll's 0.3-0.65 s), so most remaining
  falls of fast or sideways rolls look out of reach for this arm.
- **Rig limits raised (2026-12-18, Nick):** robotd's commanded speed limit 3.0 to 4.0 rad/s (servo Goal_Speed cap
  2000 to 2700 steps/s, just above it) and Torque_Limit 600 to 800 (not 1000, to spare the gearboxes), in
  `hardware/setups/so101/setup.toml` and `actuators_robotd.toml` together. All catch-roll policies so far were
  trained under 600 / 3.0 rad/s. The fitted ~1 Hz servo response was measured at the old settings; re-fit it later.
- **v9: any rolling cylinder (2026-12-18).** Radius 1.5-5 cm, half-length 2-15 cm, 20-800 g log-uniform, solid to
  thin-walled, 30% of rolls aimed at the arm from the far side, bouncy contacts (damping ratio 0.3-1, restitution up
  to ~0.3), size observed with 10% error, no mass; Warp, 16k worlds, no mirror, KL target 0.01, 40 min (~183k env
  steps/s with updates; run `runs/catch_roll/warp_v9/v9-16k-s0/`). Best in-training evaluation 94.5% (128 episodes). On 2,048
  starts under v9's conditions (`failures.py --recipe so101_catch_roll_ppo_v9`): 87.6% success, 5.9% fell (2.3%
  untouched, 3.6% after a touch), 5.4% object still moving at the end, 1.0% arm not still. Size, length, mass and
  hollowness barely matter (failure 10-14% in every quartile): the policy generalises across the class. Bounce does:
  22% failure in the bounciest quartile (damping ratio < 0.47) against 6-7% in the two least bouncy, mostly objects
  still moving. Rolls aimed at the arm fail less (7% against 16%); a held arm alone stops 47% of v9's starts, and the
  policy fails 3.2% of those. Fast rolls (< 1.05 s to the edge) still fail most (21%). Exploration noise fell to
  std 0.01 by 30 min, with the learning rate still active (~4e-4).
- **One failure mode is the policy's, not the arm's**: rolls passing within ~20 cm of the base, heading back past
  it. The policy pans to follow with the arm outstretched, gripper 11-15 cm outside the roll's line, and never folds
  in. The roll is reachable all along its path, and an expert that first hovers 10 cm above the intercept point and
  then drops stops it, while one that goes straight there sweeps into the roll from behind and pushes it off.
