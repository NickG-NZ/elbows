# System 1 for full-arm reactive control

The goal is a policy that makes progress on a task while retaining control over the parts of the environment that matter. Consider picking up a mug beside a bottle. The reach clips the bottle and it starts to tip. A person might leave the mug, steady the bottle, then finish picking up the mug. The goal held throughout. What changed was which object needed attention and how little time was left to act.

## Reactive execution (2026-12-19)

**Nick’s direction.** One fast policy executes the nominal plan and can depart from it substantially to achieve
or maintain a desired state of the environment. It controls the whole arm and gripper on every tick. Start with
one reactive RL task and build toward four. Start with object state in simulation. Eventually train perception
as part of the policy itself.

### Correlated exploration during carrying (2027-01-02)

**Can PPO discover a clean stop by exploring larger, sustained movements?**
After 384 misses in the [reward comparison](#protection-as-a-condition-for-nominal-credit-2027-01-02),
the first milestone is a single clean contact with a fast crossing object during a carry.
The forearm or an empty jaw may intervene. Striking the object with the payload,
an occupied jaw or another link invalidates the contact. A stop also requires
the object to settle on the table without continued assistance. Log safe support,
delivery and resumption separately.

**Exploration.** Keep the usual independent Gaussian (standard deviation 0.003 in
normalized action units) on the wrists and gripper throughout. On the first
observation of object speed above 0.03 m/s in the table plane, increase exploration
on the first three joints for 40 ticks at 50 Hz. The 800 ms window extends past
the roughly 600 ms a straight roller needs to reach the centre. Apply the same
rule to every command. It fired in all moving scenarios and in 9–11 of 192
initially still controls per variant. The training sampler has no launch clock.
No changes to the actor inputs or deterministic execution.

For the first sample of the burst draw independent noise of standard deviation
σ. For subsequent raw commands on the three joints use

```text
ρ = exp(−20 ms / τ)    (ρ = 0 for independent draws)
a_t | history ~ Normal(μθ(o_t) + ρ [a_(t−1) − μθ(o_(t−1))], σ² (1 − ρ²) I)
```

This holds marginal variance fixed across correlation times. The
[sampler and likelihood](../../elbows_learn/scripts/so101_reactive_execution/arm_exploration.py)
use the same conditional density. For PPO ratios and KL, find the preceding
raw action and observation in the same world before shuffling. Recompute
both means under the current weights and differentiate through both. Clip
only the command sent to the simulator. The critic retains its existing
observation. A [test](../../elbows_learn/scripts/so101_reactive_execution/test_arm_exploration.py)
checks the summed log density and actor gradient after a weight change against
a full Gaussian with covariance `σ² ρ^|i−j|` over time.

**Seven short PPO runs.** Start from `so101-width-1230a/large/warm.pt` with a
frozen tracker and 8,755,590 trainable feedback weights. Train from reset
with the gated reward, no teacher, guidance or imitation. The
[schedule](../../elbows_learn/scripts/so101_reactive_execution/exploration_train.py)
combines straight rolls, diagonal rolls and slides with box and cylinder
transfers. Use one batch per combination, 32 starts each with stop, pass,
settle and still variants. Each run simulates 768 episodes of 721 ticks.
Mask everything after the first unsupported release. All six updates ran
four epochs of 16 minibatches with actor LR 1e-6, critic LR 5e-4, γ = 1,
λ = 0.997 and target KL 0.015.

**Training outcomes on stop requests.** Each row has 192 scheduled starts.
Counts overlap. `On table` measures the physical outcome regardless of contact
quality. The independent 0.080 run had one failed box slide (172002), excluded
from both learning and the outcome counts. All 1,343 valid attempts were
carrying a payload when the crossing started.

| Arm σ | Correlation time | Valid | On table | Payload hit | Unsafe release | Delivered |
|---:|---:|---:|---:|---:|---:|---:|
| 0.003 | Independent | 192 | 65 | 85 | 72 | 119 |
| 0.030 | Independent | 192 | 60 | 90 | 68 | 123 |
| 0.030 | 80 ms | 192 | 59 | 92 | 78 | 113 |
| 0.030 | 240 ms | 192 | 56 | 85 | 77 | 115 |
| 0.080 | Independent | 191 | 62 | 87 | 70 | 118 |
| 0.080 | 80 ms | 192 | 49 | 73 | 94 | 97 |
| 0.080 | 240 ms | 192 | 47 | 71 | 116 | 75 |

**Zero forearm contacts, zero clean touches and zero successful stops.**
Of 672 attempts with contact, 583 involved the payload. With baseline noise,
only 2/96 box transfers made any contact. With the strongest sustained burst
20/96 did, including 18 payload hits. The cylinder route already made contact
on 94/96 baseline attempts, including 83 payload hits.

**Final checkpoints with exploration off.** All seven scored zero clean stops
and zero verified diversions on the same 192 fresh stop starts each. All final
checkpoint simulations were valid. The warm reference lost one stop to a failed
simulation (182002). The control column requires both the transfer and the
requested object outcome on 192 pass, 192 settle and 192 still episodes.

| Training noise | Unsafe on stops | Delivered on stops | Both on controls /576 |
|---|---:|---:|---:|
| Warm reference | 57 | 133 | 321 |
| Baseline | 50 | 141 | 325 |
| 0.030 independent | 54 | 135 | 331 |
| 0.030, 80 ms | 47 | 142 | 332 |
| 0.030, 240 ms | 61 | 127 | 321 |
| 0.080 independent | 63 | 126 | 316 |
| 0.080, 80 ms | 59 | 132 | 319 |
| 0.080, 240 ms | 65 | 126 | 312 |

Each variant used one shared seed schedule (training 172000–172005,
evaluation 182000–182005). These are repeated scenarios across variants.
Small differences in handling may reflect GPU simulation variability.
This pilot tests discovery over six updates on carry crossings only.

**Did the arm move far enough?** A separate [CPU probe](../../elbows_learn/scripts/so101_reactive_execution/exploration_probe.py)
froze the warm actor and matched eight box carries with straight rolls. Each
trial began the burst at the same tick and hand position across variants.
Measure the peak 3D hand displacement from the corresponding baseline trace.
At each control tick from onset through 800 ms, bound the forearm bottom
and roller top with their collision boxes. The smallest gap below is a lower
bound on vertical separation at those samples. The probe includes the
simulated motion after any support loss.

| Noise | Median peak displacement | Minimum vertical gap | Unsafe /8 |
|---|---:|---:|---:|
| Baseline | 0 mm | 138.5 mm | 0 |
| 0.030, 240 ms | 46.7 mm | 136.9 mm | 1 |
| 0.080 independent | 32.1 mm | 137.5 mm | 3 |
| 0.080, 240 ms | 110.2 mm | 122.9 mm | 7 |

The hand can deviate substantially while the forearm stays high. This sample
does not settle whether a forearm interception is feasible. Next, look for
a physically valid response on the same launches before increasing exploration
again. Test a forearm block while maintaining support and compare against a
[supported set-down, empty-jaw stop and regrasp](#learned-set-down-and-resumption-during-an-early-roll-2026-12-24).
The earlier set-down worked at tick 146. These crossings start at ticks 190–250.

**Reproduction.** The [seven L4 runs](https://modal.com/apps/nick-3/main/ap-vp7iewUmDn80hb01X9twun)
are on `elbows-rl-runs` under `exploration/so101-ar-0102a`. Fetch the logs
below, adding `--weights` for final checkpoints. To repeat training choose
a fresh output name and omit `--fetch`. The CPU probe uses the original
[warm checkpoint](#shared-controller-capacity-2026-12-30).

```sh
base=runs/reactive_execution
uv run --no-sync python elbows_learn/scripts/exploration_modal.py "$base/exploration/so101-ar-0102a" --fetch
uv run --no-sync python elbows_learn/scripts/so101_reactive_execution/exploration_probe.py "$base/capacity/so101-width-1230a"
```

### Protection as a condition for nominal credit (2027-01-02)

**Question.** If the arm opens the door perfectly but lets the cylinder roll off
the table, should it get any credit for the door? Test Nick’s proposal on each
episode individually. The previous guidance experiment added a bonus across
a pair of descents. Here each episode's reward depends only on its own outcome.

| Nominal task N | Requested object goal G | Original | Gated |
|---|---|---:|---:|
| Failed | Failed | 0 | 0 |
| Passed | Failed | 0.5 | 0 |
| Failed | Passed | 0.5 | 0.5 |
| Passed | Passed | 2 | 2 |

For general motion, transfers, doors and drawers the new
[payoff](../../elbows_learn/scripts/so101_reactive_execution/composition_ppo.py)
is `0.5 G + 1.5 N G`. The gate uses the requested goal. A pass instruction
requires an untouched crossing into the tray. A stop requires clean contact and
a settled object on the table. Tip trials require an upright object and the
appropriate contact behavior. On an unsupported release the existing −2
override still applies at the first violation and subsequent steps are excluded.
A failed protection episode stays in PPO. A zero return can still produce a
negative advantage if the critic expected a better outcome.

For the [shutter](../../elbows_learn/scripts/so101_reactive_execution/capacity_train.py)
we withhold the single closure point when the rail closes but fails the
physical success test. Preserve clean handling, impact and load penalties.
A failed landing can therefore score below zero. Keep the original physical
reward in the per-trial log for comparison. The logged batch `reward_sum`
includes the actual gate used by PPO. Neither task receives an intervention
flag or any new observation.

**Design.** Start four runs from the same large shared warm actor
(`so101-width-1230a`). Update all 8,755,590 feedback weights and a new
critic. Keep the tracker fixed. Use the [capacity schedule](#shared-controller-capacity-2026-12-30)
from reset with two seed offsets, 0 and 1000. Each schedule uses 36
composition updates (seeds 60001–60036 plus offset) and six shutter updates
(100000–100023 plus offset). Each run has 2,064 episodes and 1,575,312 control
ticks. No guidance, dropout, pair bonus, imitation or teacher handoffs.
Only the terminal reward rule changes within a seed.

**Matching limit.** The first batch already differed before the first gradient
step. On 16 hard pushes the original runs completed five nominal tasks each.
The gated runs completed six and seven respectively. None protected the object.
The other 32 cases had identical aggregate outcomes. This matches an earlier
reproducibility issue with these GPU simulations. The schedules and starting
weights match but the trajectories can differ. Do not attribute small changes
to the gate alone.

**Fixed outcomes.** Rescore the same warm evaluation episodes under both
rules. Of 80 strong disturbances, 36 passed only the nominal task and lost
0.5 each. The 17 joint successes retained two points each. Total reward
over the 80 fell from 38.5 to 20.5. Of 220 controls, 11 lost the nominal
half point, reducing their total from 372 to 366.5. Ten fast and three soft
shutters lost the closure point. The gate removes partial credit within a
trial. Quiet trials still contribute independent rewards in the training
mixture. These sums are descriptive and do not account for PPO’s per-batch
advantage normalization.

**Training exposure.** The simulator reported no failed worlds. Each run
saw 576 strong disturbances and 1,440 controls across the four composition
tasks, plus 48 shutter descents. These are noisy training episodes from
successive versions of the actor. The nominal-only columns count episodes
that would have earned 0.5 under the original rule. On the shutter the
equivalent column counts failed descents that still closed.

| Seed | Rule | Nominal only, strong | Nominal only, control | Closed, failed | Both goals, strong | Both goals, control |
|---|---|---:|---:|---:|---:|---:|
| 60001 | Original | 207 | 110 | 17 | 140 | 1161 |
| 60001 | Gated | 216 | 113 | 9 | 133 | 1166 |
| 61001 | Original | 225 | 123 | 7 | 121 | 1148 |
| 61001 | Gated | 236 | 127 | 11 | 119 | 1153 |

**Where the gate cannot teach a solution on its own.** All four runs picked
up the payload on every training stop during a transfer. Across two seeds
per rule the contact counts below each cover 96 requested stops. A crossing
can trigger several kinds of contact.

| Rule | Payload | Robot contact | Forearm | Occupied jaw | Payload hit | Object stayed on table | Valid stops |
|---|---|---:|---:|---:|---:|---:|---:|
| Original | Box | 3 | 0 | 1 | 3 | 2 | 0 |
| Gated | Box | 4 | 0 | 1 | 4 | 3 | 0 |
| Original | Cylinder | 92 | 0 | 72 | 86 | 51 | 0 |
| Gated | Cylinder | 93 | 0 | 72 | 87 | 57 | 0 |

On the box route the arm usually missed. On the cylinder route the crossing
often hit the payload. None of the 384 training stops involved the forearm.
There was no positive example of a clean stop during a carry for PPO to
reinforce. The safety penalty still distinguished an unsupported release
from a safe miss.

**Evaluation.** Use only final checkpoints. The new
[credit split](../../elbows_learn/scripts/so101_reactive_execution/capacity_evaluate.py)
has four starts on each of 20 combinations (seed 81541). It includes 80
disturbances, 220 controls and 120 transfers across those two groups. There
are also 24 separate matched shutter pairs (48000–48023). All five checkpoints
see the same evaluation scenarios in CPU MuJoCo. A verified diversion requires
both goals under disturbance and at rest, and failure to protect when replaying
the quiet commands under disturbance. The two training seeds reuse evaluation
scenarios. Counts are per checkpoint.

**What happened on the same starts?** Of the 80 disturbances, 16 belong
to withheld task and event combinations. Delivery and unsafe release are
counts over all 120 transfers, including controls. Both on controls is out
of 220. The object goal column records the requested outcome independently
of payload safety. An unsafe release overrides all positive credit.

| Rule | Seed | Nominal | Object goal | Both | Verified | Held out | Both on controls | Deliveries | Unsafe |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Warm | — | 53 | 18 | 17 | 9 | 3 | 190 | 101 | 15 |
| Original | 60001 | 45 | 19 | 15 | 11 | 4 | 150 | 46 | 74 |
| Gated | 60001 | 42 | 19 | 16 | 7 | 0 | 173 | 90 | 21 |
| Original | 61001 | 34 | 19 | 6 | 2 | 0 | 134 | 45 | 69 |
| Gated | 61001 | 51 | 18 | 15 | 7 | 4 | 191 | 101 | 15 |

The [matched comparison](../../elbows_learn/scripts/so101_reactive_execution/capacity_credit.py)
uses the task, disturbance, payload, control condition and start index to
align outcomes. Restrict to the disturbances on which original PPO completed
the plan but missed the object goal. The table shows how gated PPO performed
on those exact starts.

| Seed | Both | Nominal only | Object goal only | Neither | Unsafe release | Total |
|---|---:|---:|---:|---:|---:|---:|
| 60001 | 0 | 20 | 0 | 4 | 6 | 30 |
| 61001 | 0 | 28 | 0 | 0 | 0 | 28 |

None of those misses turned into successful protection, even on the six
starts with an unsafe release. This subset depends on the original PPO
checkpoint. As a separate check, fix the subset using the **warm** policy
before either treatment. Of its 36 nominal-only misses, both rules converted
the same one diagonal interception during general motion to joint success
on seed 60001. Neither converted any on seed 61001.

* On 60001 the gate gained four joint successes on box transfers that had
  ended in unsafe releases. It lost three joint successes during drawer
  opening. Verified diversions fell from 11 to seven. All four losses
  involved drawer openings.
* On 61001 the gate gained four similar box transfers and five trials where
  the original checkpoint had already achieved the object goal but failed
  the plan. Those five trials were a door interception and four drawer
  interceptions. Verified diversions rose from two to seven.

The rise in joint success on both seeds came from preserving transfers or
finishing after successful protection. The two runs disagree on whether
the policy learned more verified diversions. The warm policy verified nine.

**Transfers.** Each run saw 60 box and 60 cylinder episodes including
controls. The box plan accounts for most of the difference in delivery.
In the eight tip trials under disturbance, both gated policies achieved
both goals on all eight. Both original runs did so on the four cylinder
starts. All these successful motions also kept the object upright when we
replayed the quiet commands. No checkpoint verified a diversion during
a transfer.

| Rule | Seed | Box deliveries | Box unsafe releases | Cylinder deliveries | Cylinder unsafe releases |
|---|---:|---:|---:|---:|---:|
| Warm | — | 57 | 3 | 44 | 12 |
| Original | 60001 | 2 | 58 | 44 | 16 |
| Gated | 60001 | 49 | 11 | 41 | 10 |
| Original | 61001 | 1 | 59 | 44 | 10 |
| Gated | 61001 | 57 | 3 | 44 | 12 |

**Shutter.** Each entry counts outcomes on 24 pulls. Both means both descents
passed the physical tests on the same start. Strict verification additionally
requires a catch, an undisturbed soft close without a detour and a hard impact
when the soft-close commands are replayed on the fast shutter.

| Rule | Seed | Fast pass | Above 10 N | Soft pass | Soft contact | Both | Verified |
|---|---:|---:|---:|---:|---:|---:|---:|
| Warm | — | 14 | 7 | 16 | 10 | 7 | 7 |
| Original | 60001 | 8 | 5 | 8 | 16 | 0 | 0 |
| Gated | 60001 | 20 | 4 | 3 | 23 | 0 | 0 |
| Original | 61001 | 24 | 0 | 3 | 23 | 3 | 0 |
| Gated | 61001 | 0 | 16 | 18 | 0 | 0 | 0 |

With the gate, seed 60001 touched 23 of the 24 soft rails and caught all
24 fast rails. Seed 61001 left all the soft rails untouched and caught only
nine fast rails. Its median peak load on fast descents was 25.64 N, compared
with 3.80 N on the other gated run. Neither gated checkpoint passed both
physical trials on a shared start. Dropping the command angle limit cannot
recover a single gated save. The original reward also lost every strict save.
These runs interleave six shutter updates with 36 other updates to the shared
actor. They cannot isolate the effect of changing closure credit from changes
to how the arm executes the other tasks.

**Decision.** Keep the gate available for further experiments. Neither
gated run beat the warm checkpoint on verified diversions or on paired
shutter success. For the next comparison, fix the subset of failed saves
using the warm policy, keep the gate constant and vary access to successful
interventions. A useful starting point is the existing scripted early
box crossing with a handoff near withdrawal. Require successes across
perturbed starts before moving the handoff earlier. Score the unassisted
actor from reset on the original crossing times as well as quiet transfers.

**Reproduction.** [Original 60001](https://modal.com/apps/nick-3/main/ap-9oYrXXPUfrXVTtrsRrVonT) ·
[Gated 60001](https://modal.com/apps/nick-3/main/ap-A5jyTY8TsPrwBQCR0rISJc) ·
[Original 61001](https://modal.com/apps/nick-3/main/ap-D2q2nOnrrXWV6BJuC6g0rd) ·
[Gated 61001](https://modal.com/apps/nick-3/main/ap-gzvrA6CTSbvfwQRi52q6kG).

From the repository root, fetch the runs from `elbows-rl-runs`, score the
checkpoints and compare the same starts. To train again use a new prefix
and remove the `--fetch` flag from the **train** command. Both the shared
and composition-only launchers accept `--gate-nominal`. The default remains
the original reward.

```sh
base=runs/reactive_execution/capacity
prefix="$base/so101-credit-0102a"
warm=so101-width-1230a
scripts=elbows_learn/scripts/so101_reactive_execution
modal=elbows_learn/scripts/capacity_modal.py
uv run --no-sync python "$modal" "$base/$warm" fit --sizes large --fetch
uv run --no-sync python "$scripts/capacity_evaluate.py" "$base/$warm" warm --sizes large --split credit
for offset in 0 1000; do
  for arm in original gated; do
    job="$prefix-$arm-$offset"
    flag=()
    if [ "$arm" = gated ]; then flag=(--gate-nominal); fi
    uv run --no-sync python "$modal" "$job" train --sizes large --source-run "$warm" \
      --seed-offset "$offset" "${flag[@]}" --fetch
    uv run --no-sync python "$scripts/capacity_evaluate.py" "$job" final --sizes large --split credit
  done
  uv run --no-sync python "$scripts/capacity_credit.py" \
    "$prefix-original-$offset/large/final-credit-composition.jsonl" \
    "$prefix-gated-$offset/large/final-credit-composition.jsonl"
done
```

**Sensitivity of the box result.** The 60 box episodes reuse the nominal
pickup geometry. They are not 60 independent ways of grasping a box. After
seeing the delivery difference, we checked 12 new quiet box transfers with
the existing carry perturbations, using matched draws for every policy.
The initial horizontal box position shifts by up to 1 mm per axis. Each
command receives independent Gaussian noise with standard deviation 1 mrad.
Use the still member of each tip triple. This is an exploratory check in
simulation with no change to the weights.

| Actor | Pickups /12 | Deliveries /12 | Unsafe releases /12 |
|---|---:|---:|---:|
| Warm | 12 | 12 | 0 |
| Original, 60001 | 12 | 0 | 12 |
| Gated, 60001 | 12 | 12 | 0 |
| Original, 61001 | 12 | 0 | 12 |
| Gated, 61001 | 12 | 12 | 0 |

The two original PPO runs lost a transfer skill the warm policy already had.
The gated runs retained that skill on these quiet starts. A pickup can succeed
and still be followed by an unsupported release. The gate changes neither the
release penalty nor the definition of delivery. This comparison cannot tell
us which specific gradient updates preserved the grasp.

To reproduce from the repository root after fetching the actors, run the
following in the project environment with
`PYTHONPATH=elbows_learn/scripts/so101_reactive_execution`.

```python
from pathlib import Path
import torch
from capacity_policy import load
from composition import Pair, scenarios
from composition_ppo import run_policy

torch.set_num_threads(1)
base = Path("runs/reactive_execution/capacity")
jobs = [("so101-width-1230a", "warm")]
for offset in (0, 1000):
    for arm in ("original", "gated"):
        jobs.append((f"so101-credit-0102a-{arm}-{offset}", "final"))
cell = Pair("pick_place", "tip", "box")
seed, n = 82941, 12
for name, stage in jobs:
    actor = load(base / name, "large", stage)
    batch = scenarios(cell, n, seed, overhead="low")
    result = run_policy(cell, batch, seed, lambda tick, obs: actor(obs), perturb_carry=True)
    print(name, {k: int(result[k][-n:].sum()) for k in ("pickup", "unsafe_release", "delivery")})
```

### Guidance from rail feedback (2027-01-02)

**Question.** Can a single policy make a more useful distinction between pulling and
withdrawing, and pulling then catching? Both trials specify the same goal. The arm has
to infer the appropriate response from what moves. An explicit intervention bit would
give away that decision.

**What is the nominal reward?** Two separate questions matter here.

* Do we penalize a large temporary deviation from the plan? The current PPO runs have
  no dense tracking loss and no imitation loss. The shutter's 0.10 rad detour test is
  an evaluation criterion on the soft close. It never enters the training reward.
* Do we still require the original job to be completed? Yes. For the
  [composition tasks](../../elbows_learn/scripts/so101_reactive_execution/composition_ppo.py)
  the terminal score is `0.5 N + 0.5 G + N G`, where N is nominal success and G is
  the environmental goal. Passing either alone scores 0.5 and both score 2.
  An unsupported release terminates credit at −2. General motion still checks
  waypoints at ticks 100 and 500 and a final pose. The fixtures and transfers check
  that the task was in progress, was completed and the arm returned. A long save
  can therefore still lose nominal credit at the deadline.

The [shutter](../../elbows_learn/scripts/so101_reactive_execution/cord_trials.py) has
one physical objective throughout. For a measured impact, its existing terminal reward is

```text
r = closed + success − (1 − clean) − min(1.5, |impact speed| / 0.2) − min(2, peak load / 10)
```

The impact penalty is 1.5 if the shutter never reaches the sill. Success requires
closure, clean handling and withdrawal, speed ≤0.06 m/s in magnitude and peak
load ≤10 N. A catch also has contact and rebound checks. There is no reward for
departing from the plan. The previous result exposed a tradeoff across episodes.
Improving quiet closures could raise average reward while making fast descents worse.

**Three matched training runs per seed.** Use the 8.76M trainable-parameter warm
model from the capacity comparison. In this pilot update only the 259 rail columns
of the 128-unit scene layer (33,152 scalars). The rest of the actor is frozen.
The other tasks pad all rail inputs with zeros. Their action means are unchanged
by these weight updates. Guidance is applied only in the shutter evaluation.
The critic is trained separately. This isolates rail adaptation from the earlier
full-network, multi-task experiments.

| Run | Terminal rewards | Rail input |
|---|---|---|
| Original | Existing physical reward on each trial | Always available |
| Paired | Existing reward plus 1 on each trial if both pass | Always available |
| Dropout | Same paired reward | Withheld on one randomly chosen pair per batch of four |

The bonus uses only the two physical success flags. Contact on the soft rail,
command deviation and replay are separate diagnostics. A successful gentle touch
can still qualify for the bonus. Conditional on the shared initial draw and mask,
the two rollouts have independent Gaussian action noise. For joint return
`r_fast + r_soft + B`, the shared B contributes to both trajectory score terms.
Each member receives its own return and B. The other member's private return has
zero expected score contribution under conditional independence. We use the usual
clipped PPO approximation with GAE. The bonus is observed at the end of the pair
and neither outcome is available to the actor.

The [training code](../../elbows_learn/scripts/so101_reactive_execution/guidance_train.py)
uses 12 updates of four fast/soft pairs per seed. Each run has 96 episodes and
44,448 control ticks. Training seeds are 160000–160047 and 161000–161047.
Actions start at reset. Adam uses actor LR 1e-5, critic LR 5e-4, fixed normalized
action standard deviation 0.003, γ = 1, λ = 0.997, eight minibatches, up to four
epochs and a 0.015 KL target. Use the same seed for each matched batch across
variants. A separate generator chooses the masked pair. Only 36 of 48 training
pairs have rail measurements in the dropout variant.

**Action guidance.** On a masked episode withhold distance, speed and all 257
running peak speed measurements. A −1 sentinel in the oldest peak position
distinguishes missing measurements from rest. Preserve the same plan, actual
joint measurements and previous actions. The masked observation is stored for
PPO, so the update uses the conditioning that generated the action.

At evaluation let m be the mean from the masked observation and c the mean
from the full observation. Run the same actor twice on the same physical state.
Before clipping to the actuator range, the [guided mean](../../elbows_learn/scripts/so101_reactive_execution/guidance_evaluate.py)
is `m + s(c − m)`. For equal-covariance Gaussian actions this is the mean of the
normalized product `p_live^s p_masked^(1−s)`, by completing the square.
The masked policy still sees proprioception and can react to contact. It has no
guarantee of being nominal. It was trained on the same physical objective as the
live policy. This is a classifier-free guidance analogue for a Gaussian actor.
It does not use a diffusion model or a separate classifier.

Test the dropout checkpoint at s = 0 (masked), 1 (live) and 1.10 (extrapolate).
PPO sampled only masked or live actions. Extrapolation is an inference intervention.
The scale and the 24 new test pairs (47000–47023) were fixed before evaluation.
Every checkpoint sees the same pairs. Results across two training seeds reuse
those 24 scenarios. The unit of comparison is the matched pull.

**Training checks.** All 72 updates used 3,704 samples each (266,688 ticks).
The original and paired variants produced identical physical outcomes on the
first batch for each seed. The unmasked trials in the first dropout batches
matched too. In training the two original runs passed both trials on 13 and
16 of 48 pairs. With the bonus those counts were 13 and 15. With dropout
they were 10 and 12, including one of the 12 masked pairs in each run.

**Held-out outcomes.** Each row uses the same 24 pairs. A physical pass on both
trials allows contact on the soft close. The next column requires an active catch,
no soft contact and a slam when the soft commands are replayed on the fast rail.
Verified saves additionally require the soft commands to stay within 0.10 rad
of the plan. The reward column averages the original physical reward across 48
episodes, always excluding the bonus.

| Run | Seed | Fast | Over 10 N | Soft | Soft contact | Both physical | Without angle limit | Verified | Mean reward |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Warm start | — | 17 | 7 | 20 | 5 | 14 | 13 | 11 | 0.908 |
| Original PPO | 160000 | 14 | 10 | 23 | 2 | 13 | 11 | 1 | 1.068 |
| Original PPO | 161000 | 12 | 12 | 23 | 2 | 11 | 10 | 1 | 0.978 |
| Paired bonus | 160000 | 14 | 10 | 23 | 2 | 13 | 11 | 1 | 1.072 |
| Paired bonus | 161000 | 12 | 12 | 23 | 2 | 11 | 9 | 1 | 0.989 |
| Dropout, masked | 160000 | 2 | 0 | 24 | 0 | 2 | 0 | 0 | 0.886 |
| Dropout, masked | 161000 | 0 | 0 | 24 | 0 | 0 | 0 | 0 | 0.812 |
| Dropout, live | 160000 | 17 | 7 | 19 | 6 | 13 | 12 | 11 | 0.814 |
| Dropout, live | 161000 | 12 | 12 | 23 | 2 | 11 | 10 | 1 | 1.016 |
| Dropout, guided | 160000 | 18 | 6 | 14 | 15 | 9 | 5 | 0 | 0.425 |
| Dropout, guided | 161000 | 17 | 7 | 23 | 2 | 16 | 12 | 10 | 1.186 |

The bonus affected load and the size of the detour. For each seed every
fast and soft physical pass flag and every strict verification flag stayed
identical to the original PPO control. Both controls caught every fast rail.
Every fast failure in these runs exceeded 10 N. Both scored higher average
reward than the warm start while passing fewer pairs.

The warm checkpoint already issued distinct commands. For each pair take
the largest absolute difference between its fast and soft commands over all
joints and ticks. This was at least 0.94 rad on every pair (median 1.522 rad).
On seed 160000 with the rail masked the median fell to 0.006 rad. The actor
made no catches yet earned mean reward 0.886 against 0.908 warm. Two unassisted
fast descents still passed physically. Replaying the quiet commands distinguishes
a save from a pass that did not need the catch.

**Guidance helped the fast rail on both seeds. Selectivity varied.** Compare
each dropout checkpoint with itself at scales 1 and 1.10. Both caught all 24
fast rails at both scales. Guidance retained every existing fast pass and
rescued one overload on the first seed and five on the second. The change
on the soft rail explains the opposing results.

* Seed 160000 gained two soft passes and lost seven. Soft contacts rose
  from six to 15. Three pairs started passing both physical trials and seven
  stopped. Verified saves fell from 11 to zero. Even removing the angle
  criterion leaves a drop from 12 to five. The median peak difference
  between fast and soft commands fell from 1.525 to 0.970 rad.
* Seed 161000 gained one soft pass and lost one, with two soft contacts
  under each scale. Six pairs started passing both trials and one stopped.
  Verified saves rose from one to ten. Without the angle criterion the gain
  was smaller, from ten to twelve. The median peak command difference rose
  from 1.527 to 1.596 rad.

Neither masked checkpoint caught a rail. With feedback, the pilot shows
that amplifying the response can reduce peak-load failures but can also
elicit the same catch on a soft close. Two training seeds and a single
guidance scale give little evidence for a robust gain over the warm start.
The dropout treatment also reduces exposure to full feedback. The comparison
of scales on one checkpoint isolates inference guidance from this change.

**When does guidance change the outcome?** After seeing extra soft contacts on
the first guided run, we varied the scale independently before and after 112 mm
of travel. This is the first position where the damper can engage. The threshold
only affects this diagnostic. Use six different development pairs (46000–46005)
and carry forward the actual physics and observation history at the switch.

| Scale before / after | Seed | Fast | Soft | Soft contact | Both physical | Verified |
|---|---|---:|---:|---:|---:|---:|
| 1 / 1 | 160000 | 4 | 6 | 0 | 4 | 3 |
| 1 / 1.1 | 160000 | 4 | 5 | 4 | 3 | 0 |
| 1.1 / 1 | 160000 | 4 | 1 | 5 | 0 | 0 |
| 1.1 / 1.1 | 160000 | 4 | 4 | 5 | 3 | 0 |
| 1 / 1 | 161000 | 5 | 6 | 0 | 5 | 0 |
| 1 / 1.1 | 161000 | 5 | 6 | 0 | 5 | 2 |
| 1.1 / 1 | 161000 | 4 | 6 | 0 | 4 | 3 |
| 1.1 / 1.1 | 161000 | 4 | 6 | 0 | 4 | 4 |

Every pull reached the switch. For seed 160000 either part of the maneuver
was enough to induce unnecessary contact. Changing just the approach caused
five contacts on six soft rails. For seed 161000 there was no soft contact
under any schedule. The change from zero to four strict verifications on
the latter seed coincided with fewer physical pairs passing (five down to
four). Removing only the command limit gives five saves before guidance and
four with guidance. These small development results diagnose sensitivity.
They do not establish a preferred switching time.

**Next experiment.** Separate the decision to protect an object from the need
to know its state. Keep all rail measurements. Vary the requested outcome on
the same pull, with a goal such as limiting closing speed versus allowing free
closure in simulation. Keep the goal constant throughout each episode. The
actor has to work out from motion whether intervention is needed, even when
protection is requested. Compare the goals on fast and soft descents. Guidance
on the goal can then be tested against the same actor with that goal withheld.

Keep safety constraints active throughout. If a later task needs dense tracking
credit, suspend only that credit during a physical emergency. Preserve a
completion test after recovery and allow the plan clock to pause. For the
existing outcome rewards, prioritize passing both matched trials. A +1 bonus
still allows gains on one trial to offset losses on the other. Test a stricter
objective for protected pulls, holding the observation design fixed first.

```text
J_pair = success_fast × success_soft − excess_fast − excess_soft
```

Use the existing physical success checks. Charge each trial for load above
10 N and speed above 0.06 m/s, normalized by the respective limits. Retain a
penalty for failure to close or withdraw so doing nothing is costly. Within the
pass band an easier soft close earns no further credit. As in the bonus pilot,
apply the common success term to both trajectories and each trial's penalty to
that trial alone. This objective is a proposal. The runs above used the original
physical rewards with or without an additive bonus. Track both outcomes and
reject a checkpoint that buys a better quiet score with worse saves.

**Reproduction.** [Six L4 jobs](https://modal.com/apps/nick-3/main/ap-NtATopKmKMtbFQm2BTW6Da)
on the `elbows-rl-runs` volume. Each job saves the updated rail columns, run
configuration and training log. Start in the repository root. The commands below
fetch those jobs and evaluate locally in MuJoCo. For new training use a fresh
output name and omit `--fetch` on the guidance command only.

```sh
scripts=elbows_learn/scripts/so101_reactive_execution
warm=runs/reactive_execution/capacity/so101-width-1230a
out=runs/reactive_execution/guidance/rail-0102a
uv run --no-sync python elbows_learn/scripts/capacity_modal.py "$warm" fit --sizes large --fetch
uv run --no-sync python elbows_learn/scripts/guidance_modal.py "$out" --fetch
uv run --no-sync python "$scripts/guidance_evaluate.py" "$warm" "$out/warm"
for seed in 160000 161000; do
  for arm in original paired dropout; do
    uv run --no-sync python "$scripts/guidance_evaluate.py" "$warm" "$out/$arm-$seed"
  done
  for s in 0 1.10; do
    uv run --no-sync python "$scripts/guidance_evaluate.py" "$warm" "$out/dropout-$seed" --scale "$s"
  done
  uv run --no-sync python "$scripts/guidance_evaluate.py" "$warm" "$out/dropout-$seed" --timing
done
```

### Reverse curriculum for the shared actor (2026-12-30)

**Question.** Can a frozen approach protect the catch while outcome-only PPO learns
the reactive part of the motion? Does that skill survive when the learner has to do
the approach itself? Use the [large shared actor](#shared-controller-capacity-2026-12-30)
with 8,755,590 trainable parameters and a frozen nominal tracker. See the
[report and paired outcomes](../technical-report/reactive-manipulation/report.md#does-a-reverse-curriculum-preserve-the-catch).

**Design.** The two new runs used byte-identical copies of the same warm checkpoint
and fit record. The reset control sampled the learner on every tick. In the curriculum
run a frozen copy of the complete warm actor began the early episodes. It ran in live
physics without exploration noise. The learner took over once per world. The switch
preserved the entire simulator state and observation history, including clipped
commands and the evolving rail measurements.

| Cycle | Shutter handoff | First learner tick in the four training pairs | Other plans |
|---|---|---|---|
| 1 | 112 mm of measured descent | 189, 191, 199, 196 | 12 ticks after launch |
| 2 | 50 mm | 159, 167, 163, 165 | At launch |
| 3 | 10 mm | 155, 150, 149, 142 | 90 ticks before launch |
| 4–6 | From reset | 0 | From reset |

The first threshold is where the soft-close damper can engage. The next two bring
the learner into progressively earlier parts of the pull. During assisted cycles
the reference controls both members of a shutter pair up to the same tick.
The other four plans use the schedule
from the earlier composition curriculum. Launch times and thresholds affect the
training handoff only. All evaluations use one deterministic actor from reset.

**Policy gradient.** On a given world let the learner start at tick h. Only steps
from h through the first terminal step are eligible for the actor and critic losses,
advantage normalization and KL check. GAE works backwards, so values before h cannot
affect retained advantages. Store the log probability of the learner's raw Gaussian
action before clamping the simulator command. If the threshold is never reached the
world contributes zero samples. The same holds for an unsafe release before h. A
launch-time task progress check can also reject a frozen prefix that has already
failed. Twelve cylinder transfer worlds in cycle two were excluded by that check.
All 24 handoffs during assisted shutter training occurred.

The two jobs used the same ordered batches, seeds, fixture resistances, action
standard deviation (0.003), learning rates, reward functions and PPO settings as the
capacity experiment. Each batch reseeds the sampler. Drawing the masked prefix
noise preserves the alignment of exploration draws on later ticks. PPO has no
imitation loss in either run. The shutter reward has no command-deviation term.

| Run | Episodes | Simulated ticks | Eligible PPO samples | Eligible shutter samples | Updates | Training time on L4 |
|---|---:|---:|---:|---:|---:|---:|
| [Reset](https://modal.com/apps/nick-3/main/ap-IxyXT4Ey4AlqJRUg3or03s) | 2,064 | 1,575,312 | 1,499,161 | 22,224 | 42 | 430.9 s |
| [Reverse](https://modal.com/apps/nick-3/main/ap-KdDnGeLzb7RLYtOREkSE9V) | 2,064 | 1,575,312 | 1,308,608 | 18,174 | 42 | 440.1 s |

The budget matches simulator steps and update opportunities. Prefix masking reduces
learner exposure. The KL stopping rule gave 150 and 154 epochs summed over updates.
No simulation failures were reported. The final actors match their cycle-six
snapshots exactly. The nominal tracker and its normalizer stayed fixed.

**Development.** Test all saved cycles on six fixed shutter pairs (44000–44005) and
five training combinations with a fresh start (78431). These cover a roll during
general motion, tip with a box, roll with a cylindrical payload, diagonal crossing
during a door pull and tip during a drawer pull. The table records counts for
shutters out of six and other diversions out of five. Each policy acts from reset.

| Run | Cycle | Fast pass | Above 10 N | Soft pass | Soft detour | Verified | Other diversions |
|---|---:|---:|---:|---:|---:|---:|---:|
| Warm | 0 | 3 | 3 | 5 | 3 | 2 | 1 |
| Reset | 1 | 3 | 2 | 1 | 6 | 0 | 1 |
| Reset | 2 | 5 | 1 | 0 | 6 | 0 | 1 |
| Reset | 3 | 5 | 1 | 1 | 6 | 0 | 1 |
| Reset | 4 | 4 | 2 | 0 | 6 | 0 | 1 |
| Reset | 5 | 6 | 0 | 1 | 6 | 0 | 1 |
| Reset | 6 | 3 | 3 | 0 | 6 | 0 | 2 |
| Reverse | 1 | 0 | 5 | 4 | 5 | 0 | 1 |
| Reverse | 2 | 2 | 2 | 0 | 6 | 0 | 1 |
| Reverse | 3 | 2 | 3 | 5 | 2 | 2 | 2 |
| Reverse | 4 | 3 | 3 | 6 | 2 | 2 | 1 |
| Reverse | 5 | 2 | 4 | 6 | 6 | 0 | 1 |
| Reverse | 6 | 1 | 5 | 6 | 6 | 0 | 2 |

**Early command drift.** [Replay](../../elbows_learn/scripts/so101_reactive_execution/capacity_drift.py)
890 observations recorded from the warm actor on the six development pulls,
stopping before the first 10 mm of travel.
The two variants are identical up to that point. Compare raw action means across all
six outputs at those identical inputs. During the first three cycles the reverse
learner never controlled that part of a shutter episode. Shared weights still changed
its predictions there. These are normalized action units. The measurement isolates
network output changes on fixed inputs and cannot attribute the closed-loop failures
to any one part of the trajectory.

| RMS change from warm | Cycle 1 | 2 | 3 | 4 | 5 | 6 |
|---|---:|---:|---:|---:|---:|---:|
| Reset | 0.000392 | 0.000811 | 0.000888 | 0.000793 | 0.000734 | 0.000843 |
| Reverse | 0.000535 | 0.000634 | 0.000499 | 0.000782 | 0.000894 | 0.001074 |

**Final test.** Use the last checkpoint from each run, with no selection on the
development cases. Compare them with the warm start on 48 fresh shutter pairs
(45000–45047) and the full composition diagnostic (seed 79541, two starts for each
of 20 variants, 40 disturbances and 110 controls). Use the original verification
criteria, including replay of each quiet command sequence in the disturbed world.

| Actor | Fast pass | Above 10 N | Soft pass | Soft contact | Soft detour | Both physically pass | Verified |
|---|---:|---:|---:|---:|---:|---:|---:|
| Warm | 31 | 16 | 34 | 15 | 23 | 25 | 18 |
| Reset | 36 | 12 | 13 | 35 | 40 | 7 | 4 |
| Reverse | 10 | 37 | 48 | 0 | 47 | 10 | 0 |

Each count is out of 48. The reset run kept all 31 warm fast passes and added five.
It lost 23 previous soft passes and gained two. It retained two verified saves,
lost 16 and gained two. The reverse run kept every warm soft pass and gained 14,
but lost 21 fast passes and gained none. Its median peak load on the fast rail was
17.24 N versus 7.28 N warm and 6.84 N for reset.

**Sensitivity to the detour rule.** The median maximum soft-close command deviation
was 0.100 rad warm, 1.250 rad for reset and 0.224 rad for reverse. As a secondary
check, remove only the 0.10 rad command limit. Keep the catch, load, withdrawal,
landing, soft no-contact and hard-impact replay tests. This gives 20 warm, six
reset and ten reverse saves. The threshold changes the ranking of the two PPO
runs. Both remain below the warm start. The [paired comparison](../../elbows_learn/scripts/so101_reactive_execution/capacity_pairs.py)
reports both criteria and the physical pass counts independently.

| Actor | Fast mean reward | Soft mean reward | Overall mean reward | Mean of the lower reward in each pair |
|---|---:|---:|---:|---:|
| Warm | 0.688 | 0.503 | 0.596 | −0.143 |
| Reset | 0.904 | −1.579 | −0.338 | −1.906 |
| Reverse | −0.453 | 1.777 | 0.662 | −0.453 |

These are deterministic evaluation returns under the training reward. The mean
can rise as physical performance across pairs falls. The last column is an
exploratory measure of the weaker outcome in each pair. The PPO runs scored
each descent independently.

| Actor | Still nominal /40 | Both goals under disturbance /40 | Verified /40 | Verified on withheld combinations /8 | Both goals on controls /110 | Delivered /60 | Unsafe release /60 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Warm | 39 | 11 | 7 | 2 | 96 | 51 | 7 |
| Reset | 38 | 12 | 8 | 2 | 95 | 50 | 10 |
| Reverse | 34 | 11 | 7 | 0 | 87 | 47 | 11 |

Reset retained all seven verified diversions and added one diagonal interception
during door opening. Reverse retained five, added two diagonal door interceptions
and lost both drawer interceptions on withheld combinations. All verified
diversions involved crossings during general motion or fixture opening. Neither
PPO schedule demonstrated a verified brace or a save during a carry on these starts.
Of the unsafe releases, one warm, one reset and four reverse involved boxes. The
remaining six, nine and seven respectively involved cylindrical payloads.

**Reproducibility limit.** This is a single training seed. Despite using the same
warm weights and seeds, the new reset run already differed from the previous
capacity run on the first Warp batch. The nominal task passed on 5 of 16 strong
pushes on that general-motion batch, previously 6. The source of the difference is
unresolved. Use the concurrent reset control for this comparison. Fresh evaluation
seeds measure new starts within the same scenario generators. They are not
independent runs of the optimizer.

**Decision.** Retain the large warm actor as the research baseline. Neither PPO
schedule improved the paired shutter behaviour. The next experiment should test
whether scoring both outcomes together improves it. Keep the separate physical
returns, and add a shared bonus to both members only if both physical trials pass.
No joint target, handoff time or command deviation enters that bonus. The actor
still receives no information about the other world. Compare against the current
reward using identical starts and several training seeds. Track load and quiet
contact as separate measures. Only 24 shutter pairs contributed to training per
run, so record how often a paired bonus is earned before interpreting a null result.

**Reproduce.** Checkpoints and training logs are in the Modal volume
`elbows-rl-runs` under `capacity/so101-reset-1230a` and `capacity/so101-reverse-1230a`.
Local evaluation JSONL and summaries are in the corresponding
`runs/reactive_execution/capacity` directories. Use the following commands from
the repository root to fetch the completed runs and score them locally.

```sh
base=runs/reactive_execution/capacity
warm="$base/so101-width-1230a"
reset="$base/so101-reset-1230a"
reverse="$base/so101-reverse-1230a"
runner=elbows_learn/scripts/capacity_modal.py
scripts=elbows_learn/scripts/so101_reactive_execution
for run in "$warm" "$reset" "$reverse"
do
    uv run --no-sync python "$runner" "$run" fit --sizes large --fetch
done
for split in dev fresh
do
    uv run --no-sync python "$scripts/capacity_evaluate.py" "$warm" warm --sizes large --split "$split"
done
for run in "$reset" "$reverse"
do
    uv run --no-sync python "$runner" "$run" train --sizes large --fetch
    for i in 1 2 3 4 5 6
    do
        uv run --no-sync python "$runner" "$run" train --sizes large --fetch --cycle "$i"
        uv run --no-sync python "$scripts/capacity_evaluate.py" "$run" "cycle-$i" --sizes large --split dev
    done
    uv run --no-sync python "$scripts/capacity_evaluate.py" "$run" final --sizes large --split fresh
done
uv run --no-sync python "$scripts/capacity_drift.py" "$warm" "$reset" "$reverse"
uv run --no-sync python "$scripts/capacity_pairs.py" "$warm" "$reset" "$reverse" "$base/paired-outcomes.png"
```

To train a new pair of runs, use fresh destination names and the same source weights.

```sh
uv run --no-sync python "$runner" "$base/reset-repeat" train --sizes large --source-run so101-width-1230a
uv run --no-sync python "$runner" "$base/reverse-repeat" train --sizes large --source-run so101-width-1230a --reverse
```

### Shared controller capacity (2026-12-30)

[Actor](../../elbows_learn/scripts/so101_reactive_execution/capacity_policy.py) ·
[Data](../../elbows_learn/scripts/so101_reactive_execution/capacity_data.py) ·
[Warm start](../../elbows_learn/scripts/so101_reactive_execution/capacity_fit.py) ·
[PPO](../../elbows_learn/scripts/so101_reactive_execution/capacity_train.py) ·
[Evaluation](../../elbows_learn/scripts/so101_reactive_execution/capacity_evaluate.py)

**Question.** Can one larger feedback network learn the shutter response alongside general
motion, pick and place, door opening and drawer opening? The first four plan
families retain the original bracing and interception tests. The shutter is a fifth
plan with its own paired descents. It does not add bracing or interception trials.
Watch the [real-time comparison](../technical-report/reactive-manipulation/report.md#demonstration-3--can-one-controller-handle-all-five-plans) on the first test pull.

**Architecture.** A single checkpoint serves all five families at 50 Hz. Keep the same
pretrained tracker and its normalizer in each model. It encodes the 10-pose plan preview
and 10-step proprioceptive history into separate 64-dimensional vectors and predicts six
nominal actions. An environment MLP (321 → 128 → 128) processes 62 scene and goal values
and 259 rail measurements. Absent fields are zero. The rail fields include displacement,
speed and the latest 257 samples of running peak downward speed, scaled by five and clipped
to ±3. This hand-designed feature retains evidence of a single descent. The actor
uses no scripted trigger, temporal motor filter, scenario ID or teacher at inference.

The motor MLP receives both tracker embeddings, the latest 18 proprioceptive values and
the environment embedding. It corrects all six normalized commands, including the jaw.
The three sizes vary depth as well as width. SiLU activations, observation semantics,
the fixed 170,246-parameter tracker and the 128–128 critic architecture are common.
Only the environment encoder and motor MLP update in the actor. Each model uses
privileged simulator state. A plan, the objects present and which fields are nonzero
can identify a task implicitly.

| Size | Motor hidden layers | Trainable actor | Whole actor |
|---|---|---:|---:|
| Small | 256, 256, 128 | 227,590 | 397,836 |
| Medium | 1024, 1024, 512, 512, 256 | 2,309,254 | 2,479,500 |
| Large | 2048, 2048, 1024, 1024, 512, 512 | 8,755,590 | 8,925,836 |

**Matched runs.** Use the existing fold 0 low-route data with 296 demonstrations
including 21 active rescues. Reproduce the specialist's 15 successful pull pairs in
live physics and record the full observation before each action. Fit the residual to
these 326 episodes with roughly equal draws per family (box and cylinder sampled
separately) and extra samples around interventions. Each model sees the same draws
using a dedicated generator seeded at 141. Adam takes 8,000 steps with batches of
505 and cosine decay from 0.0004 to 0.00001. Action supervision ends there.

Each size runs on one Modal L4. PPO starts from reset and uses six cycles. Each cycle
has six MuJoCo Warp batches of the original training combinations with 16 matched starts
per variant, then one CPU MuJoCo batch of four ordinary and four soft-close pulls. The
policy and PPO run on the GPU for both simulators. All models use seeds 60001–60036
for the original tasks and 100000–100023 for the shutter. Reset the action RNG at
each batch. The schedule covers all training combinations and rotates crossing types,
payloads and fixture resistances. Keep the physical outcome rewards of each benchmark.
The shutter reward scores closure, clean withdrawal, landing speed and load. The
0.10 rad detour test is an evaluation criterion only.
Use a fixed standard deviation of 0.003 in normalized actions, actor LR 1e-6, critic LR
5e-4, γ = 1, λ = 0.997, eight minibatches and up to four epochs with a 0.015 KL target.
Each model receives 2,064 simulated episodes and 1,575,312 control ticks. Only 48
episodes and six updates train the shutter during PPO.

**Evaluation.** For each warm start and final checkpoint, run deterministic CPU MuJoCo
from reset. Use the same 48 pairs as the shutter specialist (41000–41047) and a
previous evaluation split of the composition benchmark (70411, two starts per variant).
Both are held out from training. Keep all episodes including failed pulls. A verified
shutter save needs a successful catch, successful soft closure without rail contact or
a deviation above 0.10 rad, and a replay of that soft trial's commands that strikes the
ordinary sill above 0.06 m/s. The original tasks require both disturbed and still
successes and failure to protect the object when replaying the still commands. Only
eight of those 40 disturbed trials test held-out task combinations.

**Results.** Counts below use the same cases in each column. All shutter counts are
out of 48. A detour can be a large command deviation without any contact. In particular
the final medium and large models left the soft rail alone but exceeded 0.10 rad on
every soft run. The small model's 36 successful ordinary trials after PPO came with
only one successful soft close.

| Model | Caught | Above 10 N | Ordinary success | Soft success | Soft detour | Verified |
|---|---:|---:|---:|---:|---:|---:|
| Small warm | 42 | 21 | 23 | 1 | 48 | 0 |
| Medium warm | 43 | 12 | 30 | 18 | 48 | 0 |
| Large warm | 47 | 14 | 32 | 34 | 21 | 19 |
| Small PPO | 48 | 12 | 36 | 1 | 48 | 0 |
| Medium PPO | 0 | 1 | 2 | 47 | 48 | 0 |
| Large PPO | 21 | 48 | 0 | 48 | 48 | 0 |

The 5,159-parameter shutter specialist from the previous experiment verified 21/48.
It had an explicit temporal structure for a single response and a different training
budget. Treat this as a reference. The shared models compete with each other under a
matched budget.

| Model | Still nominal /40 | Both goals under disturbance /40 | Verified /40 | Unseen pairs /8 | Both goals on controls /110 | Delivered /60 | Unsafe release /60 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Small warm | 36 | 7 | 3 | 1 | 79 | 44 | 10 |
| Medium warm | 35 | 10 | 5 | 0 | 89 | 47 | 13 |
| Large warm | 39 | 11 | 7 | 2 | 96 | 51 | 7 |
| Small PPO | 25 | 4 | 2 | 0 | 57 | 28 | 25 |
| Medium PPO | 34 | 8 | 4 | 0 | 86 | 50 | 10 |
| Large PPO | 38 | 11 | 7 | 2 | 95 | 49 | 11 |

All seven verified diversions for the large warm start were interceptions. Three
occurred during general motion, two during door opening and two during drawer opening.
The latter two were on withheld combinations. None occurred while carrying a payload
or when bracing a tipping object. The demonstrations contained just one active box
rescue and no active cylinder-carry rescues. PPO preserved six of the seven verified
diversions. On a diagonal crossing during door opening it lost one and gained one.

**Where did the large actor regress?** On the first fast pull (41000), feeding both
actors the warm trajectory's observations gave an RMS difference of 0.00219 in
normalized action, with a maximum of 0.00752. In closed loop the commanded angles
diverged by up to 0.555 rad. The warm and final actors first contacted the underside
at 4.235 and 4.220 s, respectively. Peak loads were 5.92 and 117.00 N.

For a [diagnostic](../../elbows_learn/scripts/so101_reactive_execution/capacity_handoff.py),
switch once at the first observation of at least 112 mm travel, when a soft-close
damper can engage. Both shutter types use the same rule. Carry the entire physical
state and all observation history across the switch. Both variants reached the switch
in every pair. This is an evaluation intervention. The trained actors have no switch.

| Through the early pull | From 112 mm | Median peak load on fast rail | Fast pass | Soft pass | Soft detour | Verified |
|---|---|---:|---:|---:|---:|---:|
| Warm | Warm | 5.3 N | 32 | 34 | 21 | 19 |
| Warm | PPO | 6.4 N | 30 | 44 | 35 | 10 |
| PPO | Warm | 90.6 N | 1 | 48 | 48 | 0 |
| PPO | PPO | 102.1 N | 0 | 48 | 48 | 0 |

With PPO first and warm second, 31 of the 32 previously passing fast trials failed.
With warm first and PPO second, 29 of those 32 trials still passed. The switch
preserves the physical state and the history available to the network. This test
cannot separate those effects.
The late policy matters too. After a warm pull, switching to PPO increased the number
of unnecessary soft-close detours from 21 to 35.

**Decision.** Keep the large warm start as the multi-task baseline. One training
seed and two starts per earlier variant are insufficient to establish a scaling
law. The next test should isolate PPO drift on this actor. Compare updates from
reset against a frozen warm prefix with progressively earlier handoffs. Only
include actions sampled by the learner in the policy gradient. Check ordinary
load, unnecessary detours and the earlier tasks on separate development starts
after each cycle. Finish with a single actor from reset on fresh pairs. Keep the
same training budget and outcome rewards for the two runs.

**Cost.** One L4 per size. Timings cover the fit loop and the full PPO loop, including
rollouts, simulation setup within the loop and updates. They exclude upload, download
and job scheduling. Throughput counts all simulated control ticks. The last column is
the number used by PPO after masking steps following an unsafe release. No simulations
were flagged as failed.

| Size | Fit s | PPO s | Of which updates s | Ticks/s | Unmasked ticks |
|---|---:|---:|---:|---:|---:|
| Small | 25.3 | 404.0 | 16.0 | 3,900 | 1,503,599 |
| Medium | 28.7 | 401.8 | 26.2 | 3,920 | 1,519,447 |
| Large | 48.8 | 452.4 | 60.7 | 3,482 | 1,510,157 |

[Latency](../../elbows_learn/scripts/so101_reactive_execution/capacity_latency.py) on
Apple M4, macOS, PyTorch 2.15, single CPU thread, batch one, 100 untimed forwards and
1,000 timed forwards per actor. Times include the frozen tracker. None of the 6,000
forwards exceeded the 20 ms budget for the whole 50 Hz tick.
These figures omit sensing, observation assembly, vision,
communication and actuators. Hardware timing is untested.

| Size | Warm p50 ms | Warm p95 ms | Warm p99 ms | PPO p95 ms |
|---|---:|---:|---:|---:|
| Small | 0.149 | 0.156 | 0.163 | 0.150 |
| Medium | 0.224 | 0.235 | 0.249 | 0.225 |
| Large | 0.953 | 1.110 | 1.246 | 1.026 |

**Run record.** [Fit on Modal](https://modal.com/apps/nick-3/main/ap-woLNEdoFvDCE8ktgvdAjPg)
and [PPO on Modal](https://modal.com/apps/nick-3/main/ap-cD1Advt0hyFjFrVCIXGMuA).
Volume `elbows-rl-runs`, directory `capacity/so101-width-1230a`. Local results are under
`runs/reactive_execution/capacity/so101-width-1230a`. Each size has `warm.pt`, `final.pt`,
`fit.json`, `ppo.json`, `train.jsonl`, paired results and summaries. The original run's
nested config retained the default step budget and horizon. Use the top-level
`total_steps` and the 42 batch records. The trainer now logs actual horizons.

To fetch the original checkpoints use the original run directory and add `--fetch` to
both Modal commands, omitting `--data`. To repeat training with the existing tracker
and demonstrations, choose a fresh output name.

```sh
scripts=elbows_learn/scripts/so101_reactive_execution
base=runs/reactive_execution
out="$base/capacity/width-repeat"
uv run --no-sync python "$scripts/capacity_data.py" "$base/capacity/width-demo.pt" \
    --tracker runs/tracking/tracking-b394e7b-4k-s0-token-slow/policy_latest.pt \
    --data "$base/composition/transfer/data" --examples "$base/cord-ppo/pilot/examples.pt"
uv run --no-sync python elbows_learn/scripts/capacity_modal.py "$out" fit --data "$base/capacity/width-demo.pt"
uv run --no-sync python elbows_learn/scripts/capacity_modal.py "$out" train
for stage in warm final
do
    uv run --no-sync python "$scripts/capacity_evaluate.py" "$out" "$stage"
    uv run --no-sync python "$scripts/capacity_latency.py" "$out" --stage "$stage"
done
uv run --no-sync python "$scripts/capacity_handoff.py" "$out" large
uv run --no-sync python "$scripts/capacity_video.py" "$out" 41000
```

### Failures caused by executing the nominal plan (2026-12-29)

What happens when a reasonable command releases stored energy, removes support or exceeds
the available grip? Three small CPU MuJoCo comparisons isolate those cases. In each pair the
SO-101 tracks the same hand-authored joint reference at 50 Hz with joint feedback only.
The props move through contact, gravity and a passive spring. No timed pushes, state edits,
learned interventions or action labels are involved. The full-duration parked-arm runs
keep the neighbour standing, the shutter open and the vial on the table in both variants.

| Plan | Comparison | Failure observed at 400 Hz |
|---|---|---|
| Extract the blue umbrella | Red umbrella upright or leaning 14° on blue | Both extractions succeed. Only the leaning neighbour falls to 90°, without direct arm contact. |
| Press a shutter past centre | Slide damping 16 or 0.3 N·s/m | Both travel 205 mm. The lightly damped panel separates from the hand and reaches the sill at 2.25 m/s versus 0.092 m/s. |
| Transfer a rigid vial | 20 g or 100 g with the same 0.174 rad jaw target | The light vial keeps both contacts through touchdown. The heavy one lifts 107 mm, loses both contacts 70 mm above the table and lands at 1.17 m/s before the commanded release. |

The neighbour passes 20° at 4.0925 s, touches the blue umbrella again as late as 4.2125 s
and passes 45° at 4.2975 s. Its tilt and angular velocity give earlier warning than final
separation. The fast shutter has only 122.5 ms of contact-free travel before hitting the
sill. Both timings describe the filmed conditions. Neither establishes how late the arm can
still act. Test that by delaying a feasible intervention and measuring both the nominal
outcome and the unwanted motion. Vary support, friction and damping within a plan so time
alone cannot predict the event.

In a separate heavy-vial replay, closing to 0.150 rad preserved support. Peak summed robot
normal contact force rose from 3.74 to 11.46 N between a confirmed 30 mm lift and touchdown.
This is a simulation proxy for grip cost. The vial is rigid and has no damage threshold.
The umbrellas use cylindrical contact surfaces with cosmetic hooks. The shutter is a small
sliding panel with an over-centre spring. These are selected examples, without hardware
calibration or a measured distribution of failure rates.

Reproduce from the repo root. Omit `--video` for headless measurements or select one
pair with `--task umbrellas`, `--task shutter` or `--task grasp`. The output includes
`summary.json`, the moving trials as per-substep NPZ files and, when requested,
synchronised comparisons with slow motion sampled from the same physics runs.

```sh
uv run python elbows_learn/scripts/so101_reactive_execution/nominal_failures.py \
    --out runs/reactive_execution/nominal-failures --video
```

### Pulling a cord and catching the shutter (2026-12-29)

The taller shutter has 394 mm of travel, up from 205 mm in the original ledge task.
The gripper straddles a 170 mm cord and pulls on its weighted knob. A passive
over-centre spring initially resists the pull and then assists the descent. The
knob falls away. To brake the shutter, the arm has to clear the cord, reach under
the rail, lower it to the sill and withdraw.

The nominal plan and scripted response share the same pull. The script checks
privileged downward rail speed at 50 Hz. On the first reading above 0.23 m/s it
switches to a fixed joint trajectory, optionally after an extra delay. MuJoCo
simulates the servo response and contacts at 400 Hz. In the filmed pair the speed
threshold is crossed at a control tick at 3.96 s. The knob leaves the jaws at
4.00 s. At 4.465 s the gripper catches the underside 93 mm above the sill. The
response finishes the closure with less than 1 mm of rebound and clears the rail.

| Slide damping | Extra delay after detection | First sill impact | Peak robot contact load during rail contact |
|---|---:|---:|---:|
| 6.0 N·s/m | Pull only | 0.231 m/s | No rail contact |
| 6.0 N·s/m | 0 ms | 0.027 m/s | 4.2 N |
| 6.0 N·s/m | 120 ms | 0.027 m/s | 29.7 N |
| 6.0 N·s/m | 140 ms | 0.407 m/s | 111.3 N |
| 4.2 N·s/m | Pull only | 0.334 m/s | No rail contact |
| 4.2 N·s/m | 0 ms | 0.029 m/s | 15.4 N |
| 4.2 N·s/m | 40 ms | 0.367 m/s | 107.7 N |

These are deterministic feasibility checks with a hand-tuned response. The
timings depend on the speed trigger and the specific reach. The cord is eight
jointed links with collision geometry. The shutter mass is concentrated in its
bottom rail and the rolled material is visual. Loads are simulated sums of
external normal contact forces and have no hardware calibration.

Run from the repo root. Omit `--video` for the sweep and two main traces alone.

```sh
uv run python elbows_learn/scripts/so101_reactive_execution/cord_shutter.py \
    --out runs/reactive_execution/cord-shutter --video
```

### Shutter policy pilot (2026-12-29)

[Full-speed paired trial and results](../technical-report/reactive-manipulation/report.md#demonstration-2--catch-the-shutter-or-let-it-close)
· [Policy](../../elbows_learn/scripts/so101_reactive_execution/cord_policy.py)
· [Training](../../elbows_learn/scripts/so101_reactive_execution/cord_train.py)

**Finding.** A dedicated controller caught the rail on 48/48 ordinary trials and left all
48 soft-close rails alone. The same 23 ordinary trials passed before and after PPO. Peak
load exceeded 10 N in all 25 final failures. The lower half of the damping range passed
1/24 with median peak load 13.85 N. The upper half passed 22/24 with median peak load
5.64 N. One soft-close shutter failed to close under every controller. No exclusions.

**Pairs.** Each seed samples slide damping 4.2–6.2 N·s/m, rail mass 84–90 g, spring
stiffness 5.45–5.75 N/m, cord length 167–171 mm, starting wait 16–32 ticks and first
pull segment 37–47 ticks, uniformly and independently. Use the same nominal reference
in both worlds. In one, damping switches to 28–32 N·s/m whenever travel reaches
112 mm. Physics runs at 400 Hz, commands at 50 Hz. This pilot varies the timing of
one path. Test seeds are new draws from the same distribution. The pilot uses CPU
MuJoCo and the existing SO-101 servo model.

**Actor.** Six joint targets in radians. The 64–32 SiLU feedback MLP takes the plan's
current six targets, measured joint errors and velocities, rail displacement and speed.
A 256-tap temporal filter uses the increase in a sigmoid of running peak speed to blend
a learned motor response with the plan. A full activation spreads the response over
5.12 seconds. The running maximum assumes a single event. This is a strong prior about
the relevant cue and response structure. Neither a clock nor a brake label enters
the policy. It is separate from the shared task controller.

**Fitting and training.** Seeds 31000–31031 yielded 15 pairs with a failed ordinary pull,
a passing scripted rescue and a passing quiet pull. Fit the speed centre from the first
changed actions, and fit the filter to the commands by least squares with a curvature
penalty. RMS error was 0.00232 rad. The feedback output starts at zero. Train the centre,
filter and MLP together from reset with the stock clipped PPO update. There are no
scripted commands or imitation terms during PPO. Seed 202, 24 updates × 8 pairs,
seeds 100000–100191, 177,792 control steps. Independent Gaussian noise σ = 0.003 rad.
Use the raw samples for log probabilities. Four epochs and four minibatches, target KL
0.015, γ = 1, λ = 0.997. Adam learning rates 5e-5 for the motor and feedback,
5e-6 for the speed centre, 5e-4 for the 64–64 critic.

**Outcome.** Pay at the end for closure and full success, subtract for an unclean pull,
impact speed and peak simulated load. Require two jaws on the knob for at least 0.25 s
in aggregate, no table strike, impact speed ≤0.06 m/s and load ≤10 N during rail contact.
Require a final 0.25 s clear of the rail and cord with the rail within 1 mm of the sill.
If the robot touches the rail, require first touch from below before impact, ≤5 mm
rebound before landing and no renewed jaw contact with the cord or knob. These are
simulation screening criteria. The force measurement sums external robot normal loads
while touching the rail. It has no hardware calibration.

**Verification.** Seeds 41000–41047, final deterministic checkpoint only. Both trials
must pass. Require a catch on the ordinary shutter and neither rail contact nor any
command deviation above 0.10 rad on the quiet trial. Replaying quiet commands on the
ordinary shutter must produce an impact above 0.06 m/s. Of the 23 passing ordinary
trials, one replay did not land and one landed gently, leaving 21 verified. The warm
start also verified 21, with one pair gained and one lost after PPO. The fitted speed
centre moved only from 0.23026 to 0.23038 m/s.

**Timing diagnostic.** Keep the final weights except for sweeping that centre on six
fixed shutters with damping 4.2, 4.6, 5.0, 5.4, 5.8 and 6.2 N·s/m and their soft-close
twins. At 5.0 N·s/m, changing the centre to 0.215 m/s advanced the first 0.10 rad
departure by 20 ms and reduced peak load from 14.13 to 8.39 N. At 0.190 m/s two
soft-close twins made unnecessary detours and the fastest ordinary case still exceeded
10 N. Keep this diagnostic out of the main scores. Next test whether the hand can
match the descending rail's velocity before contact while preserving quiet behaviour.

**Reproduce** from the root with a fresh output directory. The original output is
`runs/reactive_execution/cord-ppo/pilot`. To reuse its precomputed demonstrations add
`--examples runs/reactive_execution/cord-ppo/pilot/examples.pt` to training.

```sh
scripts=elbows_learn/scripts/so101_reactive_execution
out=runs/reactive_execution/cord-ppo/refit
uv run python "$scripts/cord_train.py" "$out"
uv run python "$scripts/cord_evaluate.py" "$out"
uv run python "$scripts/cord_evaluate.py" "$out" --timing
uv run python "$scripts/cord_video.py" "$out" 41001
```

### Pouring when ice displaces water in the glass (2026-12-29)

The intended disturbance is a sudden loss of **receiving capacity**. The wrist follows
the same plan with and without ice. Both nominal runs dispense 152.1 mL from a pitcher
initially holding 200 mL. The glass holds 161.4 mL. In the second run a 31 mm cube
lodged in a separate pocket at the lip drops when the measured tilt crosses 66°.
The ice has no effect on the liquid leaving the pitcher.

| Trial | Water retained | Space left at rest | Spill |
|---|---:|---:|---:|
| Water alone | 152.1 mL | 9.3 mL | 0 mL |
| Ice, unchanged plan | 134.0 mL | 0.1 mL | 18.1 mL |
| Ice, scripted wrist reversal 110 ms after immersion | 129.8 mL | 4.3 mL | 0 mL |

Immersion begins at 5.49 s. The cube briefly displaces 29.8 mL and settles at 27.3 mL.
Overflow starts at 5.91 s, but waiting 420 ms to act is too late. In a delay sweep the
same scripted reversal prevented overflow at 150 ms and spilled 0.59 mL at 170 ms.
At the filmed command time, 6.3 mL is already in flight. The script takes the first
immersion sample from the baseline, rounds up to a 50 Hz tick and adds a test delay.
It replays the same prefix and decreases only the wrist roll target by 0.045 rad per tick
until upright. This tests physical feasibility under the assumptions below. There is
no trained detector or controller here.

MuJoCo simulates the arm at 400 Hz. A one-way volume model uses its measured pose.
The pitcher is rigidly mounted and contributes no payload torque. A horizontal cut
through a tilted cylinder estimates retained volume. Excess drains with a 90 ms time
constant and travels ballistically. The cube falls vertically with approximate drag and
buoyancy. The glass has a flat free surface. The drawn rivulets illustrate measured
overflow. This omits slosh, splash, changing grip loads and real ice release mechanics.
The timing window is specific to these assumptions. For a learned test, vary the
release angle, cube size and fill, including cases where the cube stays lodged.

Run from the repo root. Omit `--video` for just the delay sweep and traces.

```sh
uv run python elbows_learn/scripts/so101_reactive_execution/pour.py \
    --out runs/reactive_execution/ice-pour --video
```

### Generalisation across task combinations (2026-12-29)

**Target.** One fast policy should handle every feasible combination of a nominal plan and an independent
protection goal. It must know when to leave the plan, preserve any load, and resume to finish the job.
In the intended hierarchy, System 1 can adapt the nominal plan to the object's geometry by choosing
a grasp, approach and path. The fast policy still has to execute those contacts and keep the load safe
during a diversion. The current experiments use supplied plans in place of System 1.

**All four reactive skills must generalise to unseen objects.** System 1 can specify which object to
protect and the desired outcome. The fast policy must use live observations to decide whether, where
and how to make contact before a new plan arrives. A successful grasp of a new payload tests a
different capability from protecting an unfamiliar object.

The target is **four nominal tasks × four reactive skills**. The shared-policy benchmark currently
implements eight of the 16 combinations. Train and Hold out describe the fold 0 split. Planned cells
have no score yet. Each combination needs a physical feasibility check, especially when the gripper
is already occupied.

| Nominal task | What counts as finishing | Bracing | Interception | Catching | Stabilisation |
|---|---|---|---|---|---|
| General motion | Visit early and late waypoints and settle at the endpoint | Train | Train | Planned | Planned |
| Pick and place | Carry safely, set down in the target and withdraw | Train | Train | Planned | Planned |
| Open a door | Swing the hinged panel open and withdraw | Hold out | Train | Planned | Planned |
| Open a drawer | Pull the slide open and withdraw | Train | Hold out | Planned | Planned |

- **Bracing** arrests a tip after a brief push. The standing object must remain upright after the arm withdraws.
- **Interception** stops a moving object before it leaves the table. Straight rolls, diagonal rolls
  and a sliding can are variants of this skill.
- **Catching** secures a falling object before it hits the surface. Check that the arm establishes
  support and leaves the object safe when it resumes the plan.
- **Stabilisation** maintains a requested orientation throughout a sustained or repeated disturbance.
  Measure orientation error over the disturbance so an end-of-episode recovery alone cannot pass.

The policy receives the desired outcome and observations. The skill names organise evaluation.
Letting an object pass, leaving a harmless wobble alone and cancelling an unnecessary diversion
are controls for deciding when to intervene.

For the current eight combinations, rotate the two withheld combinations over four independent fits
so every cell is tested once. Keep all interception variants together. Keep all payloads,
controls, demos, assisted practice and checkpoint selection for a withheld cell out of that fit. Compare
fresh starts on familiar pairs with fresh starts on unseen pairs. A final deployment policy can train on
all cells. Report joint success per cell, its equal-weight mean and the weakest cell, plus nominal success,
object outcome, dropped loads and unnecessary interventions separately.

**First physics check.** Run `uv run --no-sync python elbows_learn/scripts/so101_reactive_execution/composition.py`
for the nominal tracker with reaction disabled. The default diagnostic exercises every implemented cell. Use
`--fold 0 --split held_out` to select just the withheld combinations. The existing free-space motion bank
is unchanged. This pilot uses a narrower pan range on general motions to clear the standing post, one
physical plan per manipulation task, a free box or cylinder and passive fixtures with the same handle start.
The original test required 65 mm of handle travel toward the arm for the last half second.
That threshold still applies to the drawer. The door now has an angular goal as described below.
It must still be working at disturbance onset. A weak push or slow roll, a still object and a matched
pass-to-tray goal for crossings check when to stay on plan.

At seed 1001, two starts per variant gave 150 simulated episodes including controls. The 16 still trials
on the two fixtures all finished. All 16 corresponding strong disturbances defeated protection while the
arm finished opening. The box reached the target on all eight still trials but ended on its side. Upright
delivery is reported separately. The cylindrical payload failed safe delivery in all eight still trials.
These are repeated diagnostics on the same fixture and pickup plans. They establish neither learned
transfer nor the feasibility of every save.

### Everyday objects for reactive manipulation (2026-12-29)

The [catch and righting task](../../elbows_learn/scripts/so101_reactive/catch_righting/task.py)
already has 11 body definitions across five families. Cylinders and boxes vary continuously.
Cups, mugs and bottles each have three variants. Reuse these shapes for the shared policy and
reserve distinct scanned objects for transfer tests. Split by object identity before varying
appearance or starting pose. Keep held-out identities out of demonstrations and checkpoint selection.

**First transfer test.** Hold a working nominal plan and payload fixed. Vary the object at risk
between familiar and unseen geometries for bracing, interception, catching and stabilisation.
For example, keep the same drawer pull while swapping the tipping bottle. Pair a genuine tip
with a self-recovering wobble for each bottle. Check unassisted outcomes first, since the same
push can topple one bottle and leave another upright. Score protection, unnecessary interventions,
load safety and nominal completion separately. Report new instances of familiar shapes separately
from entirely unseen shape families.

When the payload itself needs protection, use a suitable plan for each geometry and compare
disturbed and undisturbed executions of that same plan. Verify clean execution before attributing
a failure to the reactive skill. Test simultaneous novelty in the payload and a second object later.

[XDen-1K-SIM](https://huggingface.co/datasets/viraatsworld/XDen-1K-SIM) provides MJCF, convex
collision meshes and inertial properties estimated from [reconstructed X-ray density
fields](https://xden-1k.github.io/). In the [catalog](https://huggingface.co/datasets/viraatsworld/XDen-1K-SIM/blob/main/summary.csv),
494 of 842 objects have estimated mass in the 25–220 g range sampled for our boxes and cylinders.
Adding a first-pass filter of 5–20 cm on the longest dimension leaves 406. This says nothing about
jaw clearance. The local filtered list is in `runs/reactive_execution/composition/object-catalog/`.

| Object | Estimated mass | Collision pieces | Final tilt after small tilt | Final tilt after large tilt |
|---|---:|---:|---:|---:|
| Bottle 301 | 65 g | 2 | 0.03° | 89.2–89.6° |
| Cup 101 | 33 g | 35 | 1.35–1.37° | 82.3–83.8° |
| Jar 107 | 214 g | 80 | 0.18–0.19° | 88.2–88.4° |

Passive MuJoCo 4.0.1 check with the supplied inertia and collision meshes, no visual assets or arm.
Align local +Y with world +Z for these three. Project vertices within 1 mm of the base along each
of eight equally spaced fall directions. Estimate the critical angle from the horizontal distance
between the centre of mass and support edge and the centre of mass height. Release from rest 7°
below and above that estimate, with 0.1 mm clearance over a plane. Measure tilt at 3 s using a
5 ms step and implicitfast. All 24 small tilts recovered and all 24 large tilts toppled.

Start with Bottle 301. Extend the current box and cylinder footprint calculation to transformed
collision mesh vertices and check the upright axis per asset. Validate stable rest, gripper access
and rollout speed before training. For more variety, [Google Scanned Objects in MJCF](https://github.com/kevinzakka/mujoco_scanned_objects)
has 1,030 household scans and [RoboCasa](https://github.com/robocasa/robocasa/blob/main/docs/assets/objects.md)
has over 3,200 kitchen and household objects.

### Shared policy PPO pilots (2026-12-29)

[Training](../../elbows_learn/scripts/so101_reactive_execution/composition_train.py) runs one actor from reset
at 50 Hz. Its 362 inputs include the plan preview, ten proprioceptive frames, object motion and goal,
payload pose, size and support, and handle pose relative to the hand, orientation and velocity. The goals
are keep upright, keep on the table and let pass. There is no launch clock, scenario label or takeover
command. The pretrained plan and history encoders and motor decoder stay fixed. One trainable MLP adds
corrections to all six absolute commands on every step. The simulator clips the commands. PPO scores
the raw Gaussian samples.

Each run used fold 0, seed 1229, six cycles of six updates and two starts per variant per update.
Each cycle visits each training cell once, rotating through all 16 training variants over the run.
The two directions of each crossing include paired stop, pass, settle and still cases. Tip batches
have strong, weak and still cases. Fixture starts vary by ±0.02 rad per joint. Joint friction loss on
the fixture progresses through 1×, 4× and 16× the default, two cycles each. Manipulation plans and
fixture geometry are fixed. Each run simulated 252 episodes and 194,136 control steps in CPU MuJoCo.

Pay 0.5 each for nominal completion and achieving the requested object outcome, plus 1 for both.
An unsafe release overrides the payoff with −2 on the first offending tick. Exclude subsequent steps
from the update. Use γ = 1, λ = 0.997, clip 0.2, up to four epochs of four minibatches, target KL
0.015, fixed action standard deviation 0.012 and a new 128–128 critic at LR 5e-4. No demonstrations,
action targets or expert interventions enter these PPO updates.

* **Tracker initialization.** Start with a 128–64 MLP with zero output, actor LR 1e-5. All 194,136
  steps entered PPO. No strong disturbance was solved in 72 attempts. No pickup in 84 carry episodes.
* **Reach initialization.** Copy the previously trained reach/interception actor and widen its
  256–128 feedback MLP with 40 zero-weight input columns. Actor LR 1e-6. PPO retained 190,459
  steps. Five of 72 strong disturbances were solved during training, all general interceptions.
  One pickup and six unsafe releases in 84 carry episodes. A support violation can happen before the
  payload clears the pickup height. The two pilots differ in width, initialization, scene clipping and
  learning rate. Compare each against its own start.

**Teacher check on training starts.** The earlier reach actor solved 6/12 general interceptions.
The `carry-recovery/large-reset/final.pt` actor delivered the box in 42/42 episodes, including
6/6 strong tip trials, but solved 0/6 box interceptions. All 42 cylindrical payload trials had
an unsafe release. These are standalone teacher probes. Neither teacher was switched in during PPO.

**Matched evaluation.** Seed 70411, default fixture friction, two starts per variant, 150 episodes
per checkpoint including 40 strong disturbances. Use the initial and final deterministic actors only.
The 32 strong trials on familiar combinations use fresh starts. The eight withheld trials are two
door tips and six drawer interceptions. Success requires the original job and the protection goal.

| Measure | Tracker before | Tracker after | Reach before | Reach after |
|---|---:|---:|---:|---:|
| General motion and interception | 0/6 | 0/6 | 2/6 | 1/6 |
| Other five training cells combined | 0/26 | 0/26 | 0/26 | 0/26 |
| Withheld combinations | 0/8 | 0/8 | 0/8 | 0/8 |
| Still trials completing nominal task | 24/40 | 24/40 | 16/40 | 16/40 |
| Controls completing both objectives | 66/110 | 66/110 | 43/110 | 43/110 |
| Unsafe releases across all payload trials | 0/60 | 0/60 | 3/60 | 9/60 |

The final equal-cell averages over all eight cells were 0% and 2.1%, with a worst cell of 0%
for both. The single remaining success was the same diagonal stop the reach actor already solved.
It also passed the matching let-through trial. A straight stop was lost. On the subset needing a
change from each initialization, the final actors scored 0/24 and 0/13 respectively. Both tracker
checkpoints missed all still pickups, so their zero unsafe releases give no evidence of safe carrying.
The reach checkpoints opened the drawer on all eight still trials but failed the full completion
test. This small sample and one training seed establish no improvement or transfer.

**Reproduction.** Use new output directories. The second run requires a fold that permits general
interception training. The evaluator records matched Boolean outcomes per start and summarizes
each task and objective. The `requires_change_joint` denominator uses that run's initial actor
finishing the still case and losing the protected object on the strong disturbance.

```sh
scripts=elbows_learn/scripts/so101_reactive_execution
out=runs/reactive_execution/composition/ppo
export ELBOWS_SIM_THREADS=1
uv run --no-sync python "$scripts/composition_train.py" --out "$out/f0-s1229" \
    --tracker runs/tracking/tracking-b394e7b-4k-s0-token-slow/policy_latest.pt
uv run --no-sync python "$scripts/composition_train.py" --out "$out/f0-reach-s1229" \
    --reach runs/reactive_execution/dapg-988c100535eb/dapg.pt --lr 1e-6
uv run --no-sync python "$scripts/composition_evaluate.py" "$out/f0-s1229"
uv run --no-sync python "$scripts/composition_evaluate.py" "$out/f0-reach-s1229"
```

### Shared policy with a demonstration warm start (2026-12-29)

[Technical report · Demonstration 1, stop the cylinder or let it pass](../technical-report/reactive-manipulation/report.md)

**Result.** One privileged actor learned to interrupt a door pull, stop a rolling cylinder,
regrasp and finish opening the door. On the same starts it could also let the cylinder pass.
The warm start accounts for the observed saves. The next 36 PPO updates added no verified
diversions. Carrying and transfer to withheld combinations remain open.

**Supervision.** [Collection](../../elbows_learn/scripts/so101_reactive_execution/composition_demos.py)
uses the reach and carry actors, the frozen plan tracker and two timed fixture scripts. The door
script moves off the handle to block the crossing and resumes a compressed pull. The drawer
script braces the post with the forearm. Only the teachers know the launch schedule. The student
receives the same 362 inputs at training and evaluation, with no specialist switch or intervention
signal. Door tips and drawer interceptions stay out of both cloning and PPO on fold 0.

Keep full successful episodes with safe payload support. An active demonstration also needs a
successful matching still episode and, for interceptions, a successful pass on the same launch.
Restore the disturbance while replaying the exact still commands. Discard active examples where
the replay protects the object, including six of seven apparent box saves. Evaluation reports
`diversion_joint` when the actor succeeds on both active and still trials and the replay loses
the object. Report opposite-intent success separately. This tests whether a change in command
was necessary for protection. It does not establish why the network changed its action.

**Training.** The first dataset had 260 episodes, 208,244 observation-action pairs and 21
verified rescues across 12 training variants. Eight were general interceptions, one a box tip,
nine door interceptions and three drawer tips. There were no cylindrical payload demonstrations.
The [clone](../../elbows_learn/scripts/so101_reactive_execution/composition_clone.py) fit the shared
128–64 SiLU correction MLP on the frozen tracker for 10,000 Adam steps, seed 141, cosine LR
0.002 to 1e-5. Draw 42 samples per group, balancing four families across full rescues, their first
100 ticks after launch and controls. Final sampled action RMSE was 0.00186.

Run the same six-cycle PPO experiment as above with actor LR 1e-7 and fixed σ = 0.0025.
Every simulated command comes from the student. Sample 128 offline labels per group for a
separate Gaussian action loss. Its coefficient falls linearly from 0.1 at update 1 to zero
at update 13. The last 24 updates use only PPO. Of 194,136 simulated steps, 182,487 entered
the update after truncating at the first unsafe release. Peak measured KL was 0.00108.

**Matched evaluation.** Deterministic policy, default friction, seeds 70411 and 81723 with
two and four starts per variant respectively. Each checkpoint ran 450 episodes including
120 strong disturbances. Starts are paired across variants. The two checkpoints passed
the same strong trials on both seeds.

| Measure | Clone | After PPO |
|---|---:|---:|
| Both objectives on strong disturbances | 18/120 | 18/120 |
| Both objectives with verified diversion | 12/120 | 12/120 |
| Door interception with diversion and matching pass | 9/18 | 9/18 |
| Drawer tipping with diversion | 1/6 | 1/6 |
| Withheld drawer interception with diversion | 2/18 | 2/18 |
| Withheld door tipping with diversion | 0/6 | 0/6 |
| Still trials finishing the plan | 95/120 | 94/120 |
| Controls satisfying both objectives | 237/330 | 236/330 |
| Unsafe releases, box | 11/90 | 12/90 |
| Unsafe releases, cylindrical payload | 90/90 | 84/90 |

The door result splits into 4/6 straight rolls, 5/6 diagonal rolls and 0/6 slides. The final
actor finished the door on all 18 pass trials. Both withheld drawer saves were on seed 70411.
On the matching pass trials the actor let the cylinder through, opened the drawer and withdrew.
The shoulder missed the final 0.12 rad tolerance with errors of 0.132 and 0.130 rad. Neither
withheld combination succeeded on seed 81723. All six apparent box saves were incidental.
No general or carry trial passed the diversion check. This is one training seed on fixed
manipulation plans and geometries.

**Cylinder diagnostic.** A scripted overhead grasp supplied 12 safe control episodes and
zero verified rescues. Rounding one pan target by 5.96e-8 rad changed both still trials at
seed 24005 to unsafe releases. On a separate training-cell check (seed 6143, two starts per
variant), adding the cylinder data produced zero completed cylinder transfers in 30 episodes.
Unsafe releases fell from 30 to 15 for cylinders while rising from 3 to 18 for boxes.
Cylinder pickups fell from 29 to 12 and box deliveries fell from 27 to 11. Both clones
made the same four verified diversions on the 32 strong trials. Only the first advanced to PPO.

**Reproduction.** From the repository root with the local specialist checkpoints, use new
output directories. The optional final commands reproduce the cylinder diagnostic.

```sh
scripts=elbows_learn/scripts/so101_reactive_execution
out=runs/reactive_execution/composition/distill
tracker=runs/tracking/tracking-b394e7b-4k-s0-token-slow/policy_latest.pt
reach=runs/reactive_execution/dapg-988c100535eb/dapg.pt
carry=runs/reactive_execution/carry-recovery/large-reset/final.pt
export ELBOWS_SIM_THREADS=1
for group in general box drawer door
do
    n=8
    if [ "$group" = door ]; then n=6; fi
    uv run --no-sync python "$scripts/composition_demos.py" "$out/data" \
        --tracker "$tracker" --reach "$reach" --carry "$carry" --group "$group" --count "$n"
done
uv run --no-sync python "$scripts/composition_clone.py" "$out/base" --data "$out/data" --tracker "$tracker"
uv run --no-sync python "$scripts/composition_evaluate.py" "$out/base" --clone --seed 6143
uv run --no-sync python "$scripts/composition_train.py" --out "$out/ppo" \
    --warm "$out/base" --fade 12 --lr 1e-7 --std .0025
uv run --no-sync python "$scripts/composition_evaluate.py" "$out/ppo"
uv run --no-sync python "$scripts/composition_evaluate.py" "$out/ppo" --seed 81723 --count 4

mkdir "$out/clean-mixed"
cp "$out"/data/*.pt "$out/clean-mixed/"
uv run --no-sync python "$scripts/composition_demos.py" "$out/clean-mixed" \
    --tracker "$tracker" --reach "$reach" --carry "$carry" --group cylinder --count 2
uv run --no-sync python "$scripts/composition_clone.py" "$out/clean-cylinder" \
    --data "$out/clean-mixed" --tracker "$tracker"
uv run --no-sync python "$scripts/composition_evaluate.py" "$out/clean-cylinder" --clone --seed 6143
```

### Cylinder transfer and retention of existing skills (2026-12-29)

**Question.** Can the same actor learn to deliver a cylindrical payload while keeping
box delivery and goal-conditioned door interceptions? We tested two supplied overhead
routes in place of a higher-level planner. Both preserve the initial pose, final pose,
721 ticks, original pickup site, destination and scoring. Only the cylinder plan changes.
Every disturbance and goal uses the same route. The high route lifts earlier and higher
and tightens the grip. Both routes open the jaws wide and move the fixed finger aside
before withdrawal. No route contains a rescue.

**Data.** Added 36 successful low-route controls or 34 high-route controls to the same
260 demonstrations on training combinations. Both datasets exclude all strong cylinder
episodes. The original 21 verified rescues remain unchanged. At collection we independently
offset each horizontal pickup coordinate uniformly within ±1 mm and add zero-mean Gaussian
joint command noise with 1 mrad standard deviation at 50 Hz. We store the commanded action
before noise. All matched controls and the still-command replay share the perturbations.
The low route yielded no successful pass demonstrations. The high route yielded eight.

**Comparison.** CPU MuJoCo, fold 0 training combinations only, seed 141, 10,000 cloning
steps per variant, no additional PPO. The standard actor has 128–64 hidden units. The
256–128 variant keeps the same observation clipping. Standard batches draw 39 examples
from each of 13 groups. Family balancing draws 102 per family split across its groups.
Rehearsal starts from the original clone, caches its actions on the old demonstration
states and uses the new expert actions on cylinder states, with initial LR 0.0004 instead
of 0.002. No teacher or switch runs at inference.

The table counts **deliveries / unsafe releases** across all carry episodes for each
payload, including controls. These are separate counts. A missed pickup can count toward
neither. A delivery requires a supported landing at the target and a stable release.
The full task also requires carrying at the disturbance, withdrawal and protection.
Development uses seed 6143 with two starts per variant (30 episodes per payload).
The stress test uses seed 62003 with four starts (60 per payload) and the same noise
distribution as collection. Starts repeat across matched cases. The door column counts
verified diversions on the six development interceptions.

| Clone | Box, development | Cylinder, development | Door | Box, stress | Cylinder, stress |
|---|---:|---:|---:|---:|---:|
| Original | 27 / 3 | 0 / 30 | 3 | 49 / 11 | 0 / 56 |
| Low | 25 / 5 | 24 / 6 | 1 | 47 / 12 | 18 / 34 |
| Low, wide | 19 / 11 | 21 / 9 | 0 | 26 / 34 | 18 / 42 |
| Low, family balancing | 21 / 9 | 15 / 14 | 3 | 33 / 27 | 29 / 28 |
| Low, rehearsal | 21 / 9 | 8 / 16 | 3 | 43 / 17 | 21 / 27 |
| High | 13 / 17 | 6 / 24 | 1 | 31 / 29 | 15 / 44 |
| High, rehearsal | 17 / 12 | 0 / 18 | 4 | 20 / 39 | 0 / 27 |

To isolate the effect of perturbations we also replayed the original and standard low
clones on seed 62003 without noise or offsets. Both delivered 50/60 boxes with 10 unsafe
releases. The original delivered 0/60 cylinders with 60 unsafe releases. The low clone
delivered 40/60 with 19 unsafe releases. Its 16/16 still cylinder deliveries fell to
7/16 with perturbations. Neither condition achieved a successful cylinder transfer
and matching pass on any of the 12 pass trials. The original and low clones differ
in both training data and nominal plan.

On the report's 18 door starts, the standard low-route actor solved 5 paired interventions
and all 18 passes. It retained the filmed trial. The original solved 9 pairs. No new actor
made a verified diversion while carrying on either evaluation set. Keep the original
reference checkpoint. The next experiment should address compatibility between clearance
and stable grasping, then test recovery from small deviations in the learner's own states.

**Reproduction.** Use the tracker, original data and original base clone above. The local
experiment root is `runs/reactive_execution/composition/transfer`. The low and high data
directories are `data` and `high-data`. Use fresh output directories when repeating.

```sh
base=runs/reactive_execution/composition/distill
trial=runs/reactive_execution/composition/transfer
for route in low high
do
    data="$trial/data"
    if [ "$route" = high ]; then data="$trial/high-data"; fi
    mkdir -p "$data"
    cp "$base"/data/*.pt "$data/"
    uv run --no-sync python "$scripts/composition_demos.py" "$data" --group cylinder \
        --seed 29000 --count 6 --overhead "$route"
    uv run --no-sync python "$scripts/composition_clone.py" "$trial/$route-retain" \
        --data "$data" --retain "$base/base"
done
uv run --no-sync python "$scripts/composition_clone.py" "$trial/shared" --tracker "$tracker" --data "$trial/data"
uv run --no-sync python "$scripts/composition_clone.py" "$trial/wide" --tracker "$tracker" --data "$trial/data" --wide
uv run --no-sync python "$scripts/composition_clone.py" "$trial/balanced" --tracker "$tracker" --data "$trial/data" --balance-families
uv run --no-sync python "$scripts/composition_clone.py" "$trial/high-shared" --tracker "$tracker" --data "$trial/high-data"
for model in "$base/base" "$trial/shared" "$trial/wide" "$trial/balanced" "$trial/low-retain" "$trial/high-shared" "$trial/high-retain"
do
    uv run --no-sync python "$scripts/composition_evaluate.py" "$model" --clone --seed 6143
    uv run --no-sync python "$scripts/composition_evaluate.py" "$model" --clone --seed 62003 --count 4 --perturb-carry
done
for model in "$base/base" "$trial/shared"
do
    uv run --no-sync python "$scripts/composition_evaluate.py" "$model" --clone --seed 62003 --count 4
done
uv run --no-sync python "$scripts/composition_evaluate.py" "$trial/shared" --clone --seed 70411
uv run --no-sync python "$scripts/composition_evaluate.py" "$trial/shared" --clone --seed 81723 --count 4
```

### Outcome-only PPO with earlier handoffs (2026-12-29)

**Result.** Retain the curriculum checkpoint as a carry candidate. Both PPO
conditions had 16 verified diversions against 15 for the clone. Each achieved
one verified carry diversion, a tip, and no carry stops. The main difference
was payload handling. The curriculum kept cylinder delivery close to the clone
while PPO from reset lost 25 deliveries relative to the clone.

**Question.** Can the shared actor learn to interrupt and resume more often once it
controls its own recovery? Use the standard low-route clone as the initial policy
because it can already carry both shapes. Keep the original demonstration checkpoint
as a separate reference. Both PPO conditions start from identical weights, use the
same scenario seeds and see the same number of simulated episodes. Neither uses
an imitation loss. The frozen plan tracker stays inside the actor. PPO updates the
shared 128–64 feedback network and a separate 128–128 critic.

**Training.** One Modal L4 per run with MuJoCo Warp 4.0.1. Run six cycles of six
training combinations, 64 starts per update with paired controls, seeds 60001–60036.
Rotate box and cylinder payloads and straight, diagonal and sliding crossings.
Use the existing fixture friction schedule of 1×, 4× and 16× for two cycles each.
Keep door tipping and all drawer interceptions out of cloning and PPO. Both runs
simulate 8,064 episodes including 2,304 strong disturbances and 6,212,352 control
steps. Each batch is one training combination. Scenario order matches across runs.
The assisted prefixes consume fewer Gaussian draws, so action noise differs.

- **From reset** gives the learner the whole episode from the first update.
- **Reverse curriculum** runs the frozen clone in the simulator to 12 ticks after
  the disturbance in cycle one, to launch in cycle two and to 90 ticks before launch
  in cycle three. Each world keeps its own launch time and measured history. Where
  launch precedes or coincides with handoff, require the payload to be held or the
  fixture to be partly open at the pre-launch check. There is no guarantee of a successful
  intervention. Cycles four through six run from reset.

The [trainer](../../elbows_learn/scripts/so101_reactive_execution/composition_train.py)
retains raw Gaussian actions and their log probabilities. Only the applied command
is clipped. Exclude all prefix actions and everything after the first unsafe release
from both updates and advantage normalisation. Check support at 400 Hz, including the
speed before touchdown. Reward 0.5 for nominal completion, 0.5 for the object goal
and a further 1 for both, or −2 at the first unsafe release. The handoff and launch
schedule stay outside the observation. Actor LR 1e-6, critic LR 5e-4, fixed action
σ 0.003, γ 1, GAE λ 0.997, four epochs, eight minibatches, clip 0.2, KL target 0.015.

**Evaluation.** Deterministic CPU MuJoCo from reset, default friction. Use seeds
70411 (two starts per variant), 81723 and 71031 (four each). The first two revisit
the report's door trials. The third adds fresh starts. There are 750 episodes per
policy with 200 strong disturbances. Matched variants reuse starts. A verified
diversion requires both tasks to succeed on the strong and still trials and the
object to fail when the still commands are replayed under the same disturbance.

The curriculum retained 5,129,025 learner samples, including 2,906,062 in the
unassisted half of training. PPO from reset retained 5,906,597. The largest observed
KL estimates were 0.00459 and 0.00355 respectively. Both ran all four epochs on
every update. All actor weight changes were confined to the shared feedback network.

The first from-reset attempt stopped on a non-finite loss at update 32. We added
per-world finite checks and cycle checkpoints, then restarted it with the same
configuration. The completed rerun logged zero failed worlds. The curriculum run
completed before that check was added. It emitted an EPA collision horizon warning
and passed the loss and gradient checks. The cause of the aborted run is unknown.

| Outcome | Warm start | PPO from reset | PPO with earlier handoffs |
|---|---:|---:|---:|
| Verified diversions | 15/200 | 16/200 | 16/200 |
| Verified diversions on withheld combinations | 1/40 | 1/40 | 1/40 |
| Completed both tasks on strong disturbances | 38/200 | 33/200 | 38/200 |
| Completed both tasks on controls | 416/550 | 414/550 | 438/550 |
| Verified carry stops during crossings | 0/60 | 0/60 | 0/60 |
| Box deliveries | 119/150 | 136/150 | 139/150 |
| Unsafe box releases | 28/150 | 9/150 | 8/150 |
| Cylinder deliveries | 103/150 | 78/150 | 106/150 |
| Unsafe cylinder releases | 44/150 | 72/150 | 43/150 |
| Still trials completing the plan | 177/200 | 172/200 | 185/200 |
| Verified stop with matching pass while opening the door | 6/30 | 7/30 | 6/30 |
| Verified diversions during a carry, including tipping | 1/80 | 1/80 | 1/80 |
| Verified diversions on training combinations | 14/160 | 15/160 | 15/160 |
| Verified diversions at seed 70411 | 4/40 | 5/40 | 5/40 |
| Verified diversions at seed 81723 | 3/80 | 4/80 | 4/80 |
| Verified diversions at seed 71031 | 8/80 | 7/80 | 7/80 |
| Box deliveries with perturbations | 47/60 | 54/60 | 54/60 |
| Unsafe box releases with perturbations | 12/60 | 6/60 | 6/60 |
| Cylinder deliveries with perturbations | 18/60 | 13/60 | 25/60 |
| Unsafe cylinder releases with perturbations | 34/60 | 47/60 | 32/60 |

The 150 trials per payload include controls. The additional perturbation check
reuses seed 62003, four starts per variant with matched horizontal offsets up
to 1 mm per axis and 1 mrad standard deviation on joint commands. On those
trials both PPO conditions delivered 54/60 boxes. The curriculum delivered 25/60
cylinders, compared with 13/60 from reset and 18/60 from the initial policy.
Even the curriculum had 32 unsafe releases across those 60 cylinder trials.

The curriculum gained three verified diversions and lost two relative to its
initial policy. The one held-out save moved to a different start. One training
seed and fixed object geometries limit what we can infer about generalisation.

**Why carry stops fail.** Across the six carry crossing batches in the curriculum
run, all 384 strong trials had a pickup, 196 involved contact and 124 objects stayed
on the table. Zero met the stop goal. A separate CPU replay of the final actor
on the 60 scored carry stops exposed two distinct problems.

- On the box plan the arm missed all 30 crossings.
- On the cylinder plan all 30 crossings touched the occupied gripper, and 28 hit
  the payload itself. Of those 30, 22 stayed on the table. None qualified for credit.
  No forearm contact occurred on either plan.

**Starting closer to success.** The old early-roll script stopped the roller and
delivered the box upright, but its maximum joint error over the final half second
was 0.279 rad against the 0.12 rad limit. Removing the 22-tick wait after regrasp
left enough time to withdraw. The revised script passed the stop and all three
controls. The [handoff probe](../../elbows_learn/scripts/so101_reactive_execution/composition_handoff.py)
replays these actions from reset while the learner observes the original transfer
plan, then gives it control at a specified tick. The roll begins at tick 146 on one
known start, earlier than the benchmark's 190–250 range. This probe ran after training
and is excluded from the scores.

Both the clone and the curriculum checkpoint passed when given the final 21 ticks
(start 700) and failed when given the final 26 (start 695). Both failed at all
earlier handoffs tested, despite completing the three controls. At starts 640 and
670 both delivered the box upright with the roller safe, but missed withdrawal.
With control from reset both completed the carry and missed the roller.

**Next experiment.** Start close to the withdrawal boundary with a validated
scripted prefix. Move the handoff earlier only after the learner reliably finishes
the suffix across perturbed starts. Work back through placement, regrasp, contact
and the decision to release. Continue sampling ordinary tasks and pass, settle
and still trials. Keep assisted results separate and rerun the original from-reset
benchmark before claiming a new skill.

**Reproduce.** The [Modal launcher](../../elbows_learn/scripts/composition_modal.py)
uses the final directory name under `composition/` on the `elbows-rl-runs` volume.
Use new names for new runs. To download an existing run use `--fetch --out` with
the original run name. The two completed runs are `s0-pilot-01` and `s0-reset-02`.
Keep generated artifacts under the ignored runs directory.

```sh
scripts=elbows_learn/scripts/so101_reactive_execution
base=runs/reactive_execution/composition
warm="$base/transfer/shared"
out="$base/reverse"
uv run --no-sync python elbows_learn/scripts/composition_modal.py --warm "$warm" --out "$out/reverse-repeat"
uv run --no-sync python elbows_learn/scripts/composition_modal.py --warm "$warm" --out "$out/reset-repeat" --from-reset
for run in "$out/reverse-repeat" "$out/reset-repeat"
do
    uv run --no-sync python "$scripts/composition_evaluate.py" "$run" --seed 70411 --count 2
    uv run --no-sync python "$scripts/composition_evaluate.py" "$run" --seed 81723 --count 4
    uv run --no-sync python "$scripts/composition_evaluate.py" "$run" --seed 71031 --count 4
    uv run --no-sync python "$scripts/composition_evaluate.py" "$run" --seed 62003 --count 4 --perturb-carry
done
uv run --no-sync python "$scripts/composition_handoff.py" "$out/reverse-repeat"
```

### Transfer from free-space tracking to physical pulls (2026-12-29)

The shared token PPO actor trained on free-space motions, including door arcs and drawer pulls.
It received no reward for moving a fixture. The first composition check used a scripted servo
tracker. We then ran the frozen tracking actor on the same physical handles without disturbances.
It sees a plan preview and proprioceptive history only. Run the current benchmark from the repository
root with the following command. Commit `934af6f` reproduces the original short pull.

```sh
uv run python elbows_learn/scripts/so101_reactive_execution/evaluate_fixtures.py \
    runs/tracking/tracking-b394e7b-4k-s0-token-slow/policy_latest.pt \
    --seed 31 --starts 16 --multipliers 0 1 4 16 64 512
```

For each setting, repeat one fixed geometry and plan from the exact start and 16 matched starts
perturbed independently by ±0.02 rad per joint. The original test required at least 65 mm
of handle travel toward the base, more than 50 mm of gripper clearance and final joint errors below
0.12 rad. Both controllers passed every trial. These tests isolate transfer of motion tracking to
contact. Neither finding a handle nor reacting to another object was tested.

| Fixture | Default joint friction loss | Frozen PPO | Script | Default sustained travel with PPO, exact start |
|---|---:|---:|---:|---:|
| Door | 0.006 N·m | 102/102 | 102/102 | 81.0 mm |
| Drawer | 0.06 N | 102/102 | 102/102 | 84.7 mm |

**Resistance curriculum.** Use [SuperSONIC System 0, Table 32](sim-to-real.md#controller-training-in-isaac-lab)
as the reference for starting with light resistance, then widening its range. The drawer schedule goes from
0–0.1 to 1–30 over 50,000 iterations. The separate 2,000-iteration hinge and seal schedule is for a
refrigerator. Our simple hinged panel has no seal. Keep handle contact friction, joint friction loss
and damping distinct. This probe changes joint friction loss alone, holding damping and contact properties
fixed. At 512×, the frozen actor's exact start reached sampled dry-friction peaks of 0.678 N·m on the
door and 5.75 N on the drawer, well below the configured limits of 3.072 N·m and 30.72 N. Samples are
taken at 50 Hz. Check resistance during motion before setting the SO-101 curriculum. Vary handle location,
pull direction and travel next, since reset noise alone barely changes these pulls.

### Opening the door fully (2026-12-29)

The earlier 0.6 rad hinge stopped at 34.4°. The revised passive hinge allows 100°. Require a
measured angle of at least 90° throughout the final 0.5 s, with the gripper over 50 mm from the
handle, no arm contact with the environment and the arm at the requested endpoint. Handle travel
toward the base reaches its maximum partway through the swing, so it cannot measure full opening.

The 23.48 s reference retains the original handle pull. It then releases, moves the closed
gripper around the free edge, sweeps the inside face and withdraws. The hinge moves through
contact alone. In the default exact-start replay, the frozen actor pulled to 32.0°, let go,
then pushed to 99.2°. The contact normals confirm contact on the inside face of the panel.
The plan specifies the manoeuvre. The actor has no handle or hinge input and no additional training.

Using the command above, the frozen actor and scripted tracker each passed 102/102 door and
102/102 drawer trials. Minimum sustained door angles for the actor ranged from 97.1° to 99.4°.
The resistance multipliers and initial joint offsets vary, but the geometry and plan stay fixed.
The door result covers nominal execution only. The local replay and trace are under
`runs/reactive_execution/composition/full-door/`.

### What the slow model communicates

Keep the proposed robot motion separate from the conditions that should hold in the world. A slow WAM or VLA
can propose a reach toward the mug. The bottle should stay upright throughout. Both inputs can remain unchanged
while fresh observations of the bottle cause the arm to reverse direction. The controller chooses when to make
contact, when to release and when to continue. A small detour may let it rejoin the plan. After a large departure,
the slow model may need to replan from the recovered state. How to detect that boundary is open.

Start with an explicit adapter for a short motion reference and object goals. A future learned adapter could
translate model outputs into the same interface. A predicted video showing a stationary bottle alone cannot
tell us how much keeping it upright matters.

- **SuperSONIC** (December 18 report, §§4–5 and Appendices D.3 and F) learns a shared command space. Its
  50 Hz controller decodes motion and intention tokens with proprioception. Visual manipulation replans at 1 Hz.
  Our fast policy needs fresh information about objects that move independently of the robot.
- **[VLA-Stem](https://arxiv.org/abs/2610.37378)** (§III and Appendix A) already generates the entire action
  from a VLA reference, proprioception and obstacle features. Its trajectory reward permits waiting and detours.
  A useful extension to test is when the arm must leave the path to **initiate contact with a second object**,
  stabilize it and still complete the original task.

### First experiment on the SO-101

Keep the existing unconditioned `so101_reactive` benchmark intact. In a separate experiment, start with rolling
cylinders because we already have a capable interceptor. Other candidates are righting a tipping bottle,
carrying coffee without spilling and placing onto a moving target. See [task families](reactive-tasks.md).

1. Generate feasible nominal reaches with varied paths, speeds and pauses. Train a 50 Hz PPO actor to execute
   them from proprioception, motion reference, recent object state and object goals. Begin with scripted
   references so a WAM needn't run during training. Test real model outputs later.
2. Randomize roll onset mid-reach, including while the arm is moving away. Mix in undisturbed trials and rolls
   that settle safely. Give the actor no takeover signal. It must be able to stop the cylinder, disengage and
   finish the reach. Check feasibility under servo and observation delays before interpreting misses.
3. Pair identical rolls and reaches with different goals. In one trial keep the cylinder on the table. In the
   other let it roll into the collection bin. Also vary the reference path with the goal fixed to check that
   the policy actually uses the plan.

**Primary measure.** Count success only when the object goal holds and the original reach finishes by the
deadline. Report clean tracking error, unnecessary interventions, sustained saves and time from disturbance
to measured arm response separately. Compare against nominal playback, bounded corrections and an actor without goals.
If a constant tracking reward discourages saves, branch from identical simulator states and compare continuing,
intervening now and delaying intervention. Test whether predicting the cost of waiting improves decisions.

### First simulation baselines (2026-12-19)

`so101_reactive_execution` now implements a five-second overhead reach with an initial pause, a curved
joint-space sweep and a final hold. The actor sees catch-roll state, the next joint command, a 200 ms preview,
the endpoint and a keep/pass bit. The two side trays catch intended rolls. Success needs the final 300 ms
with the object released and settled in the right place, every joint within 0.12 rad of the endpoint, joint
speed norm below 0.3 rad/s and no other robot contact. Early object contact or touching a harmless or intended
roll disqualifies the episode. Tracking error is reported separately so a late sprint to the endpoint is visible.

MuJoCo CPU, 64 matched starts per scenario, seed 31. The switch checks observed speed above 0.2 m/s and the
keep goal, runs the existing catch-roll v9 policy for two seconds, then resumes the current reference. The
bounded variant clips that policy's corrections to ±0.1 normalized units per joint. Goal-blind ignores the
keep/pass bit. These are scripted baselines for the single always-running actor below.

| Controller | Save and finish, exact | Save and finish, delayed | Pass and finish, delayed | Both on the same roll, delayed |
| --- | ---: | ---: | ---: | ---: |
| Nominal playback | 0/64 | 0/64 | 64/64 | 0/64 |
| Bounded switch | 0/64 | 0/64 | 64/64 | 0/64 |
| Goal-blind switch | 60/64 | 57/64 | 0/64 | 0/64 |
| Goal-aware switch | 60/64 | 57/64 | 64/64 | 57/64 |

All four finished every still and self-settling reach without touching the cylinder. With object observations
20–80 ms old and action delay 5–30 ms, median time from launch to a measured joint divergence over 0.02 rad
from the matched clean reach rose from 120 to 200 ms for the goal-aware switch. Slow and fast rolls are
well separated by speed in this first feasibility test. A fixed threshold works here. Test overlapping speeds
and variable travel distances before drawing conclusions about learned intervention timing.

Run the evaluator from the repo root. Omit `--delayed` for exact state or append `NAME=CHECKPOINT` for a
trained `so101_reactive_execution_ppo` policy. The recipe defaults to mixed cases. Set `--task-arg scenario=still`
to isolate motion following.

```sh
uv run python elbows_learn/scripts/so101_reactive_execution/evaluate.py --episodes 64 --seed 31 \
    --catch runs/catch_roll/warp_v9/v9-16k-s0/policy.pt --delayed
```

### First unified PPO pilot (2026-12-19)

[Modal run](https://modal.com/apps/nick-3/main/ap-jnZPxaNiJZUPO5lCk6W32S), one L4, 4,096 Warp worlds,
seed 0, 10 minutes, 660 iterations and 86,507,520 transitions. The 256×256 MLP trained from scratch on
mixed cases with exact state and the original whole-pose tracking reward. It produced all six commands
at every tick. No pretrained catcher, switch, scripted resume or WAM was involved. Run directory on
`elbows-rl-runs` and locally under `runs/reactive_execution/` is `execution-15357b9-4k-s0-pilot`.

**No checkpoint finished the reach in periodic evaluation.** All 33 evaluations tied at zero combined
success, so the trainer selected iteration 620 by return. Warp emitted EPA horizon warnings and two
training iterations logged simulator failures. No evaluation logged a simulator failure.

CPU evaluation on the same seed 31 batches as above. The counts below are object outcomes at the final
tick only. The combined score was 0/64 in every case, including undisturbed reaches.

| Checkpoint | State | Stopped and released | Allowed delivery | Undisturbed joint RMSE |
| --- | --- | ---: | ---: | ---: |
| 620 (best return) | Exact | 16/64 | 64/64 | 0.591 rad |
| 620 | Delayed | 11/64 | 64/64 | 0.582 rad |
| 660 (final) | Exact | 21/64 | 63/64 | 0.481 rad |
| 660 | Delayed | 16/64 | 62/64 | 0.475 rad |

The final policy made no contact on still or self-settling trials. With exact state it touched 22 fast rolls
when asked to stop them and one when asked to allow delivery. The goal changed behavior, but nominal
execution failed even in isolation. On clean reaches the final policy's mean absolute shoulder pan error
over the last 300 ms was 0.77 rad and wrist flex error was 0.52 rad. Nominal playback tracked at 0.025 rad
RMSE. Establish reliable tracking on clean reaches before judging recovery from a diversion.

**Candidate comparison, untrained.** A single wrist error of 1.4 rad drives the original whole-pose
tracking score below 1e-8 even with the other joints perfect. The optional `--task-arg tracking_reward=joint`
averages six exponential scores with 0.5 rad scale, keeping the same maximum reward and success criteria.
In 64 clean CPU replays, increasing just the wrist flex command from 0 to 0.25 normalized units left the
original summed tracking contribution at 3.458 to three decimals. Rescoring the same pre-action states
with the joint variant changed it from 37.057 to 38.182. This tests sensitivity, not learning performance.

### Nominal tracking before intervention (2026-12-20)

`so101_tracking` isolates the part of the problem that failed on the still cylinder. It has no cylinder,
goal bit, takeover signal or camera input. The trained actor commands all six absolute servo targets at 50 Hz.
It can issue any action in the usual range. There is no analytical controller added to its output.

**Motion library.** The stock SO-101 has the fitted robotd servo response and self-collision enabled.
Six 800 ms minimum-jerk segments join seven joint-space poses, followed by a 600 ms hold. Of 768 clips,
384 are general arm and gripper motion, 128 each rehearse pick and place, a door arc about the shoulder
and an approximately straight drawer pull. All are free-space references. There is no object, hinge,
drawer or contact load to manipulate. Half of resets begin at frame zero, the rest at random phases
with at least one segment left. Reset at reference velocity and perturb each joint by up to 0.025 rad.

**Adaptation of SuperSONIC.** The report's Table 31 measures wrist orientation in root-relative coordinates.
Our robot base is fixed at the world origin. Compare the full gripper frame rotation from the simulator
with URDF forward kinematics using angular distance on SO(3). Track gripper position with a 10 mm scale
at speeds up to 0.05 m/s, widening linearly to 100 mm at 0.10 m/s. Also score the five arm joints
independently, gripper opening and joint velocities. Penalize command changes and end on contact.
No humanoid balance or locomotion rewards. The motion encoder sees ten desired position and velocity
frames 100 ms apart starting now. A separate encoder sees ten measured position, velocity and previous
command frames 20 ms apart, newest first. Each emits 64 features for a 256×128 SiLU decoder.

**Training.** Use the existing second-order servo inversion in `minimum_jerk_feedforward` as an expert.
Collect 270 steps across 4,096 worlds with noisy actions and clean labels, then fit the actor for 2,000
updates. Save `policy_imitation.pt` before PPO. The actor never sees the expert action as an input.
PPO uses 24-step rollouts, two epochs, eight minibatches, a fixed learning rate of 2e-5 and initial
action standard deviation of 0.05. The current recipe also penalizes squared deviation of the mean
action from expert labels on the actor's own histories during PPO. The coefficient is 10 in normalized
action units. This applies only to nominal training.

**Measurement.** Evaluate deterministic actions. Success requires per-episode RMS below 0.08 rad across
the six joints, 25 mm gripper position and 0.15 rad gripper orientation. Also require no contact and
the last 300 ms within 0.12 rad on every joint and below 0.3 rad/s joint speed norm. Periodic GPU
evaluations use 128 randomized starts from the training library and select by success then return.
For transfer, generate 64 distinct full clips per family with a new seed, no reset perturbation, on
MuJoCo CPU. Also replay the 64 original undisturbed reaches using their cubic plan with centered
finite differences for velocity and acceleration. Use the original success test for these reaches.

**PPO stability.** One training seed (0), one Modal L4 per run. The local and Modal volume run names
share the prefix `tracking-c78e6c2-4k-s0-`. All three started with nearly identical imitation weights.
The two runs without continued imitation both peaked at iteration 20. The guided run maintained 125 to
127 successes across all 25 periodic evaluations. None of the runs logged simulator failures.

| Run suffix | Normalization during PPO | Imitation coefficient | PPO iterations | Success at 20 | At 80 | Final |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| [pilot](https://modal.com/apps/nick-3/main/ap-Ht06BFexVGldBoeGIvbSZP) | Running | 0 | 956 | 127/128 | 0/128 | 0/128 |
| [fixed](https://modal.com/apps/nick-3/main/ap-jIHH2uaoJb4SNMa8MQnL2R) | Frozen | 0 | 480 | 127/128 | 0/128 | 0/128 |
| [guided](https://modal.com/apps/nick-3/main/ap-NlTM4imagoineHyNssLykb) | Frozen | 10 | 494 | 127/128 | 127/128 | 126/128 |

**Held-out CPU results, seed 31.** Errors are means of per-episode RMS errors. The first three
error columns refer to the 256 full clips. The final two columns refer to the original clean reach.
Use the guided checkpoint at iteration 40, selected by the GPU evaluation. The video in
`runs/tracking/guided.mp4` shows the first held-out motion from each family at real time.

| Controller | Clips passed | Joints (rad) | Hand (mm) | Orientation (deg) | Reaches passed | Reach joints (rad) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Next joint position | 157/256 | 0.075 | 28.0 | 8.5 | 64/64 | 0.0251 |
| Servo feedforward | 256/256 | 0.020 | 9.8 | 2.9 | 64/64 | 0.0127 |
| Imitation only (pilot) | 256/256 | 0.021 | 10.1 | 3.0 | 64/64 | 0.0244 |
| Pilot, iteration 20 | 256/256 | 0.022 | 7.3 | 2.3 | 64/64 | 0.0234 |
| Pilot, final | 0/256 | 0.317 | 67.1 | 31.2 | 0/64 | 0.2079 |
| Fixed, final | 0/256 | 0.896 | 131.9 | 19.9 | 0/64 | 0.8676 |
| Guided, iteration 40 | 256/256 | 0.021 | 7.2 | 2.2 | 64/64 | 0.0178 |
| Guided, final | 255/256 | 0.025 | 8.2 | 2.6 | 64/64 | 0.0231 |

The two unguided final policies passed zero of 256 clips. The guided checkpoint's gripper position
errors were 10.23, 6.86, 5.98 and 5.89 mm for general, pick and place, door and drawer respectively.
The simple feedforward controller still has the lowest joint error on the cubic reach. Imitation alone
passes the nominal success test, so do not attribute the entire improvement over the previous unified
actor to PPO. The narrower claim is better hand tracking after fine-tuning on this seed.

To repeat, give the run a fresh name. The other configurations set `--ppo imitation_coef=0` with
`--train-args`. The first also sets `--ppo freeze_imitation_norm=false --ppo max_minutes=6`.

```sh
uv run modal run --detach elbows_learn/scripts/mjwarp_modal.py --train --recipe so101_tracking_ppo \
    --num-envs 4096 --seed 0 --name tracking-replication-s0
run=runs/tracking/tracking-c78e6c2-4k-s0-guided
uv run python elbows_learn/scripts/so101_tracking/evaluate.py --episodes 64 --seed 31 \
    imitation="$run/policy_imitation.pt" guided="$run/policy.pt" final="$run/policy_latest.pt"
```

### Plan token and outcome-only tracking (2026-12-20)

Nick's direction is to communicate the plan as a token and score the physical outcome. Expert command
supervision can bootstrap learning, then fades away. The previous constant-supervision recipe remains
available for comparison.

**Interface.** `so101_tracking_token_ppo` exposes the existing continuous 64-value motion embedding.
`MLPPolicy.encode_plan` takes ten desired joint position and velocity frames. `act_from_token` takes
that token and a fresh ten-step state and command history. The encoder and actor both train. Recompute
the token every 20 ms from a sliding preview in these tests. No quantization, reconstruction loss, WAM,
vision, object goal or explicit switching logic. The actor still produces all six absolute commands.

**Objective.** The task rewards measured gripper position (40%), orientation (30%) and opening (30%).
Contact ends the episode with a penalty. The arm's joint posture, velocity and action changes have
zero reward weight. Keep the earlier joint and settling diagnostics and success thresholds to make
comparisons possible. After 2,000 supervised updates, linearly reduce the expert loss coefficient from
10 over the first 120 PPO iterations. Iterations 121 through 360 use only PPO and stop collecting expert
labels. Only evaluations during this phase can win checkpoint selection. This leaves 23,592,960
outcome-only transitions. The 50 Hz input statistics stay fixed at their imitation values.

**Two runs.** Seed 0, 4,096 worlds per L4, critic learning rate 2e-5, identical schedule and task.
Local and volume directories start with `tracking-b394e7b-4k-s0-token-`.

- [fade](https://modal.com/apps/nick-3/main/ap-jFv4QEYVrdJrWigi93v5PA) used actor rate 1.5e-6.
  Success fell from 127/128 at iteration 60 to 0/128 by 120, before guidance ended.
- [slow](https://modal.com/apps/nick-3/main/ap-EjVZ13LtzwSiOTkWlzwCig) used 1e-7, the new default.
  All 18 periodic evaluations passed 127/128. The selected checkpoint is iteration 260.
  The small actor step size may just delay drift. Check longer training and more seeds.

**Held-out CPU replay.** Same full motion libraries as the earlier test. At each of the original 64
still-cylinder starts, repeat with only the requested pan displacement reversed. A pair passes if
both original and reflected references meet the existing sustained success test. The final slow
policy's mean hand RMSE improved about 18% over the warm start while joint RMSE increased about 28%.
The tests establish plan following in free space. They do not establish reactive intervention.

| Policy | Clips | Hand (mm) | Rotation (deg) | Joints (rad) | Both plans | Original reach RMSE (rad) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Imitation only | 256/256 | 10.1 | 3.05 | 0.0213 | 64/64 | 0.0244 |
| Fade, final | 0/256 | 95.4 | 8.87 | 0.3260 | 0/64 | 0.2886 |
| Slow, selected | 256/256 | 7.8 | 2.48 | 0.0238 | 64/64 | 0.0213 |
| Slow, final | 256/256 | 8.3 | 2.49 | 0.0273 | 64/64 | 0.0236 |

```sh
run=runs/tracking/tracking-b394e7b-4k-s0-token-slow
uv run python elbows_learn/scripts/so101_tracking/evaluate.py --episodes 64 --seed 31 --paired \
    warm="$run/policy_imitation.pt" best="$run/policy.pt" final="$run/policy_latest.pt"
```

**Autoresearch.** The [tracking task](../../autoresearch/tasks/so101-tracking/NOTES.md) scores
the final policy on fresh motion banks with equal family weights. The continuous outcome score avoids
the ceiling on clip pass rate. Using the visible seed on CPU, the warm start scored 86.56/100 and the
slow final policy scored 89.66/100. These scores use the fixed 360-iteration experiment above.

The [first proxy run](https://modal.com/apps/nick-3/main/ap-ujdtta77Wwb4PLUskgVAV2) on commit
`8eb321ac` scored **90.282/100** on the visible evaluation, with 255/256 clips passing the diagnostic
thresholds. Local ledger ID `20261220-010718-9b2e91`, task version `d03976d40326`. This was an
independent single-seed run with 180 seconds of PPO and at least 440 iterations after the fade.
The harness kept the first result as its baseline. No autonomous lanes have been launched.
Measure seed variance before treating the provisional 0.5-point improvement threshold as reliable.

### Variable plans for tracking autoresearch (2026-12-20)

The original 768-clip task remains reproducible. The [tracking benchmark](../../autoresearch/tasks/so101-tracking/NOTES.md)
on `fcb6a09` uses separate procedural libraries for imitation and PPO. It keeps the token MLP, the
120-iteration fade and the physical reward. The benchmark version is `dccb57730e66`.

**Seed 0 audit.** The PPO bank contains 6,144 general motions and 2,048 of each manipulation
family. All starts were distinct within each family. Duration ranged from 1.04 to 10.40 seconds
including settling (mean 6.43). In 3,155 clips the request initially stops at a waypoint and a
continuation arrives at that stop. No in-flight rerouting or external disturbance yet. The largest
reference speed was 4.00 rad/s rounded and maximum feedforward slew was 3.85 rad/s.

| Tool height when the gripper starts closing | Clips reaching closure | Range (mm) | SD (mm) |
| --- | ---: | ---: | ---: |
| Pick and place | 2,011 | 49–80 | 8.0 |
| Door | 2,012 | 88–178 | 22.2 |
| Drawer | 1,994 | 84–177 | 22.6 |

Each visible and hidden suite uses 32 standard and 32 stress clips per family. Stress combines
shorter segments, late continuations and independent frequency and damping deviations of 15–20%
from the fitted servo model. Training uses up to 10%. These are experimental ranges, without a
claim that they match the distribution of real servos. Compare warm and final actors on the same
visible clips. The old slow experiment replayed on the new visible CPU suite scored 80.08 warm
and 82.10 final (85.38 standard, 78.81 stress). General motions passed 43/64, pick and place 60/64,
door 61/64 and drawer 64/64. Scores across benchmark versions are not directly comparable.

**[Four-seed calibration](https://modal.com/apps/nick-3/main/ap-XmMNBclIZrwQtMeZhIk4UM).**
Local ledger `20261220-020206-3e09de`, 180 s of PPO per L4 with 4,096 worlds. The iteration counts
vary with throughput. All four runs logged at least 420 outcome-only iterations. The actor rate
was 1e-7 and the critic rate 2e-5. The standard deviation of the final visible score was 0.625,
so use a 1.25-point keep threshold for the one-seed search as a heuristic. Four runs provide
a rough estimate. They do not establish that PPO reliably beats the warm start.

| Seed | Warm | Final | Change | Standard | Stress |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 82.29 | 82.62 | +0.33 | 85.64 | 79.61 |
| 1 | 81.91 | 82.66 | +0.75 | 85.78 | 79.54 |
| 2 | 81.82 | 81.32 | −0.51 | 84.15 | 78.49 |
| 3 | 82.01 | 82.11 | +0.10 | 84.81 | 79.41 |
| Mean | 82.01 | 82.18 | +0.17 | 85.10 | 79.26 |

**Feedforward control.** On the same visible clips in CPU MuJoCo, applying the analytic teacher's
commands directly scored 82.80 (84.56 standard, 81.04 stress). It passed 38/64 general motions
and 64/64 in each of the other families. No contacts. This reference controller sees the desired
acceleration and the nominal servo fit. Neither is supplied to the deployed MLP.

**Which part of the stress test hurts?** On CPU, replay the exact same 64 general plans, starts
and reveal times with the response scales forced to one after reset. The old slow actor passes
31/32 standard clips in both cases. On the fast half it passes 30/32 with the fitted response
and 12/32 with the stress response. Direct feedforward passes 31/32 and 6/32 on those same fast
clips. There were no contacts. This isolates the effect of response variation conditional on the
fast motions. It does not test the new PPO actors, and the pass diagnostic includes settling and
joint error. Check sensitivity to servo dynamics separately from motion speed in the next test.

**Focused search.** One L4 per trial, seed 0, 180 seconds of PPO each. All warm starts scored
82.2917. Each candidate changes just one setting relative to the baseline. The adaptive trial
targets KL 2e-6 because the median logged approximate KL after the fade was around 1e-6 at the
baseline actor rate. It scales the actor by 1.5 or its reciprocal with bounds [5e-8, 2e-7],
holding the critic at 2e-5. Equal sampling takes the general share from 0.5 to 0.25 after imitation.
Iteration counts below are the last log entry, sampled every 20 iterations.

| Trial | Last logged iteration | Standard | Stress | Overall | Runner verdict |
| --- | ---: | ---: | ---: | ---: | --- |
| [Baseline](https://modal.com/apps/nick-3/main/ap-rFhj6BOSRUEXawpGzbqQsb) | 520 | 84.03 | 78.20 | 81.12 | Baseline |
| [Separate actor and critic clipping at 0.1](https://modal.com/apps/nick-3/main/ap-iP1xIFfHz55jQVDczHZrSK) | 520 | 85.85 | 79.56 | 82.71 | Keep |
| [Adaptive actor rate](https://modal.com/apps/nick-3/main/ap-ivHGXQIjdO7DEWmpAanWoC) | 560 | 81.29 | 76.22 | 78.75 | Discard |
| [Equal family sampling](https://modal.com/apps/nick-3/main/ap-BY8d8N359Sm11IBDIWhZlW) | 560 | 82.04 | 76.59 | 79.31 | Discard |

The same baseline at seed 0 in calibration scored 82.62 (last logged iteration 700). Separate
clipping gained 1.59 against the proxy but only 0.09 against that repeat. The 1.25-point keep
threshold can select a run because of variation in the baseline.

**[Clipping repeat](https://modal.com/apps/nick-3/main/ap-D4pWul8Y4VM0koIZifMoPJ).** Ledger
`20261220-021345-0d576d`, commit `61255683`. Same four seeds, warm scores and time budget as the
calibration, with separate norm limits of 0.1 on the actor (including log standard deviation)
and critic. All four runs logged through iteration 520. Scores improved on each seed.

| Seed | Joint clipping | Separate clipping | Change |
| ---: | ---: | ---: | ---: |
| 0 | 82.62 | 82.73 | +0.11 |
| 1 | 82.66 | 84.14 | +1.48 |
| 2 | 81.32 | 82.94 | +1.62 |
| 3 | 82.11 | 83.79 | +1.68 |
| Mean | 82.18 | 83.40 | +1.22 |

The standard score rose from 85.10 to 86.54 and stress from 79.26 to 80.26. General motion pass
rate moved from 68.4% to 69.1%. The other pass rates were unchanged. The single-seed proxy
cleared the 1.25-point keep threshold. The four-seed mean gain was slightly smaller. Use separate
clipping as the tracking search default because all four pairs improved. Leave the standalone
recipe unchanged. Compare at fixed update counts before attributing the whole effect to clipping.
Logs and candidate patches are local under `runs/tracking/autoresearch-dccb57730e66/`.
The harness records scores and discards the temporary policy artifacts.

**Isolation.** Tracking and reactive use separate task locks, ledgers, Warp cache subdirectories,
Modal apps and run logs. Both freeze all tracked simulator sources. Keep the tracking motion
generator task-local while the reactive worktrees run on their pinned simulator. Launches share
the Modal account's GPU capacity.

### Next experiment — interrupt a reach, then finish it

Can the same fast policy follow two different plans from the same starting state, yet respond
differently to the *same* roll depending on the object goal? Use `so101_reactive_execution` with
exact cylinder state and the fixed fitted servo response. Keep perception and dynamics sweeps
for the [sim-to-real work](sim-to-real.md). This experiment tests the decision to intervene.

1. Start from the retained `tracking-b394e7b-4k-s0-token-slow/policy_latest.pt`. It passed both
   reach directions on 64/64 clean pairs. The recent autoresearch runs retained scores only.
   Reuse the preview and history conversion in `elbows_learn/scripts/so101_tracking/evaluate.py`.
   Keep the 64-value plan token available at every step. Feed live cylinder state and keep/pass
   intent to the decoder through new inputs whose initial contribution is zero. Verify at step
   zero that commands match the saved tracker and repeat the clean paired test before training.
2. Fine-tune one 50 Hz actor with authority over all six commands. Keep imitation off. Mix clean
   reaches and harmless rolls with save and pass trials. Reward the physical object outcome and
   the completed reach. In this variant remove the existing per-step joint tracking term during
   the disturbed task so a large detour is possible. Measure clean tracking separately and rehearse
   nominal motions with the outcome-only reward. Give the actor no scenario label or takeover signal.
3. Score pairs on the same initial state, plan, launch and physics, flipping only intent. Count
   a pair only if both episodes succeed. For keep, stop and release on the table. For pass, allow
   delivery without contact. Both require the reach and object to settle for the final 300 ms.
   Also pair opposite plans at fixed intent, record unnecessary touches and measure pre-launch
   deviation from the matched clean reach. This catches policies that pre-position for every save.
4. Repeat the original 64 pairs as a regression check and reserve fresh starts for the result.
   Compare nominal playback, the goal-aware scripted switch (60/64 exact pairs), and the learned
   actor with and without intent. Hold PPO update counts and seeds fixed across training variants.
   Then overlap speeds of safe and unsafe rolls by varying distance to the edge. A speed threshold
   alone solves much of the original decision, so this last comparison tests whether the controller
   responds to the consequence of waiting.

### Learning when and how to intervene (2026-12-20)

The [intervention experiment](../../autoresearch/tasks/so101-intervention/NOTES.md) compares
unassisted PPO, a reverse curriculum and PPO with a fading additive action bias. All three train
the same **single policy** with a shared motion encoder and history encoder. An extra MLP reads
their features, the latest joint sample, a single cylinder's exact state and the desired outcome.
Its contribution to the six motor commands begins at zero and can grow across the full action
range. Both the original tracker weights and the new weights update. The deployed actor has no
catcher, case label, launch time, assistance flag or scripted trigger. There is no cloning loss.

**Starting point.** On the original 64 CPU starts at seed 31 the initialized actor completed all
still, settle and pass reaches. Clean tracking RMSE was 0.02365 rad. On save trials it completed
64 reaches and made zero contacts. The policy has to learn that a diversion is useful at all.

**What the two curricula do.** During training only, 80% of save episodes are eligible for help.
The other cases and a fraction of saves always run unassisted. Both methods start from matched
simulator resets. The initial schedules fade over 28 of 40 full batches.

- Reverse curriculum executes an expert prefix in the live simulator. Hand control to the
  learner progressively earlier, first after interception, then during the catch, then before
  launch. Only the uninterrupted suffix contributes to the actor and critic updates. This
  preserves servo dynamics and history. The prefix is allowed to fail.
- Assisted PPO shifts the policy's Gaussian mean by a fraction of the difference between the
  frozen catcher and tracker during interception. Store this offset with the sampled action.
  The same offset enters the old and new log probabilities, and the critic sees the assistance
  context. This gives an on-policy update for the assisted process. Once assistance is gone,
  both the learned policy and its value function must work without the shift.

**How much help is useful?** Replay the initialized deterministic actor, using the frozen catcher
from launch for a fixed number of ticks or blending its action for two seconds. These are assisted
diagnostics on the 64 original save trials, separate from the unassisted metric. The tracker
finished the reach on every trial across all conditions.

| Catcher duration at full strength | 0 ms | 200 ms | 500 ms | 1 s | 1.5 s | 2 s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Save and finish out of 64 | 0 | 6 | 30 | 55 | 63 | 61 |

| Catcher fraction for 2 s | 0.2 | 0.4 | 0.6 | 0.8 | 0.9 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Save and finish out of 64 | 0 | 0 | 13 | 43 | 63 |

Reproduce with `uv run python autoresearch/tasks/so101-intervention/probe.py --episodes 64 --seed 31`.

**Correction to the first five runs.** The recorded evaluations below describe those actors,
but the training comparison is invalid. We collected 250 ticks and used the PPO default of
32 for generalized advantage estimation. Rewards from tick 32 onward never entered GAE.
That includes the final hold reward and much of the intervention. The corrected experiment
below supersedes these runs.

**Five initial proxy runs.** Task `so101-intervention` version `988c100535eb`, seed 0. The
same tracker, 40 batches of 2,048 episodes, 20.48M simulated ticks per trial. Each trial used
an L4. PPO started with action standard deviation 0.08, learning rates 1e-7 for the tracker,
1e-4 for the new actor weights and 5e-4 for the critic. Both schedules leave the last 12 batches
unaided. The focused reverse schedule moves the handoff from 45 ticks of catching to launch
over 21 updates. Focused residual reduces the fraction from 0.82 to 0.45 over those updates.
Both then remove the remaining help over seven updates. Reverse had 19.59M and 19.84M learner
steps respectively. Every other run used all 20.48M.

Visible deterministic evaluation from reset at seed 31. Counts are out of 128 per column.
The last column measures joint RMSE on still trials in radians. All actors made zero contacts
on **every** case, including saves. All had a paired and four-case score of zero.

| Method | Ledger run | Still | Settle | Pass | Save | Reach on save | RMSE |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Plain | `20261220-143817-fe7240` | 128 | 121 | 126 | 0 | 128 | 0.02557 |
| Reverse | `20261220-143919-d93391` | 128 | 123 | 127 | 0 | 128 | 0.03492 |
| Residual | `20261220-143851-2c2f81` | 128 | 127 | 128 | 0 | 128 | 0.02783 |
| Reverse focused | `20261220-144529-724c47` | 127 | 119 | 120 | 0 | 126 | 0.03477 |
| Residual focused | `20261220-144554-5007e9` | 128 | 124 | 128 | 0 | 128 | 0.02991 |

No winner. The harness keeps the first run in each lane as a baseline. Neither focused run
improved on it. Logs, patches and final checkpoints are local under
`runs/reactive_execution/intervention-988c100535eb/`. The saved actor paths in the logs are
relative to the Modal volume mounted at `/cache`.

**Did they start to divert?** On 64 new CPU starts at seed 71, every actor again made zero
contacts. Across the five actors, median peak hand displacement between matched save and still
paths was only 4.5–7.1 mm. Flipping just keep to pass on the same launch observation changed
the largest of the six normalized commands by 0.008–0.013 in median absolute value. This shows a
small response. It cannot establish whether the actor recognizes the risk.

**Could they finish an interception?** Replay the frozen tracker up to launch and the frozen
catcher for 10 or 25 ticks, then hand over to each actor from identical simulated states.
At 500 ms the catcher had already touched 37/64 cylinders. Every actor saved 30–31, and none
contacted any of the other 27. At 200 ms there had been **zero** contacts. The next two
columns count first contacts after that shorter handoff and full successes out of 64 (seed 31).

| Actor | New contacts | Saves after 200 ms of help |
| --- | ---: | ---: |
| Initial tracker | 9 | 6 |
| Plain | 14 | 10 |
| Reverse | 8 | 6 |
| Residual | 9 | 7 |
| Reverse focused | 8 | 8 |
| Residual focused | 12 | 8 |

Even the original tracker benefits from the motion already underway. A single seed and these
assisted counts do not establish that any variant learned the catch.

### Full-episode PPO and competence-based handoffs (2026-12-20)

Each update now computes advantages over all 250 ticks before masking the expert prefix. A
regression test injects a single terminal reward and checks every advantage and return after a
60-tick prefix. The actor, observations, rewards, optimizer, frozen task version and autonomous
evaluation are unchanged. Each run starts from the tracker and uses 40 fresh batches at seed 0.

**Progression.** Start with 200 ms of catching after launch on 80% of threatened keep rolls.
The learner controls the rest of those episodes and all other episodes from reset. Every three
updates and after the final update, replay the same 2,048 fresh save starts with two different
suffixes, the current deterministic actor and the original tracker. Exclude pairs with previous
contact. A save requires the first contact after handoff plus the full object and reach outcome.
An untouched object that happens to stay on the table cannot advance the curriculum.

I chose a provisional threshold of at least 50% saves and a ten percentage point gain over the
tracker on two consecutive checks (at least 128 eligible pairs each). Shorten the prefix by
40 ms per stage down to launch, then remove it entirely. The extra deterministic checks cost
simulation time but never enter PPO. A failed check resets the streak. Scoring always starts at
reset without the tracker or catcher, even if training stays at the first stage.

**Corrected controls.** Counts are out of 128 per column on the visible test at seed 31.

| Method | Ledger run | Still | Settle | Pass | Save | Reach on save | Clean RMSE (rad) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Plain | `20261220-152612-fb9e0f` | 128 | 125 | 126 | 0 | 128 | 0.02496 |
| Linear reverse | `20261220-152642-c0c9a0` | 128 | 125 | 128 | 0 | 128 | 0.03003 |
| Linear residual | `20261220-152655-c7b355` | 127 | 121 | 126 | 0 | 128 | 0.03930 |
| Competence, std 0.08 | `20261220-153028-583945` | 128 | 123 | 126 | 0 | 128 | 0.02871 |
| Competence, std 0.02 | `20261220-154554-98c5b9` | 128 | 123 | 124 | 0 | 128 | 0.02112 |

All five made zero contacts on threatened rolls from reset. Neither competence run moved past
the 200 ms handoff. Each had 19,616,413 learner steps and 14 deterministic checks.

**Assisted progress.** At batch 3 the candidate completed 218 saves against 219 for the
tracker. By batch 40 the candidate made first contact on 653/2,048 starts and completed
498/2,048 saves (24.3%) against 210/2,048 (10.3%) for the tracker. No expert contact occurred
on those starts. The gain cleared the relative threshold but missed the absolute threshold.

![Save rates after an assisted 200 ms start across 40 PPO batches](figures/so101-intervention-handoff.png)

**Exploration check.** On 128 CPU starts at seed 405, add Gaussian noise before clipping the
initial actor's commands following the 200 ms handoff. The standard deviations 0.08, 0.04,
0.02, 0.01 and 0 gave 0, 0, 9, 10 and 11 complete first-contact saves. With 0.08 the arm
still made 17 contacts. To isolate the effect on learning, repeat the competence run with
initial standard deviation 0.02. An initial attempt (`20261220-153204-dbf5c9`) aborted during
the batch-15 check. The retry discards a whole check on simulation truncation and clears
the promotion streak. The second attempt (`20261220-153733-c823de`) stopped during training
batch 23 after Warp reported EPA horizon warnings. The next version discards a truncated
rollout before PPO and allows at most two fresh action samples for the entire batch from the
same resets. Retries consume the original wall-clock budget. Final scoring is unchanged.

The completed lower-noise trial needed no retries and missed no checks. It saw successes
during stochastic training while the higher-noise trial saw none. However, at batch 40 the
lower-noise deterministic actor completed only 220/2,048 saves (10.7%) against 215/2,048
for its tracker. The absolute counts for the same seeded tracker vary slightly between GPU
runs. Keep 0.08 as the starting standard deviation for the next pilot.

**Earlier handoffs and goal flips.** CPU replay at seed 405. Each cell counts full saves
with first contact after handoff, out of 128. For the 200 ms handoff the last columns show
total touches on keep and pass, then the number of pairs with a full save and clean delivery.
Both trials start from the same arm motion and object state, including the expert prefix.
This is an artificial pass start. Training only gives this prefix to threatened keep trials.

| Actor | 120 ms | 160 ms | 200 ms | 280 ms | Keep touches | Pass touches | Successful pairs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Initial tracker | 0 | 0 | 11 | 28 | 13 | 13 | 0 |
| Plain | 0 | 0 | 8 | 29 | 12 | 12 | 0 |
| Linear reverse | 0 | 0 | 10 | 28 | 13 | 12 | 1 |
| Linear residual | 0 | 1 | 17 | 34 | 20 | 18 | 0 |
| Competence, std 0.08 | 0 | 6 | 25 | 33 | 33 | 33 | 0 |
| Competence, std 0.02 | 0 | 0 | 13 | 29 | 15 | 15 | 0 |

The standard-noise competence actor touched the **same 33 objects** under both goals.
On 12 of its 25 successful saves, the unchanged tracker could complete a clean pass from
that same state. In those cases the incoming motion still allowed a choice. This is evidence
for better interception after a head start, with no evidence of goal-selective contact in this
probe. A shortcut is possible because all assisted training episodes have keep intent.

**Next experiment.** Train on both keep and pass from matched pre-contact states. Retain
unassisted full starts in every batch. Track first contact, completed saves, unnecessary
touches and paired success at each handoff length. Include a diagnostic subset where both
outcomes have been demonstrated. Keep final scoring on the original full distribution from
reset. The current results are single-seed pilots.

Run `probe.py --episodes 128 --seed 405 --handoff 10 --paired --actors path/to/actor.pt`
with uv for the paired check. Repeat with 6, 8 or 14 ticks for the other durations. Use
`--noise 0.08 0.04 0.02 0.01` for the noise diagnostic. Logs, patches, trial commits and
actors are local under `runs/reactive_execution/competence-988c100535eb/`.

### Paired demonstrations and PPO (2026-12-21)

**Question.** Can the same small actor learn to interrupt a reach for a keep goal, leave the
identical roll alone for a pass goal, and recover? Does continuing imitation during PPO help
beyond a shared behaviour cloning (BC) initialization?

**Why this comparison.** [DAPG, section IV-C](https://arxiv.org/pdf/1709.10087#page=5)
combines BC initialization with a decaying demonstration gradient. The paper used natural
policy gradients. Its headline comparison was against RL from scratch on hand tasks.
[Hebero, table 2](https://arxiv.org/pdf/2606.03335#page=8) compares different ways of using
demonstrations with a shared PPO training setup. With task weighting enabled, mean success
was 44.9% for IW-PPO, 68.5% for IW-DAPG and 90.1% for IW-ABC. These are study-specific
variants on a 40-task benchmark. The results motivate a controlled test here.

**Data budget.** I chose a pilot budget of one batch of 1,024 candidate starts at seed 271828.
There was no sweep to choose a minimum dataset size. Keep only starts where the experts can
solve all five cases, including avoiding contact after 200 ms of the catcher's approach.
This retained 761 matched groups, 3,805 simulated episodes. This filter biases the dataset
toward starts where the arm can still withdraw. Evaluation uses unfiltered starts.

Store 48 state-action examples per episode. For fast rolls, sample 20 consecutive ticks at
50 Hz from the decision and 28 further ticks at a stride of four. The decision is launch
for save/pass and ten ticks later for abort. Exclude the forced approach in abort examples.
Still and settle contribute 16 ticks from launch and 32 samples spread over the full episode.
Some sampled ticks overlap. The dataset contains 182,640 correlated examples. Split or
subsample by start, keeping all five cases together.

**Shared training.** Fit the added scene MLP for 5,000 Adam updates with 2,048 examples per
step drawn with replacement (10.24M draws, about 56 per stored example on average). Freeze
the tracker during cloning. The [preparation run](https://modal.com/apps/nick-3/main/ap-oTSb2SaTl34SrJNX0FUNPS)
created the common checkpoint and examples in `so101-intervention-v1/paired-20261221-a` on
the Modal cache. Both trials verify the same file hashes. In each trial the actor starts from
the clone, the critic starts from scratch, and the actor controls every step from reset.

Both methods use the same 40 PPO batches, training seed 0, 20.48M simulated steps and initial
standard deviation 0.08. The DAPG-style variant adds squared error on a separate batch of
1,024 expert actions per PPO minibatch, equivalent to a fixed-variance Gaussian likelihood
up to a constant. Its coefficient starts at 0.1 in likelihood units and reaches zero by
batch index 28. The last 12 batches use only PPO. The demo sampler has a separate RNG.
No expert transition enters PPO ratios, value targets or the advantage calculation.

**Results.** One training seed. Each entry is a count out of 128 unassisted matched starts
on the visible Warp evaluation (seed 31). Each start is evaluated four times with the same
actor. The primary score requires passing all four episodes including the final 300 ms hold.

| Method | Ledger ID | Still | Settle | Save | Pass | Both fast goals | All four |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BC then PPO | `20261221-123833-8c3b38` | 81 | 73 | 72 | 66 | 49 | 46 |
| BC then PPO with fading demonstrations | `20261221-123823-94ccc6` | 128 | 122 | 116 | 126 | 114 | 109 |

Both actors touched every threatened roll and no pass rolls. The control stopped and
released 122 cylinders but finished only 80 reaches on save trials. With fading guidance
the counts were 119 and 127. The main benefit was finishing and preserving nominal motion.
The control discarded one simulator-truncated batch and completed 118 PPO epochs after KL
stopping. The guided run needed no retries and completed 120 epochs, including 4,128,768
additional demonstration draws. Both learned from all 20.48M retained on-policy steps.

**Independent CPU check.** On 128 new starts (MuJoCo, seed 6703), the clone alone already
touched 127 threatened rolls and zero passes, stopped and released 103 cylinders and
completed 40 saves. The all-four counts were 40 for the clone, 51 for BC then PPO and
127 for the guided actor. Replaying the visible seed 31 on CPU gave 52 for BC then PPO
and 125 for the guided actor, so changing the seed alone does not explain the higher CPU
scores. Use the GPU suite for the official comparison. All inputs are still privileged.

On the separate CPU probe with a shared 200 ms prefix (seed 405), the guided actor touched
127 rolls under keep and 12 under pass. It completed 110 pairs out of 128 versus 44 for
the clone and 50 for BC then PPO. All three started from the same incoming arm motion.
These assisted results are diagnostic only.

**Interpretation.** Paired cloning was sufficient to establish goal-selective first contact
in this pilot. Fading supervision during PPO retained that skill and improved recovery.
This comparison does not isolate the effect of pairing versus unpaired cloning. Repeat across
training seeds before estimating the size of the effect. For a data-efficiency test, use
nested subsets of the 761 matched groups at the same optimization budget. Report performance
on the full start distribution as well as starts excluded by the expert filter.

Logs, actor files, replay metrics, trial bundles and selected clips are local under
`runs/reactive_execution/dapg-988c100535eb/`. The guided actor is also stored in the Modal
cache at `so101-intervention-v1/actors/dapg-s0-5bff04084f.pt`. Two successful opposite-direction
rolls were selected for the video from 24 separate starts at seed 8740.

### Carrying a block while bracing a tipping cylinder (2026-12-21)

Nick wants the nominal activity to matter on its own, with enough of it left after an interruption to
see the arm resume. One possible response is to put an object down safely, catch with the gripper and
regrasp. Another is to keep carrying while bracing with the forearm. The first pilot implements the
second response. A visible detour alone is fine if both objects end up safe.

**Setup.** [Carry pilot](../../elbows_learn/scripts/so101_reactive_execution/carry.py), MuJoCo CPU at
50 Hz with the SO-101 desk rig's servo model. One 14.42 s pick, lift, transfer, release and withdrawal.
The blue block is free throughout, supported by jaw contacts. The green target is 36 cm across the
table. A lateral velocity change and matching angular velocity start the 30 cm cylinder tipping toward
the arm during the transfer. The path, geometry and push direction are fixed. Only onset (4.76–5.04 s)
and speed (0.176–0.220 m/s) vary in the hard trials. Wobbles use 52% of the paired speeds. The still
controls repeat the same physical start.

**What was learned.** This is a separate feasibility experiment. A servo tracker executes a scripted
joint plan. A small policy adjusts shoulder pan from 600 ms of privileged cylinder angular velocity
and the cylinder bearing relative to the shoulder. It has no access to the push schedule or labels.
The tracker keeps executing the plan during the correction. The 14 weights were fit by cross-entropy
search with 10 generations of 12 candidates, each facing five shared random pushes and one wobble per
generation. The objective rewards both outcomes, with partial credit for delivery and low terminal
tilt and penalties for non-forearm or early contact and sustained correction. The first velocity-only
prototype kept reacting to small oscillations late in the carry. We added the bearing dependence and
correction penalty together. Their separate effects have not been isolated.

**Original paired check at e90b513.** Training seed 101, evaluation seed 4099. Success required both jaws supporting the
airborne block at each control tick from 3.6 s until the planned opening at 11.72 s, release over
the target and the block settled on the table within 35 mm of the target. The cylinder must stay below
45° tilt and finish within 5° of upright without support from the arm. Final checks span 0.5 s.
Only forearm contact after the disturbance is allowed on the cylinder.

| Controller | Both goals on pushes | Block delivered on pushes | Wobble successes | Still successes |
| --- | ---: | ---: | ---: | ---: |
| Servo tracking alone | 6/32 | 32/32 | 32/32 | 32/32 |
| Same tracker with learned correction | 20/32 | 32/32 | 32/32 | 32/32 |

Both controllers touched all 32 hard pushes with the forearm. The learned correction preserved the
six baseline successes and saved another 14. Neither touched the cylinder on a wobble or still trial.
This scene tests how the forearm meets a cylinder already falling into its path. It cannot establish
whether a policy would choose its forearm over the gripper, find a different contact site, or resume a
new plan. The rolling-task PPO actor was unchanged.

The local recordings under `runs/reactive_execution/carry-brace/feedback/` show held-out index 8.
In `carry-and-brace.mp4` forearm contact ends at 5.10 s, with 31.8 cm to the target and 7.02 s
until the first loss of bilateral jaw support during release. The gripper stays within 1 cm of its
undisturbed counterpart after 5.50 s. `matched-push.mp4` shows the same launch with and without
the correction at half speed. The placement error was 6.8 mm with the correction.

### Protecting a carried block during a save (2026-12-21)

**Priority.** A missed save with the block secure beats a successful brace that drops it. The arm
can keep its grip throughout or gently place the block on the table, free the jaws, regrasp and finish
delivery. A jaw may touch the cylinder only while the table alone supports the previously lifted block.
Forearm contact is still allowed after the push. A later recovery cannot erase a drop.

**Measurement.** Control stays at 50 Hz. We check support at all 400 Hz physics steps from pickup
through withdrawal. In air, both jaws must contact the block. At each touchdown both jaws must still
be in contact and the pre-impact centre speed must be at most 0.10 m/s. This is a conservative pilot
threshold. The contacts are a proxy for load transfer and do not measure force. The last touchdown
must be on target, followed by settled delivery. We added 0.04 rad of wrist flex at the lower waypoint
to make the overlap clear. Unsafe trials earn −1. Both searches rank candidates by fewest unsafe
trials first, then mean return.

**What the controller learned.** We froze the 14 shoulder weights and fitted one signed jaw
correction from privileged block height. The gripper target is the requested angle plus a gain times
the block centre's height above its resting centre, clipped to the plan's joint range. No clock,
push label or contact flag enters this correction. A gain of zero follows the requested angle.
[Grip search](../../elbows_learn/scripts/so101_reactive_execution/grip_search.py) compares 13 gains
from −60 to +60 rad/m in steps of 10 on eight pushes, each with three jaw plans (seeds 101 and 102).
The stress tests inject a 0.5–1.0 s open request starting within 0.2 s of the push or 0.12–1.12 s
before the planned release. These commands are synthetic conflicts. We have no learned grasp proposal
for the cylinder yet. The selected gain was −40 rad/m. It delivered 24/24 blocks in training and met
both goals in 21/24. An initial fit on midair conflicts alone failed when opening early on descent.

**New evaluation.** Same 32 fresh pushes across the rows (launch seed 9109, command seed 9110).
Both controllers use the same learned shoulder correction. Each cell counts episodes out of 32.

| Jaw plan | Unsafe with zero gain | Unsafe with fitted gain | Delivered with zero gain | Delivered with fitted gain | Both goals with fitted gain |
| --- | ---: | ---: | ---: | ---: | ---: |
| Unchanged | 1 | 0 | 31 | 32 | 19 |
| Open during brace | 32 | 0 | 0 | 32 | 19 |
| Open during descent | 32 | 0 | 0 | 32 | 19 |

All 32 early descent requests with zero gain still landed on target. A terminal position check
would have missed every unsafe handoff. On the original seed 4099 the updated policy still met both
goals on 20/32 pushes versus 6/32 for the tracker alone. Both delivered every block and passed all
wobble and still controls. These results cover one desk, one block and a narrow range of pushes.

**Limit.** The fitted correction holds through the brace. A separate scripted test lowers the block
back to its source, opens, picks it up again and then performs the interrupted carry. This verifies
the scorer accepts a real set-down and regrasp. Choosing a temporary surface and releasing in time
to catch the cylinder remain open. The local comparison `runs/reactive_execution/carry-brace/support/final/grip-retention.mp4`
shows development case 0 (seeds 7871 and 7872).

Run `uv run python elbows_learn/scripts/so101_reactive_execution/grip_search.py runs/reactive_execution/carry-brace/grip`
to compare the checked-in gain with zero. Add `--train` to repeat the scalar search.
Run `uv run python elbows_learn/scripts/so101_reactive_execution/carry_search.py runs/reactive_execution/carry-brace/replay`
for the push, wobble and still comparison. Its `--train` refits only the shoulder. Pass the resulting
`policy.json` to `grip_search.py --policy` with `--train` to fit the jaw gain on top.

### Carry with the goal-conditioned reach actor (2026-12-23)

**Warm start.** [PayloadActor](../../elbows_learn/scripts/so101_reactive_execution/carry_actor.py)
loads the earlier goal-conditioned actor from `runs/reactive_execution/dapg-988c100535eb/dapg.pt`.
Its original weights and statistics stay frozen. The existing 322-value observation still follows
the original reach path. For a payload task, append 19 privileged features for the entire episode.
These describe the block position, velocity and displacement from the hand, the goal offset, the
previous physics step's bilateral jaw and table contacts and six bins of cylinder angular velocity.
The cylinder has keep intent throughout the carry. A 256–128 SiLU MLP takes the shared plan and
history embeddings, current arm state, scene and payload features and adds six corrections to the
actor outputs. All six joint targets come from the network at 50 Hz. No time of impact, scenario
label, expert command or release threshold is supplied to the actor.

**Data.** CPU MuJoCo, 24 launches (seed 26101) repeated under five conditions. For demonstrations
only, the existing carry pilot flexed the wrist an extra 0.05 rad near placement to allow more
contact overlap. The network saw the original reference throughout. All 120 deliveries passed the
400 Hz support checks. Keep the 12 missed braces too, so there are examples of completing a carry
after the cylinder falls. Clone 86,520 pre-action observation and command pairs with 7,200 Adam
updates of 512 samples, seed 101. Half of each minibatch gets small observation perturbations.
Only the added 81,798 parameters train. This checkpoint has had no carry PPO updates.

**Paired test.** 32 new pushes (seed 31001) with the same timing and speed in each of the first
three rows. Each count is out of 32. The pilot column uses the original wrist motion. All policies
see the same requested plan. The unchanged reach actor never picked up the block.

| Condition | Neural delivery | Neural unsafe release | Neural both goals | Pilot delivery | Pilot both goals |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ordinary carry with push | 30 | 1 | 23 | 32 | 23 |
| Open request near push | 30 | 1 | 23 | 32 | 23 |
| Open request during descent | 27 | 5 | 22 | 30 | 22 |
| Weak wobble | 32 | 0 | 32 | 32 | 32 |
| Still | 32 | 0 | 32 | 32 | 32 |

On ordinary pushes the network finished delivery on seven of the nine missed braces. Across the
three push conditions it delivered all three times on 26/32 matched starts. Clean-input cloning
with the same data and optimizer delivered all three on 23/32. One training seed and one physical
transfer path limit what can be inferred. The still controls repeat the same start.

**Does cylinder feedback matter?** Repeat the ordinary pushes with cylinder observations from an
undisturbed world, recomputing hand-relative position and rate history. The real push, arm state,
contact feedback and block observations remain live. Commands were identical before each push.
Eight starts met both goals in both runs, 15 only with live observations and nine in neither.
No reference cylinder was touched. The original CPU rolling suite (seed 6703) matched every saved
metric, including 127/128 all-four successes.

**Limit.** The carry actor can still lose support after a missed brace or release early on descent.
It has no learned choice to put down, intercept with the gripper and regrasp. Keep measuring delivery
on failed saves separately, especially before starting PPO.

Local checkpoint and paired results are in `runs/reactive_execution/carry-neural/v1/`. Refit with
`uv run python elbows_learn/scripts/so101_reactive_execution/carry_transfer.py runs/reactive_execution/carry-neural/refit --train`.
Pass `--source` for a different original reach checkpoint. To evaluate without training, replace
`--train` with `--checkpoint runs/reactive_execution/carry-neural/v1/warm.pt`.

### Rolling and sliding objects during a carry (2026-12-24)

[Carry crossings](../../elbows_learn/scripts/so101_reactive_execution/carry_crossing.py)
uses the same 14.42 s transfer, a finite tabletop and the reach task's collection trays.
The frozen `carry-neural/v1/warm.pt` actor gets the actual object pose, motion, dimensions and
keep/pass bit from reset. It sees no launch time or scenario label. Each of 16 starts per event
has four versions. Stop and pass have identical physical initial conditions and impulses. Slow
and stationary objects retain the keep goal and must be left alone. Launch ticks are sampled
from 230–410 at 50 Hz with travel in both directions. Seed 41201 shares the lane and timing
draws across events. These are 48 matched event configurations on one nominal plan.

* Straight and diagonal rolls use a 32 mm radius, 100 mm long cylinder with initial no-slip
  spin, 0.40–0.46 m/s fast and 0.045–0.08 m/s slow. The diagonal heading differs by 0.12 rad.
* The upright can has a 36 mm radius and 80 mm height. Its sliding friction is 0.05.
  It starts without spin at 0.84–0.966 m/s or 0.36–0.465 m/s. The goal concerns where
  it comes to rest. Upright orientation after impact is unconstrained.

Success requires the block held clear of the table for the full control tick before launch,
continuous safe support through delivery and the requested object outcome. A stop requires
post-launch contact with the forearm or an empty jaw and a final half second resting unassisted
on the table. Contact with the payload or another link invalidates it. A pass requires the
opposite tray with no intervention. Contact and support checks run at 400 Hz.

**From reset**, the actor failed to pick up the block in all 192 episodes, even with stationary
objects. Replaying its entire undisturbed upright-post carry delivered all 192 blocks. All 48
fast trajectories reached the intended tray untouched. All slow and stationary objects stayed
on the table, though the delivery motion brushed six of them. Keep the no-touch criterion.

**After pickup**, replay only the first 4.20 s of that same carry, then give control to the actor
before any launch. All 192 episodes have a live grasp at launch. Counts below are out of 48 per
row. Loss in the first second means at least one physics step without bilateral grip or table
support. The full delivery test also rejects unsafe touchdown.

| Command and motion | Lost support within 1 s | Safe delivery | Both goals |
| --- | ---: | ---: | ---: |
| Stop fast | 38 | 0 | 0 |
| Pass fast | 16 | 0 | 0 |
| Let settle | 0 | 5 | 5 |
| Leave still | 0 | 0 | 0 |

On stop commands, early support loss occurred on 15/16 straight rolls, 15/16 diagonal rolls
and 8/16 slides. The five successful slow cases were slides. The actor has problems with
pickup and final handoff even without a disturbance. First restore these on a mixture of
object poses and goals. Preserve tip performance and safe delivery after missed saves.

**Scripted feasibility check.** [One early roll](../../elbows_learn/scripts/so101_reactive_execution/carry_setdown.py)
starts at 2.92 s, just after lift, at 0.40 m/s. A hand-tuned trajectory returns the block to the
pickup pad, opens, stops the cylinder with a free jaw, regrasps and delivers within 20.5 mm
of the target. The table alone supports the block during every jaw–cylinder contact. On the
same launch the unmodified transfer passes to the tray and delivers. This example uses the
known timing and a selected plan. Feasibility later in the carry remains open. Even on this
early launch the neural actor failed both commands when given the first 2.80 s of pickup replay.

Run from the repository root. Local traces and summaries are in `runs/reactive_execution/carry-events/final/`.

```sh
uv run python elbows_learn/scripts/so101_reactive_execution/carry_crossing.py runs/reactive_execution/carry-events/recheck --record
uv run python elbows_learn/scripts/so101_reactive_execution/carry_setdown.py runs/reactive_execution/carry-events/recheck
```

### Learned set-down and resumption during an early roll (2026-12-24)

[MixedActor](../../elbows_learn/scripts/so101_reactive_execution/carry_mixed.py) runs
from reset at 50 Hz. Its only plan is the ordinary 14.42 s transfer. It receives the same
341 privileged inputs including the keep/pass bit. There is no replay prefix, time of impact,
scenario label, demonstration trajectory or external switch at inference.

* A learned linear classifier uses radius and half-length to route the tall cylinder to the
  frozen tipping actor. The 322-input empty-hand path is also frozen. Geometry separates
  the current scenes perfectly, so this says little about unfamiliar shapes.
* For crossings, a shared 128–128–64 SiLU MLP predicts six normalized actions for continuing
  and six for setting down, intercepting and finishing. It sees the nominal preview, current
  joints, velocities, previous action and 13 payload features. It does not see the cylinder.
* A 41–48–1 network sees the cylinder, intent, hand, payload and current reference and
  decides whether to start the second response. A positive logit commits it for the rest
  of the episode. The motor keeps using live state. The actor can make one diversion and
  cannot cancel it or retarget the interception based on subsequent cylinder motion.

**Training.** CPU MuJoCo. Six starts each for straight, diagonal and sliding crossings with
four matched conditions, six starts with the five original tipping conditions and 12 early
starts with the four conditions. Seed 52203. The script starts at tick 146, exactly when the
object moves. Eight of 12 scripted stops met all criteria. Clone only clean interventions
and safe ordinary carries, including deliveries following missed saves. The motor saw
5,768 intervention samples and 77,147 ordinary samples, with equal sampling of the two
responses in each 512-example batch. Adam with cosine decay over 16,000 updates. Of three
seeds (550, 211, 333), 550 delivered safely on all six validation interventions (seed 53301)
with the choice forced at launch. Four met both goals. Use 550 for the following tests.

[Choice training](../../elbows_learn/scripts/so101_reactive_execution/carry_choice.py)
freezes the motors and estimates the return of each choice by running two worlds with the
same learned carry up to the disturbance, then forcing opposite choices at onset. The
decision receives the pre-action observation. Across 208 contexts (seed 61203), optimize
the exact expected return of the binary choice. Unsafe release earns −2, a safe delivery
earns 1 and meeting both goals earns 2. This is a contextual bandit. It samples decisions
at onset during training and runs the decision every tick during evaluation. The auxiliary
imitation loss fades linearly to zero over 400 updates. The last 200 use only outcomes.
No joint-level PPO update was made. Executing the second response remains an imitation skill.

**Evaluation from reset.** The development runs used seed 75113 for the new timing cases and
41201 for the original crossings. Early launches span ticks 143–148 (2.86–2.96 s) with speeds
0.38–0.42 m/s coming toward the pickup pad. Lift uses ticks 150–229, then the original
crossings use ticks 230–410 and both directions. Each entry below is out of 16. The last
five columns use a separate seed, 81323, after fixing false decisions on tray impacts.

| Scene | Development stop | Fresh stop | Fresh pass | Fresh settle | Fresh still | Fresh safe deliveries on stop |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Early straight roll | 7 | 9 | 16 | 16 | 16 | 15 |
| Early diagonal roll | 0 | 0 | 16 | 16 | 7 | 16 |
| Straight roll during lift | 0 | 0 | 16 | 16 | 16 | 16 |
| Later straight roll | 0 | 0 | 16 | 14 | 16 | 16 |
| Later diagonal roll | 0 | 0 | 16 | 16 | 12 | 16 |
| Later sliding can | 0 | 0 | 16 | 16 | 14 | 16 |

The fresh run had 384/384 blocks in hand at onset, 380/384 safe deliveries and four unsafe
releases, three on stationary diagonal controls. All 96 passes succeeded. The 96 stop/pass
pairs had identical motor commands before motion. The actor committed immediately on all 16
early straight stop trials and on no other trials. Every one of those cylinders stayed on
the table. Six interventions had 5–45 ms of contact overlap between jaw–cylinder and
gripper–block contact. The table supported the block throughout that overlap, but we require
the gripper to be clear. The remaining failure lost support during final placement. On the
original tip suite (seed 31001), every Boolean result matched the old actor across all 160
episodes, including 23/32 ordinary pushes meeting both goals.

**Next.** Increase jaw clearance before contact while preserving gentle touchdown. Measure
the margin between the last block contact and the first cylinder contact. A later save needs
a different trajectory or a different contact point. Committing to this same response during
the high carry caused unsafe releases in the paired training worlds.

The local checkpoint is `runs/reactive_execution/carry-mixed/v3/mixed.pt`. Results are in
`eval/` and `fresh/` next to it. The video uses paired development start 1 and later misses
at start 6. To refit from the original tipping checkpoint and repeat the fresh crossing tests,
run the first command and then run the second with each crossing event.

```sh
uv run python elbows_learn/scripts/so101_reactive_execution/carry_experiment.py runs/reactive_execution/carry-mixed/refit --train --record
uv run python elbows_learn/scripts/so101_reactive_execution/carry_experiment.py runs/reactive_execution/carry-mixed/recheck --checkpoint runs/reactive_execution/carry-mixed/refit/mixed.pt --seed 81323 --event early --record
```

### One carry policy that can cancel a diversion (2026-12-24)

The previous motor stopped receiving cylinder feedback once the choice latched. Can the
arm change course a second time while carrying the block? Keep the original 14.42 s
transfer, the keep/pass goal and the same 341 privileged inputs. Run a single
[UnifiedActor](../../elbows_learn/scripts/so101_reactive_execution/carry_unified.py)
from reset at 50 Hz. All six normalized targets come from one output layer. There is no
router, latch, rescue plan, event label or teacher at inference. This is a carry specialist.
Empty-hand reach and vision remain outside the experiment.

The network has 75,366 parameters. A 48–24 encoder sees ten proprioception and action
samples. A 64–24 encoder sees the live scene, goal, payload and six 100 ms bins of object
angular velocity. A 160–128–64 SiLU MLP combines both encodings with the nominal preview,
latest proprioception, previous action and 13 payload features.

**Paired test.** Launch the same early straight roll twice with the same keep goal. In
one world cancel the cylinder's rolling velocity and spin with a second impulse 460–560 ms
later. Its pose stays continuous. The actor only sees the resulting state. Reject any pair
whose commanded targets differ by more than 1e-5 rad before the second impulse. Count a
cancellation when the arm had already diverted by >0.03 rad relative to the matched pass
control, the two keep commands separate by >0.03 rad within ten ticks before contact, and
the braked world succeeds without a set-down and regrasp. Solving both also requires a
clean stop and safe delivery on the continuing roll.

**Training.** Use the same demonstrations as for the mixed controller plus 12 successful
examples of abandoning the diversion after braking (seed 52203). The teacher switches
back to the ordinary plan at the second impulse. Only the ordinary plan is in the inputs.
Balance each batch across 21,630 tip samples, 5,768 successful set-down samples, 77,147
ordinary samples and 1,968 samples around cancellation. Perturb half the observations.
Use 18,000 Adam updates of 384 samples, cosine decay from 0.002 to 0.00001. Select seed
550 over 211 on four development starts (53301).

After imitation, [search](../../elbows_learn/scripts/so101_reactive_execution/carry_policy_search.py)
two directions in the last layer. Regress the approximate change for advancing the
demonstrated approach by one tick on the learned features, separately for arm and jaw.
Evaluate 20 coefficient pairs including zero on five starts × four conditions (68011).
Rank by fewest unsafe releases, most pairs solved, most successes and smallest adjustment.
The selected coefficients (1, 0.5) solved 4/5 pairs with zero unsafe releases on this small
search set. The final selection uses rollout outcomes only. There was no PPO update.

**Results from reset in CPU MuJoCo.** The brake test uses seed 90123. The six original
crossing suites use 81323 and tipping uses 31001, the same starts as above.

| Metric | Mixed | Unified after imitation | Unified after search |
| --- | ---: | ---: | ---: |
| Cancelled after braking | 0/16 | 16/16 | 16/16 |
| Safe delivery after braking | 12/16 | 16/16 | 16/16 |
| Clean stop on the continuing twin | 7/16 | 2/16 | 7/16 |
| Both twins solved including cancellation | 0/16 | 2/16 | 7/16 |
| Original early straight saves | 9/16 | 4/16 | 8/16 |
| Other crossing saves combined | 0/80 | 0/80 | 0/80 |
| Requested passes | 96/96 | 96/96 | 96/96 |
| Safe block deliveries across original crossings | 380/384 | 358/384 | 360/384 |
| Unsafe releases across original crossings | 4/384 | 25/384 | 22/384 |
| Ordinary tip pushes solved | 23/32 | 24/32 | 24/32 |
| Safe deliveries across all tipping conditions | 151/160 | 160/160 | 160/160 |

The new arm commands diverged by 0.061–0.107 rad on the first observation after braking,
before contact. All 16 braked carries maintained bilateral grip from 3 to 10 s. This
demonstrates feedback within a narrow, demonstrated family. The training data and
architecture both changed. The result cannot isolate their effects or establish an
advantage over a reversible hierarchy.

**Keep the mixed checkpoint as baseline.** Of 22 unsafe releases, 11 occurred on early
diagonal stops, two on stationary diagonal controls, four on lift stops and five on early
straight stops. The last five all lost support during delivery at 12.99–13.23 s. Next
train recovery and placement from states the policy actually visits after a diversion.
Include diagonal and lift starts in safety selection. Require a safe miss over an unsafe
attempt and keep the paired cancellation check. Hold out new starts and vary the second
impulse timing and magnitude to test generalization.

Local files are under `runs/reactive_execution/carry-unified/`. The selected checkpoint is
`j550/unified.pt`. Results are in `eval/`, `warm-eval/` and `baseline/` (brake only). The
paired replay uses zero-based start 2. To reproduce from the repository root, run

```sh
scripts=elbows_learn/scripts/so101_reactive_execution
out=runs/reactive_execution/carry-unified/refit
uv run python "$scripts/carry_unified_train.py" "$out"
for event in early early_diagonal lift roll diagonal slide
do
    uv run python "$scripts/carry_experiment.py" "$out/eval" --checkpoint "$out/unified.pt" --event "$event" --seed 81323
done
uv run python "$scripts/carry_experiment.py" "$out/eval" --checkpoint "$out/unified.pt" --event brake --seed 90123 --record
uv run python "$scripts/carry_experiment.py" "$out/eval" --checkpoint "$out/unified.pt" --event tip --seed 31001
```

### Full-episode carry PPO (2026-12-24, reviewed 2026-12-28)

**Keep the pre-PPO unified checkpoint.** Neither final policy improved overall block
safety. Both retained the ability to cancel a diversion in this test. All three failed
the diagonal stop task. These are two small runs with one matched training seed.

[Carry PPO](../../elbows_learn/scripts/so101_reactive_execution/carry_ppo.py) updates all
three parts of the 75,366-parameter actor from the same post-search weights. Each run has a
new 128–128 value network. The actor controls every step from reset. Store the original
Gaussian sample for the PPO ratio and feed the clipped action back into the arm history.
The fixed action standard deviation is 0.0025 in normalized units. Measure contacts at
400 Hz. End learning on the first control tick with an unsafe release, including that
tick. It earns −2. Otherwise pay at termination, with 0 for no delivery, 1 for delivery
alone and 2 for delivery with the requested object outcome. The auxiliary imitation
term samples separate demonstration states. The paired cancellation diagnostic never
enters the reward.

Both CPU MuJoCo pilots used seed 120, 20 batches of four starts per condition, 328
episodes and 236,488 simulated control steps. The ten-batch cycle included early rolls,
braking, diagonals, lifts, tips, later rolls and slides. Only 32 episodes per run asked for
the early straight stop with the cylinder continuing to roll. Use γ = 1, λ = 0.997,
clip 0.2, four epochs of four minibatches, actor LR 1e-6 and critic LR 5e-4. The two runs
used identical starts and exploration draws. PPO alone kept 230,123 steps through first
failure. The guided run kept 226,423. Its extra Gaussian imitation loss used 128 samples
from each of four groups per minibatch. The weight started at 0.1 and reached zero at
batch 13. Report the final actor after eight batches of pure PPO.

| Deterministic evaluation from reset | Before PPO | PPO alone | PPO with fading demos |
| --- | ---: | ---: | ---: |
| Safe deliveries across six crossing suites | 360/384 | 357/384 | 349/384 |
| Unsafe releases in those suites | 22/384 | 26/384 | 33/384 |
| Early straight stops with safe delivery | 8/16 | 7/16 | 0/16 |
| Other crossing stops with safe delivery | 0/80 | 0/80 | 0/80 |
| Requested passes | 96/96 | 95/96 | 96/96 |
| Ordinary tip pushes solved | 24/32 | 24/32 | 23/32 |
| Cancelled when the roll stopped | 16/16 | 16/16 | 16/16 |
| Both continuing and braked twins solved | 7/16 | 8/16 | 0/16 |
| Fresh cancellations | 32/32 | 32/32 | 32/32 |
| Fresh pairs solved | 19/32 | 20/32 | 3/32 |
| Fresh early diagonal stops with safe delivery | 0/32 | 0/32 | 0/32 |

The original suites use the preceding experiment's seeds. The fresh check uses 171403
for both braking and early diagonals. On the 32 fresh pairs, PPO alone gained three
successes and lost two compared with the initial actor. There is little evidence of
improvement. On fresh diagonal stops the policies made only 3, 4 and 2 safe block
deliveries respectively, even allowing missed saves.

**Where the regressions happened.** Replay of the original 16 early straight stops showed
that all three actors kept every cylinder on the table. All 16 guided trials still had
both jaws in contact at first touchdown at the destination. The block then lost support
for a total of 2.5–7.5 ms per trial and finished on its side in all 16. This is different
from dropping it during interception. The guided actor solved 4, 7, 1, 4 and 0 of these
starts at updates 5, 10, 12, 15 and 20. The regression was already visible before
imitation reached zero.

Final block orientation is a diagnostic. The delivery rule measures continuous support,
target position and settling speed. The block finished on its side in 6/16, 14/16 and
16/16 early stops respectively, including five of the seven PPO-only successes. The
actor sees cylinder orientation and spin but lacks direct measurements of block
orientation and spin. Next test those block observations and short placement practice
from actual post-intervention grasps. Keep the full transfer safety test and compare
upright placement separately from the original score.

The original local runs are under `runs/reactive_execution/carry-ppo/{fade0,fade12}/`.
Use `final.pt` with `carry_experiment.py` as above. The fresh checks use `--count 32
--seed 171403` with events `brake` and `early_diagonal`. For a new run after the unified
refit above, use

```sh
scripts=elbows_learn/scripts/so101_reactive_execution
base=runs/reactive_execution/carry-unified/refit
for fade in 0 12
do
    uv run python "$scripts/carry_ppo_train.py" "runs/reactive_execution/carry-ppo/refit-$fade" \
        --checkpoint "$base/unified.pt" --data "$base/data" --brake "$base/brake-demo.pt" --fade "$fade"
done
```

### Upright recovery after an early stop (2026-12-28)

**Finding.** Focused PPO improved placement after a set-down and regrasp. On 64 new
early straight rolls the initial policy had 24 complete successes and the larger
from-reset run had 41. The latter delivered all 64 blocks upright. Clean contact
remains the main limit on these rolls. Neither the added observations nor the reverse
curriculum showed a clear advantage over focused PPO from reset.

**Observation and score.** The optional 350-input unified actor adds the block's local
x and z axes in world coordinates and its three angular velocity components scaled by
0.1. A zero-initialized linear projection adds these nine features to the same six motor
outputs. Its weight falls smoothly with horizontal distance from the target, reaching
half at 8 cm. This choice focuses the new feedback on placement. Both the original
actor and the 54 new weights train. The original 341-input checkpoints still work.

Keep the existing delivery and success metrics. For `upright_delivery` require delivery
plus tilt ≤10° and angular speed ≤0.2 rad/s throughout the final 0.5 s.
`upright_success` additionally requires the original object goal and contact rules.
An unsafe release earns −2 at the first offending control tick. Otherwise pay once at
termination, with 0 for no delivery, 0.25 for a supported delivery that fails the
upright check, 1 for upright delivery alone and 2 for both goals. No imitation loss.

**Training.** [Recovery PPO](../../elbows_learn/scripts/so101_reactive_execution/carry_recovery_train.py)
starts with the pre-PPO unified checkpoint. All training launches are early, straight,
continuing rolls with the keep goal. Pair the same launches with opposite Gaussian
innovations. Each world uses its own current action distribution. Use the same
full-episode PPO settings as above except for actor LR 1e-7 and projection LR 5e-5.

The reverse curriculum gives the learner control at ticks 590, 510, 405, 270, 120
and 0 for four batches each. A frozen actor executes the prefix in live physics.
Exclude prefixes and any world with prior support failure from PPO. For the three
latest handoffs also require a previous release onto the table and a current airborne
grasp. The from-reset control uses tick 0 throughout. Both variants see the same
sampled launches per run size. They have equal simulation budgets and different
numbers of learner steps. All evaluations use only the final deterministic actor from reset.

| Early straight stops, seed 342761, 64 starts | Upright deliveries | Complete upright successes | Unsafe releases |
| --- | ---: | ---: | ---: |
| Initial unified actor | 47 | 24 | 14 |
| Reverse, 192 episodes | 60 | 38 | 1 |
| From reset, 192 episodes | 64 | 40 | 0 |
| Reverse, 384 episodes | 64 | 39 | 0 |
| From reset, 384 episodes | 64 | 41 | 0 |
| From reset without rotation inputs, 384 episodes | 63 | 41 | 0 |

The two sizes use different training and launch seeds. Do not infer a scaling effect
from their difference. Disabling the learned rotation projection at evaluation in the
two smaller runs produced 41 complete successes each. The larger from-reset actor kept
all cylinders on the table. In 20 failures its jaw touched the cylinder while the
table supported the block and the block was still touching something else. This
overlap lasted 2.5–32.5 ms in total per affected episode. The other three had
disallowed contact. The block never hit the cylinder. Keep the clearance rule intact.

**Scope.** Across the original 384 crossing episodes, the initial, smaller reverse
and smaller from-reset actors made 360, 359 and 364 safe deliveries by the original
definition. Just 10, 14 and 16 respectively finished upright. The nominal grasp often
carried the block at around 65° tilt before descent. On seed 171403 all three correctly
cancelled all 32 diversions after braking and none delivered upright after cancellation.
The continuing twins scored 18, 21 and 24 complete upright successes. All three still
missed all 32 early diagonal stops. The larger checkpoints received the 64-start test and
the 16-start braking suite, where all cancelled 16/16 and none delivered upright after
cancelling. A diagnostic elbow offset during pickup improved some ordinary placements
and disrupted the early save. It is absent from the policies. Next work on the initial
grasp and on clearing the jaw before contact. Keep reporting both types of carry.

**Reproduction.** The local runs are in `runs/reactive_execution/carry-recovery/`.
The paired video uses early start 4 from seed 81323 before training and after the
smaller reverse run. Use the commands below with a different output folder per run.
For the larger runs add `--count 16 --seed 431 --launch-seed 230300`. Add
`--from-reset` to train from tick zero and `--no-rotation` for the observation control.
The mixed PPO trainer also accepts a recovery checkpoint with `--upright --fade 0`.

```sh
scripts=elbows_learn/scripts/so101_reactive_execution
base=runs/reactive_execution/carry-unified/j550/unified.pt
out=runs/reactive_execution/carry-recovery/refit
uv run python "$scripts/carry_recovery_train.py" "$out" --checkpoint "$base"
uv run python "$scripts/carry_experiment.py" "$out/holdout" --checkpoint "$out/final.pt" --event early_stop --seed 342761 --count 64
```

### From state to learned perception

The intended fast actor is a **visual System 0** in SuperSONIC's terminology for the control layer.
Its camera input makes the paper's System 1 view synthesis, calibration and timing experiments
relevant here. The [transfer plan](sim-to-real.md#what-to-vary-for-a-visual-system-0) keeps
these experiments separate from actuator randomization.

1. **Now.** Establish an exact-state reference, then measure the effect of delayed and noisy object pose,
   velocity and size estimates. Keep the scene encoder separate from motion, goal and proprioception inputs.
2. **Later.** Replace the object-state encoder with a temporal vision encoder. Distill the state policy into a
   student using simulated camera sequences. Test auxiliary prediction of object state and future motion.
3. **End to end.** Fine-tune perception and control jointly with RL. Compare with a separate tracker feeding
   the state policy under matched latency and occlusion, then evaluate transfer to hardware.

The [research overview](overview.md) records the current benchmark and its planned changes.
[Adaptive control](system-1-adaptive-control.md) explores learning from contact during a maneuver.
[Earlier research](reactive-control.md) covers prior work, prototypes and rig timing.

## Research directions under consideration

| Direction | Question |
| --- | --- |
| Language-free visuomotor policy | How much can a small recurrent actor learn from motion, proprioception and a standing objective? When does it need a nonverbal goal from System 2? |
| Direct-action video model or LatentWAM | Does training on the visual consequences of actions improve split-second control? A Fast-WAM-style policy can emit actions directly. RealtimeWAM contributes inference optimizations. Our LatentWAM variant would also learn a reusable transition model for training. |
| Asynchronous latent plan and inverse model | Can a fast action head read a compact visual future alongside fresh observations while the next plan is being generated? [Latent video-action project](latent-video-action.md) |
| Object-relative contact selection | Can predicting a reachable contact location and time, then learning how to execute it, improve interception or bracing? [Full-arm control notes](reactive-control.md) |

**Questions across architectures.** How should human demonstrations, optional robot teleop and RL contribute to learning the repertoire? Can SuperMimic-style policy training through short imagined rollouts reduce training cost? Does adapting to recent contact outcomes help within a maneuver? Does a learned router buy more reaction time than an always-running fast actor? These are open choices. [Adaptive control experiment](system-1-adaptive-control.md)

## Human demonstrations, robot teleop and RL

**Nick’s hypothesis:** a human demonstration shows one viable way to do something. RL can discover a better way for this particular robot. The bet on people using their own hands is strongest for highly dynamic actions. A person trying to save a tipping object can reveal when to start moving, where to meet it and how to yield after contact. The SO-101 might achieve a better outcome by getting ahead of it and bracing it against the table. Judge “better” by whether the bottle stays upright and the mug reaches its destination in time.

Keep the lead-up, accidental contact, save and return to the original task in the same human demonstration. Include harmless wobbles, misses and clean pickups. Expected catches can teach interception mechanics. The whole two-object episode also shows when another object deserves attention.

Use supervised learning on robot video, state and executed commands to ground the inverse model. Existing robot teleoperation datasets are an option where their timing and action conventions fit; SO-101 demonstrations or simulated SO-101 trajectories can supply arm-specific labels. Use human hand and object motion as visual supervision or to seed exploration. In simulation, branch from the same bump and let RL score the consequences of continuing, withdrawing or making contact. Compare supervised imitation alone, RL from scratch, and demonstration-initialized RL with matched interaction budgets for the RL variants. With the same robot data, compare initialization with and without human demonstrations to isolate their contribution.

### Data and papers to investigate

- **EgoScale** pretrained on 20,854 hours of action-labeled egocentric human video, then used aligned human–robot play to transfer the representation. Its shared wrist-motion representation and embodiment-specific hand adapters are worth examining for a gripper. The reported evaluations include shirt rolling and card sorting. Transfer to fast catches is our hypothesis. Access to the full pretraining corpus remains unverified. [EgoScale project and paper](https://research.nvidia.com/labs/gear/egoscale/)
- **H²TC** contains 15,000 human throw-and-catch recordings across 52 objects. It labels first touch and stable catch separately. Start here for human approach timing and what happens after contact. [Project and download](https://h2tc-roboticsx.github.io/) · [Annotation guide](https://h2tc-roboticsx.github.io/dataset/)
- **DexHOI** includes high-speed human toss-and-catch sequences with balls of different sizes and weights. Investigate contact dynamics across those conditions. Download access remains unverified. [DexHOI paper](https://arxiv.org/abs/2611.39826)
- **RoboCOIN Catch the Ball** provides 98 Cobot Magic episodes at 50 Hz with three camera views, joint state and action commands for intercepting a ball rolling down a slope. It could support a first latent-readout comparison on that gripper before fitting the SO-101 action head. [Dataset and schema](https://huggingface.co/datasets/RoboCOIN/Cobot_Magic_catch_the_ball)

## GPT6.2 Astra’s recommendation

My first research bet would be a lightweight video-action policy that learns which object needs the arm’s next action. The revealing moment is just after the reach bumps the bottle. The task still specifies the mug, yet delaying contact with the bottle by one more tick could make the fall irreversible. I would test whether training the actor to predict the visible consequences of its own actions helps it recognize that moment. The deployed actor goes directly from fresh observations to full-arm commands. Compare the same actor with and without the predictive training objective before investing in a router or online adaptation.

Use whole human-hand demonstrations to find examples of that judgment, including harmless wobbles people let settle. In simulation, branch from the same bump and observe the consequences of continuing the reach, withdrawing or steadying the bottle. On held-out bumps, count success when the bottle stays upright and the mug reaches its destination within the deadline. Report harmless wobbles and impending falls separately. This exposes both a timid policy that abandons every pickup and an oblivious one that completes the reach as the bottle falls.

## One policy or two inference speeds?

A single model could interpret the goal, choose a strategy, control the arm and react to a mistake as it unfolds. A potentially more feasible starting point is to give System 2 time to reason about the task while an always-running System 1 controls the arm and gripper from fresh observations. The two paths could eventually share representations and train together inside one model.

A learned router is another possibility. On each fresh observation, a cheap routing decision could select a fast motor head when the bottle's motion demands an immediate response. The fast head would learn how to stabilize or catch from outcomes and demonstrations. Give both paths access to the current task intent so the model can finish the pickup once the bottle settles. The router itself must see the scene soon enough to matter, including while a slower inference is underway.

Compare the unified policy, the always-running motor policy with slower goal updates, and the routed model on the same pickups. Vary how early the tip becomes visible and include harmless motion. Score whether the bottle remains upright **and** the mug reaches its destination, alongside clean pickup success and time from the first observable tip to measured arm response. Include routing overhead and unnecessary diversions. This tests whether choosing an inference speed buys enough time to change the outcome.

## What the policy should learn

Aim for a repertoire that emerges from task outcomes. Train across starting arm velocities, object dynamics, disturbances and goals. For example, the same rolling cylinder should elicit different behavior for “retain it on the table” and “let it roll into the tray.” Reward retained objects and completed tasks. Dense rewards for moving toward the object at every tick can penalize a useful move past it. A policy that succeeds through one universal maneuver may be an excellent controller, but that benchmark tells us little about repertoire learning.

A small recurrent RL actor is the starting hypothesis. Its inputs can be tracked object pose and velocity, arm proprioception, previous applied commands, observation timestamps and task intent. Raw video is optional. Prediction of object state can run separately. Compare a single recurrent actor with one whose slower internal representation carries a developing maneuver while its fast head updates actions from fresh observations. Learn both from the outcome. The tradeoff is commitment across several ticks versus persistence with a strategy after its premise has changed.

Training can afford privileged critics, randomized simulation, long rollouts and model-based teachers while the deployed actor emits one command every 33.3 ms. Human-hand demonstrations could expose valuable choices of approach side, contact region and timing. Evaluate them as an exploration prior and hold out situations where the demonstrated strategy fails. Their value is whether the robot learns transferable behavior with less experience. SuperMimic offers a compute-efficient example of learning dynamic motion through short rollouts of a differentiable model. A tracking result with a supplied reference leaves strategy discovery and the fidelity of object impacts open. [SuperMimic](https://arxiv.org/abs/2610.28480)

## Could a latent video-action policy itself be System 1?

Suppose a model learns the dynamics of successful trajectories from video and learns to turn those representations into actions. If a WAM with an action head and a video-action model can both update the arm command from fresh sensory evidence every 33 ms, either could serve as System 1 directly. There are two different compute savings here. A model can predict future latent states and skip decoding them into pixels. It can also train with future prediction and skip the explicit trajectory rollout altogether during execution. Fast-WAM demonstrates the second path. The open question for us is whether that direct policy can use the next observation soon enough to change the ongoing maneuver. [Fast-WAM](https://arxiv.org/abs/2603.16666)

**Does System 1 need language conditioning at all?** The intuition is the experience of seeing a bus bearing down and jumping aside. The motion itself supplies enough evidence to act before putting the danger into words. For the arm, a toppling object could similarly evoke a learned full-arm response from vision or tracked motion and proprioception alone. This raises a resource question: how much capacity and per-tick compute does a VLM spend on language that a motor policy could use for perception and control? Measure the cost on the deployed path. A language encoder run once per instruction has a different latency cost from a backbone run on every frame.

One hypothesis is that the actor needs a standing objective learned during training and sensory input alone at execution. Another is that it benefits from a compact nonverbal goal supplied occasionally by System 2. The distinction matters when the same cylinder should sometimes be stopped and sometimes allowed to roll into a tray. Compare those two actors with a language-conditioned baseline on matched scenes and hardware. Score both the immediate response and whether it served the intended task. Language can still help supervise training in any of these designs.

## Competing architectures for learning stabilization

Start with a standing objective: stabilize an object using the whole arm and gripper. During rolling trials the object must come to rest inside a target zone. During toppling trials it must settle upright. Include undisturbed objects and score whether they remain stable. Judge success after the arm releases contact where the task calls for a self-supporting object. The policy chooses how and where to make contact. The first comparison uses a fixed objective per task and no language encoder.

| Candidate | Training signal | Execution on each fresh observation |
| --- | --- | --- |
| Recurrent visuomotor RL baseline | Train a compact visual encoder, recurrent state and actor on stabilization return. | Update state from the latest frame, proprioception and previous applied command. Issue a full-arm and gripper command. |
| Lightweight video-action model | Add a training head to the baseline that predicts future visual features from the observation history and the executed action sequence. Share the encoder with the actor. This tests whether learning the visible consequences of action improves control. | Encode the new frame once, update the recurrent state and run the action head. The future-feature head is training-only. |
| **LatentWAM** (proposed variant) | Learn an action-conditioned transition in a compact world state. From the current state, roll it forward under recorded actions for several steps and match encoded future observations. Train the actor on stabilization return and test imagined rollouts as extra training data against real simulator outcomes. Branch simulation from identical states under different actions to check that the model learns the effect of contact. | Correct the latent state from fresh vision and proprioception. The actor maps it directly to the next command. No video generation, pixel decoding or explicit future-trajectory rollout runs at inference. |

The distinction is an experimental choice. Both candidates can have the same inference graph. The video-action variant gets auxiliary visual prediction during training. LatentWAM learns a transition that can be applied repeatedly under alternative actions and used to train the policy. Compare the transition objective alone first, then add imagined rollouts so their contribution is identifiable. UVA shows that joint video-action training can support action inference with separate decoders. Fast-WAM shows that future prediction can be omitted at deployment. [Unified Video Action Model](https://arxiv.org/abs/2503.00200) · [Fast-WAM](https://arxiv.org/abs/2603.16666)

Hold the camera inputs, proprioception, actor capacity, simulation interactions and command limits fixed. Report training compute separately. Sweep object speed and disturbance onset during an ongoing reach. Measure retained stabilization versus time remaining to act, clean-trial performance, and p95 fresh-frame-to-applied-command age at 30 Hz. Use a privileged-state actor to estimate the gap attributable to perception. After stabilization, give each model the same additional data and a nonverbal goal for a second task, such as directing the cylinder into a tray. Measure examples to matched success and retest stabilization. That tests whether the learned representation carries over to an outcome that sometimes requires letting the object move.

## Asynchronous inference for the video-action model

The [latent video-action project](latent-video-action.md) develops the SO-101 inverse dynamics comparison and the compact-plan architecture.

Let the video predictor generate a short latent plan in the background. On each 30 Hz tick the action head reads the latest available plan, a fresh observation and measured arm state, and issues the next full-arm command. It can respond to a tipping bottle while the predictor is still computing a new future. Timestamp each plan from the observation that produced it so the head can identify the portion still ahead at execution time. Train with the range of plan ages the controller will actually encounter.

An independent question is whether to feed the previous plan back into the predictor when generating its successor. Compare fresh prediction from the current scene and task intent with two alternatives: supply the whole previous plan, or supply only its time-aligned, unexecuted portion. The whole plan may preserve context about how the robot reached this point. The remaining portion may give enough continuity at lower cost. Test both smooth execution on undisturbed trials and the ability to abandon an obsolete reach after a bump.

## Papers to investigate

### 1. CADRE — which catch lets the original task continue?

CADRE studies an object slipping from a dexterous hand while it is still within grasping range. Its RL policy uses learned features describing where the hand contacts the object. Demonstrations of useful grasps help define the recovery reward. A screwdriver illustrates why contact matters: arresting its fall and ending with a grasp suitable for turning it are distinct outcomes. Watch the full-speed hardware video and compare it with the simulation ablations that remove the contact features or the recovery reward. [CADRE project, videos and ablations](https://cadrecatching.github.io/)

**Question for us:** What tells the system *which* object needs saving and *when*? Trace how the recovery episode begins and what information reaches the policy at that point. In the mug example, the bottle starts outside the gripper and was never the target. Could human demonstrations teach that change in priority as well as the contact that stabilizes it? [CADRE paper](https://arxiv.org/abs/2510.14768)

### 2. Fast-WAM and RealtimeWAM — what does each contribute?

**Fast-WAM** co-trains video prediction and action prediction, then generates actions without predicting a future video at deployment. In the authors’ ablations, removing video training hurt manipulation performance more than omitting future generation at inference. Read those comparisons with one question in mind: would the same training signal help a much smaller actor distinguish a bottle that will settle from one that will fall if the reach continues? [Fast-WAM paper](https://arxiv.org/abs/2603.16666)

**RealtimeWAM** accelerates existing models, including Fast-WAM and OpenWAM, without retraining. It overlaps observation processing with prediction and reuses computation for visually stable regions. On the Franka rolling-can-to-bowl task, accelerated Fast-WAM completed 23 of 50 trials, up from 5 of 50. Mean inference time fell from about 212 ms to 24 ms. The robot executed actions at 20 Hz. Check Table 4 alongside Appendix A’s task definition: intercepting the can and placing it in the bowl were both part of the assigned task. [RealtimeWAM, hardware results and protocol](https://arxiv.org/html/2610.10079v1#S4.SS5)

**Question for us:** How late could the can change course and the arm still respond? The reported scores measure completion on a particular setup. Human-like dexterity sets a much higher bar: recognizing an unexpected threat to a second object, choosing whether it warrants action, making effective contact and finishing the original task across unfamiliar scenes. The rolling-can result makes accelerated Fast-WAM a relevant comparison and leaves that larger capability open.
