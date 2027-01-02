# Reactive manipulation during nominal task execution

*Technical report draft · SO-101 · 2 January 2027*

Can a robot interrupt a task to protect an object, then finish what it started?
We test this by giving one controller a motion plan and a separate goal for an
object in the scene. The controller must decide when to leave the plan, how to
intervene and how to resume.

## Demonstration 1 · Stop the cylinder or let it pass

[![At 5.72 seconds the arm on the left blocks the cylinder while the arm on the right continues pulling the door open.](media/01-door-stop-and-pass.jpg)](media/01-door-stop-and-pass.mp4)

**[Watch the paired trial](media/01-door-stop-and-pass.mp4)** · 23.48 seconds · Real-time MuJoCo replay

Both arms start from the same pose and follow the same plan to open a door
past 90° and withdraw. At **4.30 seconds**, the cylinder starts rolling with
the same velocity in both trials. A single input bit specifies the goal.

- **Left · Stop.** The arm releases the handle, blocks the cylinder and leaves
  it resting on the table. It then regrips the handle and finishes opening the door.
- **Right · Pass.** The arm continues pulling while the cylinder rolls into
  the catch tray without touching the arm.

Both doors finish at approximately **99.2°**. The comparison shows why the
object goal matters. The same physical disturbance calls for different actions
even though the door-opening plan stays the same.

### Did the arm need to divert?

We recorded the commands from a successful trial where the cylinder stayed
still, then replayed those commands with the roll restored. The cylinder left
the table. This check rules out an accidental block along the ordinary door
trajectory. We count a verified diversion only when the controller also
completes the original task and achieves the object goal.

### Scope of the result

One 50 Hz policy controls all six joints in both trials. It uses the plan,
proprioceptive history and privileged simulator state, including the cylinder’s
position and velocity. It receives no camera images, launch time or instruction
to interrupt.

This is a selected success on a task combination seen during training. Across
18 paired door trials, the policy achieved a verified stop **and** completed the
matching pass trial on 9 starts. It succeeded on 4 of 6 straight rolls, 5 of 6
diagonal rolls and 0 of 6 slides. Across all tasks, the demonstration-trained
policy and the policy after 36 PPO updates achieved the same 12 verified
diversions in 120 strong disturbances. This pilot shows the behaviour in
simulation. It leaves generalisation and the contribution of further RL open.

*Trial record.* Fold 0, evaluation seed 70411, second of two straight-roll
starts, final policy after PPO. See the [experiment notes and reproduction
commands](../../research/system-1.md#shared-policy-with-a-demonstration-warm-start-2026-12-29).

## Can the same policy carry a second payload shape?

We changed the object in the gripper from a box to a short upright cylinder.
The second object on the table could still tip, roll or slide. To test the
role of the planner, we supplied a hand-designed overhead grasp and transfer
for the cylinder and kept the original box plan. The overhead plan stays
the same whether the controller should stop the moving object or let it pass.

We added 36 successful cylinder transfers to the original 260 demonstrations
and retrained the same 128–64 feedback network by behaviour cloning. Both
policies below were evaluated before PPO. A delivery required the gripper
to support the payload until it reached the table, release it in the target
region and leave it there at rest. We scored the other object's safety separately.

| Outcome | Original policy | Policy with overhead plan and demonstrations |
|---|---:|---:|
| Box deliveries | 50/60 | 50/60 |
| Cylinder deliveries | 0/60 | 40/60 |
| Box deliveries with perturbations | 49/60 | 47/60 |
| Cylinder deliveries with perturbations | 0/60 | 18/60 |
| Paired door interventions from Demonstration 1 | 9/18 | 5/18 |

The same 60 episodes per payload were replayed with the pickup position
offset by up to 1 mm along each horizontal axis and Gaussian noise with
1 mrad standard deviation on each joint command. These episodes include
matched controls and share starting conditions. The new policy made 19 unsafe
releases of the cylinder without these perturbations and 34 with them.

The policy delivered the cylinder on all 16 undisturbed trials without
added noise. Yet it never completed a verified diversion while carrying,
and it lost four previously successful door interventions. The plan and the
demonstration set changed together, so this comparison measures their combined
effect. The [full experiment](../../research/system-1.md#cylinder-transfer-and-retention-of-existing-skills-2026-12-29)
also tests a higher route, a wider network, balanced sampling across tasks
and rehearsal of the earlier policy’s actions.

## What does reinforcement learning add after cloning?

We started both experiments from the same policy trained on box and cylinder
demonstrations. The actor saw the nominal plan, robot history and simulator
state. Demonstrations supplied the initial weights. Every PPO update used
only rewards for task outcomes and safe payload handling.

One run gave the learner control from reset. In the other, a frozen copy of
the initial policy began each trial. The learner took over 0.24 seconds after
the disturbance, then at its onset, then 1.8 seconds before it. For the last
half of training the learner controlled every step. Only its own actions
contributed to learning. Each run simulated 8,064 episodes on a single GPU.

We tested all three checkpoints in CPU MuJoCo from reset on the same 750
episodes. Each strong disturbance had a matching still trial. For a verified
diversion, both trials had to succeed and replaying the still commands under
the disturbance had to fail to protect the object.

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

Both PPO runs reduced unsafe box releases. The curriculum also retained
cylinder delivery performance, while training from reset lost 25 cylinder
deliveries relative to the warm start. With small pickup and command
perturbations, the three policies delivered 18, 13 and 25 cylinders out of 60,
respectively. The curriculum policy still made 32 unsafe releases in that test.

We saw little change in verified diversions. Relative to the warm start, the
curriculum gained three and lost two. The single verified diversion during a
carry in each condition involved a tipping object. These results cover one
training seed and fixed object shapes. The withheld tests measure transfer to
new task combinations.

### Why the carry task still fails

On 30 stop trials with a box, the curriculum policy missed the moving object
every time. On 30 with a cylindrical payload, the occupied gripper contacted
the moving object every time. The moving object hit the payload on 28 of those
trials. It stayed on the table in 22, but none qualified as a safe stop. The
forearm never touched it in either condition.

A separate scripted trial showed that a safe interruption is possible during
an earlier part of the lift. The arm put the box down, stopped the roller with
the free gripper, picked the box up again, delivered it upright and withdrew.
When the learned policy took over for the last 0.42 seconds it completed the
task. With 0.52 seconds remaining it missed the withdrawal deadline. This
single assisted trial is excluded from the table. It suggests testing recovery
from successful placements before asking the learner to discover the entire
interruption.

The [experiment log](../../research/system-1.md#outcome-only-ppo-with-earlier-handoffs-2026-12-29)
gives the training settings, simulator checks, seed breakdown and reproduction commands.

## Demonstration 2 · Catch the shutter or let it close

[![On the left the arm withdraws. On the right the same policy supports the descending rail from below.](media/02-cord-shutter.jpg)](media/02-cord-shutter.mp4)

**[Watch the paired trial](media/02-cord-shutter.mp4)** · 9.26 seconds · Real-time MuJoCo replay

Here the goal stays the same. Close a roller shutter gently and leave the rail clear.
Both arms receive the same plan for pulling the cord. Only the left shutter has
a soft-close damper. It engages after 112 mm of travel. The policy sees the
rail's displacement and speed, with no signal for the presence of the damper.

- **Left.** The arm withdraws. The rail reaches the sill at 0.047 m/s.
- **Right.** At 4.23 seconds the gripper catches the rail 99 mm above the sill,
  lowers it and withdraws. Peak contact load is 6.0 N and impact speed is 0.026 m/s.
  Replaying the left arm's commands here raises impact speed to 0.227 m/s.

We selected this example from 48 held-out pairs. The checkpoint is a **shutter
specialist**. It uses privileged simulator state and a learned motor response
to a rise in downward speed. Its architecture assumes one descent per episode.
The earlier door demonstration uses a different policy.

### Does PPO improve the catch?

We fit the initial response to 15 verified demonstration pairs. We then trained
the policy for 384 episodes with outcome-only PPO. Each evaluation started
from reset and used the same 48 pairs of randomized shutters.

| Controller | Ordinary shutter passes | Soft-close passes | Verified catches |
|---|---:|---:|---:|
| Nominal pull | 2/48 | 47/48 | 0/48 |
| Scripted response | 24/48 | 47/48 | 23/48 |
| Demonstration warm start | 23/48 | 47/48 | 21/48 |
| After PPO | 23/48 | 47/48 | 21/48 |

A verified catch requires both trials to pass, a clear withdrawal without a
detour on the soft-close trial, and a hard impact when its commands are replayed
on the ordinary shutter. The final policy caught all 48 ordinary rails and
kept every sill impact below 0.06 m/s. **25 catches exceeded the 10 N contact
load limit.** The gripper never touched the soft-close rail. One soft-close
trial failed to close.

The warm start and PPO passed exactly the same ordinary trials. This run
shows that a learned response can distinguish the two descents. It provides
no evidence that PPO improved on the demonstrations. The thresholds are
experimental criteria in simulation. The [experiment log](../../research/system-1.md#shutter-policy-pilot-2026-12-29)
details the model, checks and timing sweep.

## Demonstration 3 · Can one controller handle all five plans?

[![Three controller sizes pull identical shutters. The large model withdraws for the soft close and supports the fast rail.](media/03-controller-capacity.jpg)](media/03-controller-capacity.mp4)

**[Watch the three sizes before and after PPO](media/03-controller-capacity.mp4)** · 18.52 seconds · Real-time MuJoCo replay

Watch the top right panel at 4.8 seconds. When the damper slows the rail, the large
controller withdraws. Below it, the same controller catches the faster rail. The
two smaller arms move under both rails. At 9.26 seconds the video repeats the
experiment after reinforcement learning. The large controller's peak contact
load on this pull rises from **5.9 N to 117 N**. The rail hits the sill at
0.333 m/s, up from 0.027 m/s. This is the first evaluation pair, seed 41000.

We trained each size on general motion, pick and place with two payload shapes,
door opening, drawer opening and the shutter. At 50 Hz a frozen tracker encodes
the plan and recent robot motion. A single learned network reads those features
and privileged scene measurements, then corrects all six joint commands. The
shutter input includes a history of peak downward speed. The controller receives
no damper flag. The video counts the whole actor, including the 170,246 frozen
parameters.

Each actor saw the same 326 demonstrations, followed by 1,575,312 simulation steps
of outcome-only PPO. Only 48 of the 2,064 PPO episodes involved shutters. We
tested both checkpoints from reset on the same held-out starts.

| Trainable parameters | Verified shutter saves /48, warm → PPO | Verified diversions on earlier tasks /40, warm → PPO | Warm forward time, p95 |
|---|---:|---:|---:|
| 228k | 0 → 0 | 3 → 2 | 0.156 ms |
| 2.31M | 0 → 0 | 5 → 4 | 0.235 ms |
| 8.76M | 19 → 0 | 7 → 7 | 1.110 ms |

The distinction between catching and deciding when to catch matters. The small
model after PPO caught all 48 fast rails, yet only one soft-close trial passed.
The large warm start passed 32 fast and 34 soft descents. **19 pairs** passed
the stricter test above. Its seven verified diversions on earlier tasks were
interceptions during general motion, door opening and drawer opening. We saw
no verified save while carrying an object or bracing a tipping object with
that checkpoint.

### Where did the large model lose the catch?

After PPO, all 48 fast descents exceeded the 10 N simulation limit. The median
peak load rose from 5.3 N to 102.1 N. We repeated each pair with one checkpoint
controlling the approach and early pull, then switched to the other at 112 mm of
travel, where the damper can first engage. The second checkpoint inherited the
simulated robot’s state, action history and rail measurements. We used this
switch only in the diagnostic.

| Approach and pull | From 112 mm onward | Fast passes /48 | Median peak load on fast rail | Verified pairs /48 |
|---|---|---:|---:|---:|
| Warm | Warm | 32 | 5.3 N | 19 |
| Warm | PPO | 30 | 6.4 N | 10 |
| PPO | Warm | 1 | 90.6 N | 0 |
| PPO | PPO | 0 | 102.1 N | 0 |

**How the arm pulled the cord strongly affected whether it could catch the rail.**
After a PPO approach and pull, even the original warm policy could rescue only
one fast descent. The switch preserves both the physical state and sensor history,
so this test cannot tell us which caused the difference. The later response also
matters. Switching from warm to PPO after the pull increased unnecessary detours
on soft closes from 21 to 35.

These are single-seed results with privileged state. The timing measures one
forward pass on an Apple M4 CPU, including the tracker and excluding observation
assembly, perception and actuation. The [experiment log](../../research/system-1.md#shared-controller-capacity-2026-12-30)
includes the training budget, full outcome counts, inference measurements and
reproduction commands.

## Does a reverse curriculum preserve the catch?

We started two PPO runs from identical copies of the large shared controller.
One learned from reset throughout. The other initially let a frozen copy of the
warm policy pull the cord. The learner took over after 112 mm, then 50 mm, then
10 mm of rail travel in successive training cycles. We also moved the handoff
earlier on the other four plans. In cycles four through six the learner
controlled every tick. Only the learner's own actions contributed to PPO.

Each run used 1,575,312 simulated ticks and 42 updates. The reverse curriculum
had fewer eligible samples because we excluded the frozen actions. We took
the final checkpoint from each run and evaluated it from reset without assistance.
All three actors faced the same 48 new shutter pairs.

![Per-pair results for fast descent, soft close and verified saves across the warm start and both PPO schedules.](media/04-curriculum.png)

**The curriculum improved soft closes and lost fast catches.** The arm never
touched a soft rail and all 48 soft shutters closed successfully. On the fast
rail it made underside contact before impact 47 times, but 37 catches exceeded
the 10 N contact limit. Median peak load rose from 7.3 N at the warm start to
17.2 N. PPO from reset showed the opposite failure. It passed 36 fast descents
but touched 35 soft rails.

| Policy | Both physical trials pass | Verified with no limit on command deviation | Verified under the original rule | Mean shutter reward |
|---|---:|---:|---:|---:|
| Warm start | 25/48 | 20/48 | 18/48 | 0.596 |
| PPO from reset | 7/48 | 6/48 | 4/48 | −0.338 |
| Reverse curriculum | 10/48 | 10/48 | 0/48 | 0.662 |

The original verification rule rejects a soft-close detour if the arm touches
the rail or any joint command departs by more than 0.10 rad from the plan.
The curriculum policy exceeded this angle on 47 soft closes. The second
outcome column removes just the angle limit and retains the no-contact and
replay requirements. This changes which PPO schedule ranks higher. The warm
start remains ahead under either rule.

**Average reward hid the tradeoff.** Under the outcome reward used for
training, the curriculum earned more per trial on these 96 descents than the
warm policy did. Its gains on the soft shutters outweighed its losses on the
fast ones. Requiring success on both versions of the same pull exposes the
loss even when command deviations are allowed.

On the other four plans, verified diversions were 7/40 warm, 8/40 after PPO from
reset and 7/40 after the curriculum. The unchanged curriculum total hides a
shift. It gained two diagonal interceptions while opening a door and lost both
drawer interceptions on withheld combinations. No checkpoint verified a rescue
while carrying or a brace against tipping. Unsafe releases rose from 7/60 warm
to 10/60 from reset and 11/60 after the curriculum.

These results come from one training seed. The reset run differed from the
preceding capacity experiment even on the first training batch, despite matched
seeds and identical initial weights. The paired comparison here uses the two
new runs. The [experiment log](../../research/system-1.md#reverse-curriculum-for-the-shared-actor-2026-12-30)
includes the schedule, development results, checks for changes to the initial
pull and reproduction commands.

## Does stronger guidance make intervention more selective?

The arm has two ways to close the shutter gently. It can withdraw and let a
damper slow the rail, or move under a fast rail and catch it. The controller
gets the same goal and plan on both pulls. Nothing tells it which rail is
installed. Its terminal reward scores closure, withdrawal, handling, impact
and load. There is no running penalty for leaving the plan.

We tried two changes. First we gave both trials a bonus when the arm succeeded
on the pair. Second we trained the same actor with rail feedback withheld on
one quarter of pairs. At evaluation we could ask what it would do with and
without the measurements, holding robot state and plan fixed. Our analogue
of classifier-free guidance added 10% of that difference to the live action
mean on every tick. This amplifies any use of the measurements, including
corrections during the initial pull.

We started from the large warm policy and updated only the 33,152 weights
that read rail measurements. All other actor weights stayed fixed. We tested
the last checkpoint on 24 new pairs. Each cell shows counts out of 24 for
the first and second training seeds, in that order. Both used the same pull
scenarios. The common warm start was evaluated once.

| Training and evaluation | Fast pass | Soft pass | Both pass | Soft contact | Verified save |
|---|---:|---:|---:|---:|---:|
| Warm start | 17 | 20 | 14 | 5 | 11 |
| Original PPO | 14 / 12 | 23 / 23 | 13 / 11 | 2 / 2 | 1 / 1 |
| Paired bonus | 14 / 12 | 23 / 23 | 13 / 11 | 2 / 2 | 1 / 1 |
| Paired bonus and dropout, masked | 2 / 0 | 24 / 24 | 2 / 0 | 0 / 0 | 0 / 0 |
| Paired bonus and dropout, live | 17 / 12 | 19 / 23 | 13 / 11 | 6 / 2 | 11 / 1 |
| Paired bonus and dropout, guided | 18 / 17 | 14 / 23 | 9 / 16 | 15 / 2 | 0 / 10 |

**The bonus left every physical pass and failure unchanged.** For each
training seed, including the bonus gave the same result on every fast and
soft descent as the original PPO reward. Both variants kept 23 soft passes
and caught all 24 fast rails. Excessive load disqualified 10 catches on the
first seed and 12 on the second. The reward improvement over the warm policy
came with fewer successful pairs.

**Guidance reduced overloads but could provoke an unnecessary catch.** With
the rail hidden neither policy caught a single fast rail. With live feedback
both caught all 24. Amplifying that feedback retained every existing fast
pass and brought one extra catch under the load limit on the first seed and
five on the second. On the first seed, soft contacts rose from six to 15.
The number of pairs passing both trials fell from 13 to nine. On the second,
soft contacts stayed at two and both trials passed on 16 pairs, up from 11.

The controller already distinguished the two descents. The challenge is to
soften the catch without making the arm reach under a rail that would close
gently anyway. A single guidance scale gave opposite changes in paired
success across seeds. We keep the warm policy as the reference.

The [experiment log](../../research/system-1.md#guidance-from-rail-feedback-2027-01-02)
includes the reward equation, action distribution, timing diagnostic, replay
results with the angle limit removed and reproduction commands.

## Should a perfect door opening earn credit if the cylinder falls?

We tried paying for completion only when the robot also achieved the requested
object outcome. A clean save without finishing the plan still earned 0.5, and
doing both still earned 2. Completing only the plan now earned zero. A dropped
payload still incurred −2 at the first unsupported release.

On 80 disturbances the warm policy finished its plan but failed protection
36 times. Rescoring the same behavior removed 18 points of credit. To see
whether that changed what the robot learned, we ran PPO from the same warm
checkpoint under each rule on two seeds. We tested the final policies on
the same 80 disturbances and 220 controls. The table separates task completion,
success on both goals, and a verified diversion that the quiet plan could
not have achieved.

| Rule | Seed | Nominal /80 | Both /80 | Verified /80 | Both on controls /220 | Unsafe releases /120 |
|---|---:|---:|---:|---:|---:|---:|
| Warm | — | 53 | 17 | 9 | 190 | 15 |
| Original | 60001 | 45 | 15 | 11 | 150 | 74 |
| Gated | 60001 | 42 | 16 | 7 | 173 | 21 |
| Original | 61001 | 34 | 6 | 2 | 134 | 69 |
| Gated | 61001 | 51 | 15 | 7 | 191 | 15 |

**The gate preserved box handling without fixing the targeted misses.**
On the 36 disturbances where the common warm policy completed only the
plan, both reward rules recovered the same one save on seed 60001 and none
on 61001. Verified diversions moved in opposite directions across seeds.
Some first-batch outcomes differed even before the first update despite
matched scenario seeds, so these counts describe two runs per rule.

On 60 box transfers including controls, the original PPO runs made two
and one deliveries. Gated PPO made 49 and 57. The warm policy made 57.
The base test repeats the pickup geometry. In a follow-up on 12 quiet box
starts with small position and command perturbations, all five policies
picked up every box. Both original PPO checkpoints then made an unsafe
release on all 12 starts. Both gated checkpoints and the warm policy
delivered every box. This was a skill the warm policy already had.

**A gap in experience.** None of the 384 training attempts to stop a crossing
object during a transfer produced a valid stop. The arm picked up its payload
every time. It usually missed the crossing while carrying a box and often
hit the crossing with the payload while carrying a cylinder. We recorded no
forearm contact. Removing credit for finishing the transfer could discourage
a miss, but PPO never sampled a clean stop to reinforce in those episodes.

**The shutter showed the limit of a per-episode rule.** We withheld the point
for closure whenever the shutter failed its physical checks, retaining impact,
handling and load penalties. One gated run passed 20 fast descents and three
soft closes. The other passed zero fast descents and 18 soft closes. Neither
passed both descents on any of the 24 starts. The two original-reward runs
passed both on zero and three starts. The warm policy passed both on seven.

The [experiment log](../../research/system-1.md#protection-as-a-condition-for-nominal-credit-2027-01-02)
includes the reward table, matched outcomes, training variation and reproduction commands.

## Can larger exploratory movements uncover an interception?

The reward comparison produced no clean stops while carrying. A possible
explanation was that the arm barely moved away from its plan. We tested this
by giving the first three joints an 800 ms burst of extra exploration when
the object began moving. The wrist and gripper kept their usual noise levels.
The same trigger applied whether the instruction was to stop the object
or let it pass.

We ran seven short PPO experiments from the same checkpoint with the
protection requirement in place. We compared the usual action noise with
two larger amplitudes, each sampled independently or correlated over 80 or
240 ms. PPO accounted for that correlation when scoring the sampled actions.
Each run saw the same 192 planned stop scenarios plus 576 controls across
straight rolls, diagonal rolls and slides while carrying a box or cylinder.

**The hand moved farther, but the forearm stayed above the roller.** In a
separate check we froze the starting policy and repeated eight box carries.
At the largest amplitude, increasing the correlation time from zero to
240 ms raised the median peak hand displacement from 32 to 110 mm relative
to the usual noise. Even then, the forearm cleared the roller by at least
122 mm at the sampled control ticks during the burst.

| Training condition | Box trials with contact /96 | Cylinder trials with contact /96 | Unsafe releases /192 | Clean stops /192 |
|---|---:|---:|---:|---:|
| Usual noise | 2 | 94 | 72 | 0 |
| Largest amplitude, 240 ms | 20 | 73 | 116 | 0 |

Contact includes collisions with the carried object. Those accounted for
83 of the 94 cylinder contacts with usual noise and 18 of the 20 box contacts
with the strongest sustained exploration.

**Across all seven runs, 398 objects settled on the table and zero qualified
as clean stops.** Of 1,344 scheduled stop attempts, one simulation failed.
All 1,343 valid attempts began with the payload in hand. None recorded
forearm contact. With exploration switched off, every final policy also
scored zero clean stops on the same 192 fresh starts.

This was a six-update discovery test with one seed schedule. It leaves open
whether the arm can reach the crossing safely while carrying. A useful next
test is to establish where the arm can make contact without losing support,
including whether there is time to put the payload down and free the jaws.
The [experiment log](../../research/system-1.md#correlated-exploration-during-carrying-2027-01-02)
includes all seven conditions, the likelihood calculation and the clearance check.
