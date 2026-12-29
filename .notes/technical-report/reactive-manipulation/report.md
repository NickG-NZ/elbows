# Reactive manipulation during nominal task execution

*Technical report draft · SO-101 · 29 December 2026*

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
