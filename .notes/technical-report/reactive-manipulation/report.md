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
