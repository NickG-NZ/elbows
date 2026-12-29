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
