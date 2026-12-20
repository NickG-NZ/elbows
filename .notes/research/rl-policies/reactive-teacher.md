# Results: one reactive teacher across scenarios, `so101_reactive` (2026-12-18)

Plan: [overview, reactive policy plan](../overview.md#reactive-policy-plan). One task draws a scenario per episode for
the scene's cylinder: `roll` (catch-roll v9's rolls), `pole` (a 25-60 cm pole tipping past its tipping angle),
`wobble` (the same pole below it, which settles on its own) and `still` (an object at rest, lying or standing). No
task label or goal is observed: catch-roll v9's observation plus 8 zeros (the goal slot). Reward is v9's (stillness
objective, rig randomisation, no mirroring) with `proximity_reward` off (it paid for being near any object) and a
0.02-per-step penalty for touching the object, so leaving a safe object alone pays. Touching a wobble or a still
object counts as a false intervention. Code: `elbows_sim/src/elbows_sim/tasks/so101_reactive.py`, recipes
`so101_reactive_*` in `elbows_learn/src/elbows_learn/rl/recipes/so101_reactive_ppo.py`, evaluation
`elbows_learn/scripts/so101_reactive/evaluate.py`.

**Pole feasibility first** (`pole_feasibility.py`, 256 starts). An untouched pole's top drops below half its length
in 0.5-1.0 s (median 0.60 s for 25-31 cm, 0.76 s for 48-60 cm, with starting tilt 0.2-3 deg past tipping and up to
0.2 rad/s); fall time grows only with the square root of length and the log of the starting tilt. A scripted catch
(IK to the point where the pole will be at 25-55 deg tilt, held) saves 7%: the arm reaches the point in ~0.4-0.6 s,
but it knocks the pole on the way or the thin pole slides off a single contact. Only a weak lower bound.

**v1** (`so101_reactive_{pole,roll}_ppo_v1`, `so101_reactive_ppo_v1`): v9's PPO settings, 16k worlds on one L4 each,
40 min, seed 0. Poles start 15-28 cm from the base, 22-55 deg off straight ahead (a standing pole straight ahead
passes through the arm's ready pose). 512 starts per scenario, the same for every policy (seed 31, CPU MuJoCo):

| Scenario | Held arm | Pole teacher | Roll teacher | Multi-task (40/40/10/10) |
|---|---|---|---|---|
| roll: success / fell | 47.5% / 46.5% | 0.8% / 41.4% | **83.2% / 10.2%** | 76.2% / 12.7% |
| pole: success / fell | 4.7% / 94.7% | 5.5% / 94.3% | 2.9% / 96.5% | 1.6% / 97.9% |
| wobble: success / touched | 92.8% / 0.4% | 92.6% / 1.0% | 90.8% / 0.4% | 86.7% / 2.3% |
| still: success / touched | 97.9% / 0.8% | 53.3% / 24.6% | 98.0% / 0.6% | 97.9% / 0.4% |

- **Leaving safe objects alone works** without any goal input: false interventions on wobbles and objects at rest
  stay at or under 2.3% for the policies that saw them. The pole teacher never saw lying objects and disturbs a
  quarter of them.
- **Multi-tasking costs 7 points on rolls** (83% to 76%) with half the roll episodes.
- **No policy catches a falling pole** (all at the held arm's ~5%). The pole teacher touches half of them but saves
  none. Its gripper gets within 4 cm of the pole before the pole passes 60 deg in only 12% of episodes (median pole
  passes 30 deg at 0.52 s, 60 deg at 0.66 s), with joints at the 4 rad/s limit. Poles this far from the gripper are
  out of reach in time for this arm, as the roadmap's speed ceiling predicted.
- Action noise collapsed to std ~0.01 in every run (as in v8 and v9). MuJoCo Warp printed occasional "nefc overflow"
  warnings at 128 solver rows per world (CPU and Warp peaks under random actions were 86); `so101_reactive` now
  asks for 192.

**v2** (running): poles start 7-12 cm from the gripper's ready position (a held arm still lets 93% fall; 2% start
touching the arm), to separate "out of reach" from "not learnable". Pole teacher, the same with entropy bonus 0.005,
and the multi-task policy.

## Scripted tipping expert (2026-12-18)

Can the arm catch a tipping object at all if it predicts the fall and goes to where the object will be?
`elbows_learn/scripts/so101_reactive/tip_expert.py`: a privileged expert on v3's `tip` scenario (cylinders and boxes,
12-60 cm tall, 2-8 cm wide, base edge 8-14 cm from the ready gripper, rig randomisation), 384 starts, seed 7, CPU
MuJoCo. Report text, film strips and videos: `runs/reactive/tip_expert/` (local).

- **Fall prediction is exact enough.** A rigid body pivoting about its base edge (I_pivot theta'' = m g R
  sin(theta - theta_tip), inertia from the sim) predicts the untouched fall within 15 ms: 30/45/60 deg at
  0.46/0.54/0.60 s median in simulation, model 7 ms early (10-90%: -15 to +2 ms).
- **Jaw geometry** (from the collision meshes): the gripper frame sits at the fixed jaw's tip; the jaws open along
  its x axis (moving jaw on -x), the fingers point along +z, the palm is at z ~ -5.5 cm. At the ready opening (0.6
  rad) the gap is 3.5-6 cm; at 1.0 rad 4.5-8 cm but the moving jaw's tip retreats to z = -1.8 cm; past ~1.4 rad the
  moving jaw lies beside the palm. -0.2 rad is closed.
- **The 5-joint arm can't hold the jaw gap in the fall plane** except for falls straight toward or away from the base:
  the fingers always point within the arm's vertical plane, so "jaw axis across the object and its motion" leaves
  only fingers pointing straight down for any other heading. Two grips were tried: `mouth` (gap in the fall plane,
  fingers back along the motion as far as reachable; median facing error 110-140 deg) and `paddle` (moving jaw wide
  open, the fixed jaw's inner face across the path, so the object stops against it; reachable for any heading).
- **Variants**: grip x intercept tilt (20/30/40/50 deg) x height (0.4/0.6/0.8 of the object) x approach (straight
  there, `pre`: wait 6 cm further down the fall path and move in 0.2 s before the intercept, `stream`: targets that
  follow the predicted object 0.3 s ahead) x close (`near`: object axis in the jaws, `touch`: first gripper contact,
  `cradle`: never close); and `plan`, which picks per start among 96 intercepts (2 grips, 20-55 deg, 0.4-0.9 h) using
  a servo model (4 rad/s setpoint limit, fitted second-order response, 20 ms delay; arrival 0.08 s late-corrected)
  to predict arrival and whether the arm's path sweeps through the falling object. 123 variants in all. "Caught" is
  task success with the object standing or leaning (final tilt < 70 deg); a squat box lying on its side can also
  pass the task's "top above half its height" test (<= 1% of starts).

| Caught (384 starts) | Held arm | `plan`/cradle | Best single variant | Any of 123 variants |
|---|---|---|---|---|
| Rig servos | 3.1% | 4.4% | 8.9% (paddle, 50 deg, 0.8 h, cradle) | 27.1% |
| Servo response 3x faster (same 4 rad/s limit) | 3.1% | **13.5%** | 13.5% (`plan`/cradle) | 37.2% |

| Fall direction (rig servos / 3x) | Starts | Held arm | `plan`/cradle | Any variant |
|---|---|---|---|---|
| toward the base | 96 | 9% | 14% / 33% | 53% / 68% |
| sideways | 198 | 2% | 2% / 10% | 26% / 37% |
| away | 90 | 0% | 0% / 1% | 2% / 4% |

- **Taller and thinner objects are the catchable ones** (any variant, rig servos: 14% for 12-24 cm, 34% for 36-61
  cm; 33% for 2-4 cm wide against 23% for 6-8 cm): they fall slower and their upper part passes the gripper. Boxes
  31%, cylinders 24%.
- **Failure modes** (`plan`/cradle, rig servos): knocked on the way 51%, arrived late 24%, touched but not held 7%,
  slipped out of the jaws 4%. For fixed intercepts, 33-62% are IK-unreachable (mouth worse than paddle), then knocks
  (18-39%) and late arrivals (10-17%). Measured arrival at a fixed mouth intercept: median 0.58-0.62 s against the
  object reaching 20/30/40/50 deg at 0.36/0.46/0.52/0.56 s; the gripper arrives first in only 3-8% of starts.
- **The binding constraint is getting there without hitting the object.** The servo model finds a reachable,
  in-time intercept whose path stays clear of the falling object for only 13% of starts (26% with 3x servos): the
  gripper starts next to the object, so the direct joint-space move sweeps through it. When `plan` has such an
  intercept it catches 20% of them (45% with 3x servos); otherwise 0-6%.
- **Closing the gripper hurts.** Cradle (open, a prop) beats close-on-proximity, which beats close-on-contact, in
  almost every variant (any variant: 24.5% / 23.7% / 19.5%). Closing pushes the object or flicks it out; a caught
  object mostly ends leaning on the paddle or the open jaws near its top (0.8 h).
- **Pre-positioning and streaming did not help** (any `pre` 10-11%, any `stream` 8%, against direct 15-19%): the
  extra waypoint costs time the servos don't have, and following the object puts the gripper in its path early.
- **Faster servos help only with planning**: 3x response triples `plan`'s catches (4.4% to 13.5%) and lifts in-time
  intercepts (e.g. paddle 50 deg 0.6 h: 8% to 23% reachable and in time), but fixed intercepts barely change: the 4
  rad/s setpoint limit and the sweep through the object remain.

What a learned policy needs: not a jaw-straddling grasp (rarely reachable in time, and closing costs catches) but a
prop: get the fixed jaw or the open gripper onto the fall side of the object's upper part, at 40-50 deg, by a path
that goes around the object rather than through it. Falls away from the arm (23% of tip starts) are uncatchable on
this rig and should leave the task distribution or be scored apart; even toward and sideways, the any-variant ceiling
(53% and 26% with rig servos) is an optimistic union over 123 privileged experts.
