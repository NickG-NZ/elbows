# Adaptive control in System 1

**Research question.** Can a compact, always-running policy use the first few consequences of its own actions to improve the rest of a dynamic maneuver? This experiment tests whether updating a local dynamics estimate after contact improves stabilization. [System 1 research overview](system-1.md)

## Online adaptation over a few ticks

A change in observed cylinder speed calls for ordinary feedback. A change in the expected effect of the *next* gripper contact can call for adaptation. The relevant information may become available only a few ticks before it matters. RoboTTT supplies an architectural idea here. Its fast weights are updated during execution with a learned key/value association objective. Its long-context tasks motivate writable state. For this experiment we propose a different update signal: the error in predicting recent action outcomes. A closer control precedent is Nagabandi et al., who meta-trained a dynamics prior for rapid adaptation from recent transitions. [RoboTTT](https://arxiv.org/html/2607.15275v1#S2) · [Learning to Adapt in Dynamic, Real-World Environments](https://arxiv.org/abs/1803.11347)

1. Condition a small dynamics predictor on measured arm and object state, the command actually applied and elapsed time. Predict the next measured change in robot and object motion.
2. When the corresponding observation arrives, align it with the command history that produced it. Update a small set of fast parameters from prediction error. Reset to a learned initialization at each independent trial. Stale frames, occlusion and actuator lag can otherwise masquerade as new contact dynamics.
3. Give the actor both fresh observations and the adapted prediction or latent dynamics estimate. Train the outer policy with this same update loop and realistic sensor delays. The observable quantity can be effective contact response, even when mass, friction and compliance are individually ambiguous.
4. Compare with a GRU consuming the same transitions. Both models can adapt from history. The question is whether a prediction-error objective buys better decisions per sample or per millisecond. Time the read, update and action together.

## First experiment: hidden mass during a rolling stop

Use simulated cylinders with identical geometry and appearance and three starting mass conditions. Scale inertia with mass to keep the relative mass distribution fixed. Hold surface and contact parameters constant, and pair trials by initial position, linear velocity, spin, arm state and goal. In ideal no-slip rolling on an incline, acceleration is independent of mass for a fixed ratio of inertia to mass times radius squared. Matched approaches therefore help hide mass until interaction. Check pre-contact trajectories and policy inputs for simulator leakage.

Ask the robot to arrest the cylinder within a marked zone and retain it for a fixed dwell time. Allow room for continued contact or a second contact. If the outcome is settled by the first collision, information from it arrives too late. The simulator should represent the arm's measured response and observation age. Position commands backed by an unrealistically stiff actuator can make every cylinder equally easy to stop. Our existing actuator fit was derived from free motion. [Rig lessons](../lessons.md)

| Comparison | What it tests |
| --- | --- |
| Fixed blocker or model-based intercept, plus an RL policy randomized across masses | Whether one robust strategy is sufficient. |
| Same policy class with true mass supplied | Whether knowing mass improves attainable performance under these mechanics. A small gap limits the payoff of estimating mass. |
| Short-window actor, GRU and explicit fast-weight update | Whether the update helps beyond ordinary feedback and implicit adaptation at a comparable data and latency budget. |
| Same trained adaptive actor with writes frozen just before the first contact observation | Whether *new contact evidence* improves control. Keep fresh observations and commands flowing in both runs. In sim, fork from identical physical and policy state. |
| Feasible accelerated WAM with equivalent task exposure | What a general policy can achieve with the same robot, sensing and timing budget. Account for differences in input privileges, compute and training data separately. |

Evaluate on held-out masses and release conditions. Report paired retention success, stopping distance, commands after first contact, number of usable post-contact observations, and p95 capture-to-applied-command age including the update. Test the oracle first. Use a paired change or swap of adapted state as a secondary check that it influences decisions. A lower prediction loss alone cannot establish a control benefit. If mass produces a credible advantage, vary friction or compliance independently and test bracing a tipping object to assess transfer. A matched altered-intent trial can test whether the learned contact behavior remains goal-conditioned.

## When to pursue online adaptation

Start with the mass oracle and robust baselines. Stop the mass study if one feasible strategy handles the range or there is too little time for post-contact action. Keep the simpler recurrent actor if it matches explicit adaptation. Extend the adaptive-control experiment if a meaningful gain survives realistic delays, a competitive general-policy comparison, and transfer beyond the cylinder fixture. If the advantage survives only in privileged simulation, investigate sensing and contact fidelity before investing in architecture. The benchmark and paired ablations would still be useful for evaluating future WAMs.
