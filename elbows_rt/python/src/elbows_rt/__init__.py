"""Python side of elbows_rt: take part in a robot's messaging from a policy or tool, on the robot's host or
from another machine. Bindings to the Rust `rt-node` (crate `rt-py`), so Python nodes use the same Node,
topics, messages and services as Rust ones.

    from elbows_rt import Node, Plan

    node = Node("so101", "policy")                                  # on the robot's host: shared memory
    node = Node("so101", "policy", remote="tcp/10.0.0.5:7447")      # from another machine, through robotd
    states = node.subscriber("state")
    plans = node.publisher("plan")
    node.call("enable")                                             # robotd's reply, as a dict
    state = states.latest()                                         # JointState or None
    plan = Plan(seq, t0_ns=state.stamp_ns, obs_stamp_ns=state.stamp_ns, dt_ns=20_000_000, waypoints=waypoints)
    plans.publish(plan)

Plan times are on the robot's `CLOCK_MONOTONIC`. Anchor a plan at the state it was computed from (t0 = that
state's stamp, waypoint 0 = its q_cmd): robotd samples it at its own now, so latency only skips the start.
"""

from ._rt import (
    DEFAULT_ENDPOINT,
    MAX_JOINTS,
    MAX_WAYPOINTS,
    ImageFrame,
    ImageSubscriber,
    JointState,
    Node,
    Plan,
    PlanPublisher,
    PlanSubscriber,
    PolicyPredictionPublisher,
    PolicyPredictionSubscriber,
    StateSubscriber,
)

__all__ = [
    "DEFAULT_ENDPOINT",
    "MAX_JOINTS",
    "MAX_WAYPOINTS",
    "ImageFrame",
    "ImageSubscriber",
    "JointState",
    "Node",
    "Plan",
    "PlanPublisher",
    "PlanSubscriber",
    "PolicyPredictionPublisher",
    "PolicyPredictionSubscriber",
    "StateSubscriber",
]
