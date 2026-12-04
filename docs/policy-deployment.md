# Policy deployment

Deployment runs a policy on a compatible robot. Goals and instructions are runtime
inputs; the environments used to train a policy do not select its deployment node.

`elbows_learn/deploy/` contains concrete model/robot integrations and inference
servers. There is no universal controller base class. A policy node owns the
observation assembly, model invocation, action decoding, coordinate conversion and
timing needed by its model and robot. Each integration can use the observation and
action representation it needs. A model's actions are not universally joint
positions; any conversion must be explicit in that integration.

Policy nodes communicate through `elbows_rt.Node`. `robotd` owns hardware access,
command validation and real-time execution. A policy node must produce a command
format that the runtime and configured devices support; supporting a new action
representation does not automatically add a new robot control mode.

## Existing integrations

Each integration is a package under `deploy/`. Its `robotd.py` runs the policy on a
robot through robotd; a `sim.py`, where present, runs the same adapter in simulation.

- `deploy/g05/` is the G0.5/SO-101 integration. `robotd.py` is the robot-host node:
  it sends images, joint state and a runtime language instruction to the inference
  server and translates its action chunks into joint-position plans. `server.py`,
  `upstream.py`, `protocol.py` and `transport.py` implement serving and transport;
  `smoke.py` checks a server with synthetic observations.
- `deploy/so101_pose/` is the SO-101 pose MLP integration. `policy.py` implements its
  observation/action conventions, goals and position deadband. `robotd.py` is its
  hardware runner; `sim.py` evaluates that same adapter in the SO-101 pose
  environment. These are specific position-policy implementations, not interfaces
  future nodes must use.

Shared by joint-position nodes, without being an interface they must implement:

- `deploy/joints.py`: `JointOrder` matches a policy's joints to robotd's by name and
  keeps joints the policy doesn't drive at their commanded position; also
  `JointObservation` and a per-step limit.
- `deploy/diagnostics.py`: `policy_diagnostics` logs a run to the terminal and the
  node's diagnostics.

## Diagnostics, recordings and latency

Policy nodes log through Python logging into their node's diagnostics and publish each
step's input, output and plan on `policy_prediction` (docs/logging.md). They write no
files: `robotlog` records diagnostics, predictions, plans and robotd's state into one
MCAP file. A `policy_configured` diagnostic carries the run's `prediction_run_id`, joint
orders and settings.

`elbows-learn latency RECORDING.mcap` (with the `robot` extra) times every recorded plan
from its measurement (`obs_stamp_ns`) to robotd applying it (the first recorded state
following it), split at the prediction's `received_ns` when the node published one.
Record on the robot's host, where nodes and robotd share CLOCK_MONOTONIC. It also reads
a recording robotlog is still writing, up to the last chunk flushed (about once a second).

## Pose checkpoints

`load_so101_pose` explicitly loads the pose MLP adapter. New PPO recipes declare a
`deployment_adapter`; checkpoint writing records it separately from the recipe:

```python
{
    "deployment": {
        "adapter": "so101_pose",
        "config": {"observe_previous_action": True, "actuators": "actuators_robotd.toml"},
    },
    # Policy weights, dimensions and optional training provenance also live here.
}
```

For the existing PPO recipes, the config is a snapshot of their effective task
parameters, including command-line overrides. It preserves the robot definition,
actuator mapping and observation settings needed to reproduce training semantics.
The loader validates the adapter and tensor dimensions and does not use the
training-task name to dispatch. The simulator evaluation environment is selected
explicitly by the concrete pose runner.

Older pose checkpoints have only recipe metadata. The loader recognizes that
known legacy format and recovers its config; other legacy formats need an explicit
deployment contract. Matching tensor dimensions alone does not establish matching
observation or action semantics.
