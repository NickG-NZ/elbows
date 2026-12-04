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

- `deploy/g05.py` is the G0.5/SO-101 robot-host node. It sends images, joint state
  and a runtime language instruction to the inference server and translates its
  action chunks into joint-position plans. `g05_server.py`, `g05_upstream.py`,
  `g05_protocol.py` and `g05_transport.py` implement serving and transport.
- `deploy/so101_pose.py` implements the SO-101 pose MLP's observation/action
  conventions, goals and position deadband. `robotd.py` is its hardware runner;
  `sim.py` evaluates that same adapter in the SO-101 pose environment. These are
  specific position-policy implementations, not interfaces future nodes must use.
- `deploy/controller.py` contains only joint-observation and step-limit helpers.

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
