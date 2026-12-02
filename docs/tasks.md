# Task behavior and simulated episodes

`elbows_sim.tasks.pose` holds pose behavior shared by simulation and hardware execution. It does not import
training code or a physics engine. Its pose task defines goals, policy observation ordering
and normalization, control period, and joint-space goal error. URDF forward kinematics checks the pose goal
cone without constructing a simulator or changing joint state. `elbows_sim.core.kinematics` implements these
checks, and `elbows_sim.core.actions.ActionMapping` defines normalized action conversion for both deployment
and simulation.

`elbows_sim.tasks.So101Pose` adapts that shared pose task to `TaskEnv`: it selects the robot and scene,
resets episodes, computes rewards, and reports metrics. The reach and dance tasks remain simulation tasks.
Robot assets and actuator descriptions live in `elbows_sim`; loading these descriptions does not load a
physics engine. `elbows_sim.formats.urdf` parses joint names, order, and limits.

`elbows_learn` owns recipes, training, policy loading, and deployment controllers. Loading a pose controller
from a checkpoint constructs a shared `PoseTask` and position action mapping from the saved recipe and robot
description. It does not construct a `TaskEnv`. The simulator preview runner creates its own environment
and explicitly copies each episode's goal to the controller. Hardware execution reads robot state and sends
joint targets through `elbows_rt`; the Rust runtime does not depend on Python task code.

Task registry names and checkpoint recipe fields are unchanged. A pose policy uses the same observation
layout and action ranges in simulation and deployment, including optional previous-action observations and
middle- or zero-origin position mappings. Hardware pose deployment requires position servos. Kinematic
goal checks support fixed, revolute, continuous, and prismatic URDF joints; unsupported or mimic joints
raise an error. The goal cone is a geometric task constraint, not a collision or trajectory safety check.
