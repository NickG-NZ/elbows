"""SO-101 pose: drive every joint to a random target pose. The building block for pose-sequence
tasks such as dancing.

Target poses keep the gripper in front of and above the arm, away from the table: the direction from the
shoulder (the shoulder_lift axis) to the gripper point must lie within `goal_cone_half_angle_deg` of an axis
pointing forward (+x, the arm's direction at shoulder_pan = 0) tilted `goal_cone_elevation_deg` up. Targets are
drawn within `range_fraction` of each joint's range and redrawn until they are in the cone. This approximates a
safe workspace; it doesn't check clearance from the table along the way. Start poses are drawn from the whole
`range_fraction` range.

Works with the stock arm or any modified URDF: `So101Pose(urdf="~/so101_6dof.urdf")`.
Actions and observations size themselves to the URDF's actuated joints (tree order).
"""

from __future__ import annotations

from pathlib import Path

import torch
from jaxtyping import Bool, Float, Int
from torch import Tensor

from ..core.sim import Sim
from ..core.spec import SceneSpec, TensorSpec
from ..core.task import Task
from ..formats.urdf import urdf_joints
from ..robots.so101 import so101_robot
from ..scenes import ARM_TABLETOP
from .pose import GRIPPER_FRAME, PoseTask

# The point that must be inside the goal cone. The apex is the link shoulder_lift moves (its name differs
# between URDFs).
SHOULDER_JOINT = "shoulder_lift"


class So101Pose(PoseTask, Task):
    instruction = "move the arm to the target pose"
    # Each env's target joint positions (rad), allocated in `bind`.
    target: Float[Tensor, "num_envs num_joints"]

    def __init__(
        self,
        urdf: str | Path | None = None,
        actuators: str | Path | None = None,  # actuator file; default: stock STS3215s
        max_episode_steps: int = 100,
        range_fraction: float = 0.8,
        success_threshold: float = 0.05,
        self_collision: bool = True,
        velocity_penalty: float = 0.001,
        action_rate_penalty: float = 0.0,
        observe_previous_action: bool = False,
        goal_cone_elevation_deg: float = 45.0,
        goal_cone_half_angle_deg: float = 30.0,
    ):
        robot = so101_robot(urdf, actuators, self_collision=self_collision)
        joints = urdf_joints(robot.urdf)
        self.shoulder_frame = next(joint.child for joint in joints if joint.name == SHOULDER_JOINT)
        self.scene = SceneSpec(
            name=f"so101:{robot.urdf.stem}",
            assets={"mjcf": ARM_TABLETOP},
            actuated_joints=tuple(j.name for j in joints),
            cameras=("front", "top"),
            physics_dt=0.005,
            decimation=round(PoseTask.control_dt / 0.005),
            frames=(self.shoulder_frame, GRIPPER_FRAME),
            robot=robot,
            # Random starts can put several links inside each other or the floor (278 rows in 65,536 samples).
            max_constraint_rows=320,
        )
        PoseTask.__init__(
            self,
            robot.urdf,
            range_fraction,
            success_threshold,
            observe_previous_action,
            goal_cone_elevation_deg,
            goal_cone_half_angle_deg,
        )
        self.max_episode_steps = max_episode_steps
        self.velocity_penalty = velocity_penalty
        self.action_rate_penalty = action_rate_penalty

    def observation_spec(self) -> dict[str, TensorSpec]:
        return {"policy": TensorSpec((self.observation_size,))}

    def in_goal_cone(
        self, sim: Sim, env_ids: Int[Tensor, " num_ids"], poses: Float[Tensor, "num_ids num_joints"]
    ) -> Bool[Tensor, " num_ids"]:
        return self.contains_goal(poses)

    def sample_goals(
        self, sim: Sim, env_ids: Int[Tensor, " num_ids"], rng: torch.Generator
    ) -> Float[Tensor, "num_ids num_joints"]:
        return self.draw_goals(len(env_ids), rng)

    def reset(self, sim: Sim, env_ids: Int[Tensor, " num_ids"], rng: torch.Generator) -> None:
        sim.reset(env_ids)
        self.target[env_ids] = self.sample_goals(sim, env_ids, rng)
        start = self.sample_pose(len(env_ids), rng)
        sim.set_joint_state(env_ids, start, torch.zeros_like(start))
        # As if the previous step had held the start pose, so the first step's change isn't arbitrary.
        self.previous_action[env_ids] = sim.action_of(start)

    def observe(self, sim: Sim) -> dict[str, Float[Tensor, "num_envs obs_dim"]]:
        return self.observe_joints(sim.joint_pos(), sim.joint_vel(), self.previous_action)

    def _error(self, sim: Sim) -> Float[Tensor, " num_envs"]:
        return self.goal_error(sim.joint_pos())

    def reward(self, sim: Sim, action: Float[Tensor, "num_envs num_joints"]) -> Float[Tensor, " num_envs"]:
        # Linear in the error so every distance has a gradient (a tanh alone is flat from ~1 rad, where random
        # poses start), plus a bonus near the target for precision; costs on joint speed and action changes.
        err = torch.linalg.norm(sim.joint_pos() - self.target, dim=-1)
        velocity_cost = self.velocity_penalty * (sim.joint_vel() ** 2).sum(-1)
        action_rate_cost = self.action_rate_penalty * ((action - self.previous_action) ** 2).sum(-1)
        self.previous_action = action.detach().clone()
        return -err + (1 - torch.tanh(5 * err)) - velocity_cost - action_rate_cost

    def metrics(self, sim: Sim) -> dict[str, Float[Tensor, " num_envs"]]:
        err = self._error(sim)
        return {"max_joint_error": err, "success": (err < self.success_threshold).float()}
