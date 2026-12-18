"""Quick experiment to check whether PPO could learn basic SO-101 joint control.

Each episode starts at the scene's default pose and has one random joint target. The goal
cone filters the direction from shoulder to gripper. It guarantees neither collision clearance
nor a feasible path. Success measures final joint error only.

Avoid using this task as a template for manipulation, a hardware readiness check, or a
benchmark for choosing simulator defaults. Its original random starts could overlap the floor
and other links, which inflated the apparent cost of contact handling.
"""

from __future__ import annotations

from pathlib import Path

import torch
from jaxtyping import Float, Int
from torch import Tensor

from ..core.sim import Sim
from ..core.spec import SceneSpec, TensorSpec
from ..core.task import Task
from ..robots.so101 import so101_robot
from ..scenes import ARM_TABLETOP
from .pose import GRIPPER_FRAME, PoseTask


class So101Pose(PoseTask, Task):
    instruction = "move the arm to the target pose"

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
        super().__init__(
            robot.urdf,
            range_fraction,
            success_threshold,
            observe_previous_action,
            goal_cone_elevation_deg,
            goal_cone_half_angle_deg,
        )
        self.scene = SceneSpec(
            name=f"so101:{robot.urdf.stem}",
            assets={"mjcf": ARM_TABLETOP},
            actuated_joints=self.joints,
            cameras=("front", "top"),
            physics_dt=0.005,
            decimation=round(PoseTask.control_dt / 0.005),
            frames=(self.shoulder_frame, GRIPPER_FRAME),
            robot=robot,
        )
        self.max_episode_steps = max_episode_steps
        self.velocity_penalty = velocity_penalty
        self.action_rate_penalty = action_rate_penalty

    def observation_spec(self) -> dict[str, TensorSpec]:
        return {"policy": TensorSpec((self.observation_size,))}

    def reset(self, sim: Sim, env_ids: Int[Tensor, " num_ids"], rng: torch.Generator) -> None:
        sim.reset(env_ids)
        self.target[env_ids] = self.draw_goals(len(env_ids), rng)
        self.previous_action[env_ids] = sim.action_of(sim.joint_pos()[env_ids])

    def observe(self, sim: Sim) -> dict[str, Float[Tensor, "num_envs obs_dim"]]:
        return self.observe_joints(sim.joint_pos(), sim.joint_vel(), self.previous_action)

    def reward(self, sim: Sim, action: Float[Tensor, "num_envs num_joints"]) -> Float[Tensor, " num_envs"]:
        # Reward progress far from the target and give extra credit for precision near it.
        err = torch.linalg.norm(sim.joint_pos() - self.target, dim=-1)
        velocity_cost = self.velocity_penalty * (sim.joint_vel() ** 2).sum(-1)
        action_rate_cost = self.action_rate_penalty * ((action - self.previous_action) ** 2).sum(-1)
        self.previous_action.copy_(action.detach())
        return -err + (1 - torch.tanh(5 * err)) - velocity_cost - action_rate_cost

    def metrics(self, sim: Sim) -> dict[str, Float[Tensor, " num_envs"]]:
        err = self.goal_error(sim.joint_pos())
        return {"max_joint_error": err, "success": (err < self.success_threshold).float()}
