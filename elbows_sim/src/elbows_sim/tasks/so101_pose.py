"""SO-101 pose: drive every joint to a random target pose. The building block for pose-sequence
tasks such as dancing.

Target poses keep the gripper in front of and above the arm, away from the table: the direction from the
shoulder (the shoulder_lift axis) to the gripper point must lie within `goal_cone_half_angle_deg` of an axis
pointing forward (+x, the arm's direction at shoulder_pan = 0) tilted `goal_cone_elevation_deg` up. Targets are
drawn within `range_fraction` of each joint's range and redrawn until they are in the cone. This approximates a
safe workspace; it doesn't check clearance from the table along the way. Start poses are drawn from the whole
`range_fraction` range.

Works with the stock arm or any modified URDF: `make("so101_pose", urdf="~/so101_6dof.urdf")`.
Actions and observations size themselves to the URDF's actuated joints (tree order).
"""

from __future__ import annotations

from pathlib import Path

import torch

from ..core.sim import Sim
from ..core.spec import SceneSpec, TensorSpec
from ..core.task import Task
from ..formats.urdf import urdf_joints
from ..robots.so101 import so101_robot
from ..scenes import ARM_TABLETOP

# The point that must be inside the goal cone. The apex is the link shoulder_lift moves (its name differs
# between URDFs).
GRIPPER_FRAME = "gripper_frame_link"
SHOULDER_JOINT = "shoulder_lift"
# Redraws per target before giving up (about 1 in 10 draws lands in the default cone).
MAX_GOAL_DRAWS = 200


class So101Pose(Task):
    instruction = "move the arm to the target pose"
    # Each env's target joint positions (rad) [num_envs, joints], allocated in `bind`.
    target: torch.Tensor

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
            decimation=4,  # 50 Hz control
            frames=(self.shoulder_frame, GRIPPER_FRAME),
            robot=robot,
        )
        lo = torch.tensor([j.lower for j in joints])
        hi = torch.tensor([j.upper for j in joints])
        self._mid, self._half = (hi + lo) / 2, (hi - lo) / 2
        self.max_episode_steps = max_episode_steps
        self.range_fraction = range_fraction
        self.success_threshold = success_threshold
        self.velocity_penalty = velocity_penalty
        # Cost on the squared change of the normalised action between steps: discourages reversing, chattering
        # commands, which excite slow, underdamped servos (see .notes/lessons.md).
        self.action_rate_penalty = action_rate_penalty
        # Append the previous normalised action to the observation, so the policy can keep its targets steady
        # (needed for the action-rate penalty to be learnable).
        self.observe_previous_action = observe_previous_action
        elevation = torch.deg2rad(torch.tensor(goal_cone_elevation_deg))
        self.goal_cone_axis = torch.stack([torch.cos(elevation), torch.tensor(0.0), torch.sin(elevation)])
        self.goal_cone_cos = torch.cos(torch.deg2rad(torch.tensor(goal_cone_half_angle_deg)))

    @property
    def num_joints(self) -> int:
        return len(self.scene.actuated_joints)

    def bind(self, num_envs: int, device: torch.device) -> None:
        super().bind(num_envs, device)
        self._mid, self._half = self._mid.to(device), self._half.to(device)
        self.target = torch.zeros(num_envs, self.num_joints, device=device)
        self.previous_action = torch.zeros(num_envs, self.num_joints, device=device)

    def observation_spec(self) -> dict[str, TensorSpec]:
        parts = 4 if self.observe_previous_action else 3
        return {"policy": TensorSpec((parts * self.num_joints,))}

    def sample_pose(self, n: int, rng: torch.Generator) -> torch.Tensor:
        """`n` random poses (rad) [n, joints], within `range_fraction` of each joint's range."""
        u = torch.rand(n, self.num_joints, generator=rng) * 2 - 1
        return (self._mid.cpu() + self.range_fraction * self._half.cpu() * u).to(self.device)

    def in_goal_cone(self, sim: Sim, env_ids: torch.Tensor, poses: torch.Tensor) -> torch.Tensor:
        """Whether each pose [n, joints] puts the gripper inside the goal cone [n]. Moves envs `env_ids` of
        `sim` to the poses to measure them."""
        sim.set_joint_state(env_ids, poses, torch.zeros_like(poses))
        reach = sim.frame_pos(GRIPPER_FRAME)[env_ids] - sim.frame_pos(self.shoulder_frame)[env_ids]
        direction = reach / reach.norm(dim=-1, keepdim=True)
        return direction @ self.goal_cone_axis.to(direction.device) >= self.goal_cone_cos

    def sample_goals(self, sim: Sim, env_ids: torch.Tensor, rng: torch.Generator) -> torch.Tensor:
        """A target pose per env in `env_ids` [n, joints], inside the goal cone. Moves those envs of `sim`."""
        goals = self.sample_pose(len(env_ids), rng)
        pending = ~self.in_goal_cone(sim, env_ids, goals)
        for _ in range(MAX_GOAL_DRAWS):
            if not pending.any():
                return goals
            redraws = self.sample_pose(int(pending.sum()), rng)
            goals[pending] = redraws
            pending[pending.clone()] = ~self.in_goal_cone(sim, env_ids[pending], redraws)
        raise RuntimeError(f"no pose inside the goal cone after {MAX_GOAL_DRAWS} draws; widen the cone")

    def reset(self, sim: Sim, env_ids: torch.Tensor, rng: torch.Generator) -> None:
        sim.reset(env_ids)
        self.target[env_ids] = self.sample_goals(sim, env_ids, rng)
        start = self.sample_pose(len(env_ids), rng)
        sim.set_joint_state(env_ids, start, torch.zeros_like(start))
        # As if the previous step had held the start pose, so the first step's change isn't arbitrary.
        self.previous_action[env_ids] = sim.action_of(start)

    def _normalise(self, q: torch.Tensor) -> torch.Tensor:
        return (q - self._mid) / self._half

    def observe(self, sim: Sim) -> dict[str, torch.Tensor]:
        return self.observe_joints(sim.joint_pos(), sim.joint_vel(), self.previous_action)

    def observe_joints(
        self, positions: torch.Tensor, velocities: torch.Tensor, previous_action: torch.Tensor | None = None
    ) -> dict[str, torch.Tensor]:
        """The observation from joint positions and velocities [num_envs, joints] (and, with
        `observe_previous_action`, the previous normalised action) alone, so a real robot's joint state gives the
        same observation as the sim's."""
        normalised = self._normalise(positions)
        target = self._normalise(self.target)
        parts = [normalised, 0.1 * velocities, target - normalised]
        if self.observe_previous_action:
            if previous_action is None:
                raise ValueError("this so101_pose observes the previous action: pass it")
            parts.append(previous_action)
        return {"policy": torch.cat(parts, dim=-1)}

    def _error(self, sim: Sim) -> torch.Tensor:
        return (sim.joint_pos() - self.target).abs().max(dim=-1).values

    def reward(self, sim: Sim, action: torch.Tensor) -> torch.Tensor:
        # Linear in the error so every distance has a gradient (a tanh alone is flat from ~1 rad, where random
        # poses start), plus a bonus near the target for precision; costs on joint speed and action changes.
        err = torch.linalg.norm(sim.joint_pos() - self.target, dim=-1)
        velocity_cost = self.velocity_penalty * (sim.joint_vel() ** 2).sum(-1)
        action_rate_cost = self.action_rate_penalty * ((action - self.previous_action) ** 2).sum(-1)
        self.previous_action = action.detach().clone()
        return -err + (1 - torch.tanh(5 * err)) - velocity_cost - action_rate_cost

    def metrics(self, sim: Sim) -> dict[str, torch.Tensor]:
        err = self._error(sim)
        return {"max_joint_error": err, "success": (err < self.success_threshold).float()}
