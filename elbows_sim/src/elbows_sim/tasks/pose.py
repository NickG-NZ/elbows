"""Pose goals and policy observations shared by simulation and hardware."""

from pathlib import Path

import torch
from jaxtyping import Bool, Float
from torch import Tensor

from ..core.kinematics import UrdfKinematics
from ..formats.urdf import urdf_joints

GRIPPER_FRAME = "gripper_frame_link"
SHOULDER_JOINT = "shoulder_lift"
MAX_GOAL_DRAWS = 200
POSE_PARAMETERS = (
    "range_fraction",
    "success_threshold",
    "observe_previous_action",
    "goal_cone_elevation_deg",
    "goal_cone_half_angle_deg",
)


class PoseTask:
    control_dt = 0.02

    @property
    def observation_size(self) -> int:
        return (4 if self.observe_previous_action else 3) * self.num_joints

    def goal_error(self, positions: Float[Tensor, "num_envs num_joints"]) -> Float[Tensor, " num_envs"]:
        return (positions - self.target).abs().max(dim=-1).values

    def __init__(
        self,
        urdf: str | Path,
        range_fraction: float = 0.8,
        success_threshold: float = 0.05,
        observe_previous_action: bool = False,
        goal_cone_elevation_deg: float = 45.0,
        goal_cone_half_angle_deg: float = 30.0,
    ):
        joints = urdf_joints(urdf)
        self.joints = tuple(j.name for j in joints)
        self.shoulder_frame = next(j.child for j in joints if j.name == SHOULDER_JOINT)
        self.kinematics = UrdfKinematics(urdf, self.joints)
        lo = torch.tensor([j.lower for j in joints])
        hi = torch.tensor([j.upper for j in joints])
        self._mid, self._half = (hi + lo) / 2, (hi - lo) / 2
        self.range_fraction = range_fraction
        self.success_threshold = success_threshold
        self.observe_previous_action = observe_previous_action
        elevation = torch.deg2rad(torch.tensor(goal_cone_elevation_deg))
        self.goal_cone_axis = torch.stack([torch.cos(elevation), torch.tensor(0.0), torch.sin(elevation)])
        self.goal_cone_cos = torch.cos(torch.deg2rad(torch.tensor(goal_cone_half_angle_deg)))

    @property
    def num_joints(self) -> int:
        return len(self.joints)

    def bind(self, num_envs: int, device: torch.device) -> None:
        self.num_envs, self.device = num_envs, device
        self._mid, self._half = self._mid.to(device), self._half.to(device)
        self.target = torch.zeros(num_envs, self.num_joints, device=device)
        self.previous_action = torch.zeros_like(self.target)

    def sample_pose(self, n: int, rng: torch.Generator) -> Float[Tensor, "n num_joints"]:
        """`n` random poses (rad), within `range_fraction` of each joint's range."""
        u = torch.rand(n, self.num_joints, generator=rng) * 2 - 1
        return (self._mid.cpu() + self.range_fraction * self._half.cpu() * u).to(self.device)

    def contains_goal(self, poses: Float[Tensor, "n num_joints"]) -> Bool[Tensor, " n"]:
        """Whether each pose puts the gripper inside the goal cone, without changing state."""
        frames = self.kinematics.positions(poses)
        reach = frames[GRIPPER_FRAME] - frames[self.shoulder_frame]
        direction = reach / reach.norm(dim=-1, keepdim=True)
        return direction @ self.goal_cone_axis.to(direction.device) >= self.goal_cone_cos

    def draw_goals(self, count: int, rng: torch.Generator) -> Float[Tensor, "count num_joints"]:
        """Draw target poses inside the goal cone."""
        goals = self.sample_pose(count, rng)
        pending = ~self.contains_goal(goals)
        for _ in range(MAX_GOAL_DRAWS):
            if not pending.any():
                return goals
            redraws = self.sample_pose(int(pending.sum()), rng)
            goals[pending] = redraws
            pending[pending.clone()] = ~self.contains_goal(redraws)
        raise RuntimeError(f"no pose inside the goal cone after {MAX_GOAL_DRAWS} draws; widen the cone")

    def _normalise(self, q: Float[Tensor, "*batch num_joints"]) -> Float[Tensor, "*batch num_joints"]:
        return (q - self._mid) / self._half

    def observe_joints(
        self,
        positions: Float[Tensor, "num_envs num_joints"],
        velocities: Float[Tensor, "num_envs num_joints"],
        previous_action: Float[Tensor, "num_envs num_joints"] | None = None,
    ) -> dict[str, Float[Tensor, "num_envs obs_dim"]]:
        """The observation from joint positions and velocities (and, with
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
