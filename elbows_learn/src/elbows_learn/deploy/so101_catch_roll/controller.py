"""The catch-roll controller for a real robot: camera frames and joint states in, joint targets out.

`see(frame, time)` segments the frame, puts the object on the table (`locate_cylinder`, at the cylinder's known
radius) and updates the tracker. `act(positions, velocities)` builds the policy's observation exactly as in training,
through a one-env copy of the task (`So101CatchRoll.observation`) whose arm is set to the measured joints and whose
object is the tracker's estimate, and returns the policy's joint targets; None until the object has been seen, so the
caller holds still. The object's size is given (a measured test object); the policy is not told its mass, as in v9.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np
import torch
from elbows_sim.tasks.so101_catch_roll import RandomisationConfig, So101CatchRoll
from jaxtyping import Float, UInt8

from elbows_sim import TaskEnv, make_sim

from ...deploy.joints import JointObservation
from ...perception import CameraModel, RollTracker, TrackerConfig, locate_cylinder
from ...perception.measurement import Detection, silhouette_area
from ...perception.segmenter import detect
from ...rl import MLPPolicy


class SegmenterLike(Protocol):
    def probability(self, image: UInt8[np.ndarray, "height width 3"]) -> Float[np.ndarray, "height width"]: ...


@dataclass(frozen=True)
class Cylinder:
    diameter: float  # m
    length: float  # m

    @property
    def radius(self) -> float:
        return self.diameter / 2

    @property
    def half_length(self) -> float:
        return self.length / 2


def trained_tracker_config(checkpoint: dict) -> TrackerConfig | None:
    """The tracker a policy trained on (a `tracked_object` wrapper's), if any: deploy it with the same one."""
    recipe = checkpoint.get("recipe", {})
    if recipe.get("wrapper") != "tracked_object":
        return None
    return TrackerConfig(**recipe.get("wrapper_kwargs", {}).get("tracker", {}))


class CatchRollController:
    def __init__(
        self,
        policy: MLPPolicy,
        task_kwargs: dict,
        camera: CameraModel,
        segmenter: SegmenterLike,
        cylinder: Cylinder,
        tracker_config: TrackerConfig | None = None,
        threshold: float = 0.5,
        occlusion_std: float = 0.12,
        min_visible: float = 0.2,
    ):
        self.policy = policy
        self.camera = camera
        self.segmenter = segmenter
        self.cylinder = cylinder
        self.tracker_config = tracker_config or TrackerConfig()
        self.threshold = threshold
        self.occlusion_std = occlusion_std  # m of position error per unit of the silhouette hidden; 0: off
        self.min_visible = min_visible  # drop detections showing less of the silhouette than this
        self.last_visible: float | None = None
        self.last_measurement: np.ndarray | None = None  # the last detection's position on the table (m)
        # The task without randomisation (the real robot brings its own), and without the object's mass.
        kwargs = {**task_kwargs, "randomisation": RandomisationConfig(observe_mass=False)}
        self.task = So101CatchRoll(**kwargs)
        self.env = TaskEnv(self.task, make_sim("mujoco", self.task.scene, 1, "cpu"))
        self.env.reset(seed=0)
        self.sim = self.env.sim
        self.joints: list[str] = list(self.task.scene.actuated_joints)
        self.control_dt = self.env.spec.control_dt
        self.tracker = RollTracker(cylinder.radius, self.tracker_config)
        self.last_detection: Detection | None = None

    def begin(self, positions: np.ndarray) -> None:
        """Start an episode from joint `positions` (rad): the previous action is the one holding them, as training
        starts. The object's track carries on (`forget` starts a new one)."""
        start = torch.as_tensor(positions, dtype=torch.float32)[None]
        self.task.previous_action[:] = self.sim.action_of(start)
        self.task.observed_shape[:] = torch.tensor([[self.cylinder.radius, self.cylinder.half_length, 0.0]])

    def forget(self) -> None:
        """Drop the object's track, e.g. for a new object."""
        self.tracker = RollTracker(self.cylinder.radius, self.tracker_config)
        self.last_detection = None

    def object_speed(self) -> float | None:
        """The tracked speed on the table (m/s), or None before the object has been seen."""
        return float(np.hypot(*self.tracker.x[2:])) if self.tracker.tracking else None

    def compute_action(self, joints: JointObservation) -> np.ndarray:
        """`act` for a policy node: targets for measured joints; the object must have been seen."""
        targets = self.act(joints.positions, joints.velocities)
        if targets is None:
            raise RuntimeError("the object hasn't been seen yet")
        return targets

    def see(self, frame: UInt8[np.ndarray, "height width 3"], time: float) -> Detection | None:
        """Segment a camera frame taken at `time` (s, the clock `act` is called on) and update the tracker."""
        detection = detect(self.segmenter.probability(frame), self.threshold)
        self.last_detection = detection
        self.last_visible = None
        self.last_measurement = None
        if detection is not None:
            measurement = locate_cylinder(detection, self.camera, self.cylinder.radius)
            self.last_measurement = measurement.position
            if np.isfinite(measurement.position).all():
                std_scale = self._occlusion_scale(detection, measurement.position, measurement.axis, time)
                if std_scale is not None:
                    self.tracker.update(measurement.position, time, measurement.axis, std_scale)
        return detection

    def _occlusion_scale(self, detection: Detection, position: np.ndarray, axis: np.ndarray | None, time: float):
        """How much to widen a detection's uncertainty for the part of the object something (the arm) hides, or
        None to drop it and let the tracker carry on from its estimate. The centroid of a partly hidden mask is off
        by roughly the hidden fraction times `occlusion_std` (traced in simulation: 12 mm at 90% visible, 50 mm at
        half). The visible fraction is the mask's area over the silhouette's at the tracker's prediction."""
        if self.occlusion_std <= 0 or detection.mask is None:
            return 1.0
        if self.tracker.tracking:
            expected_at = self.tracker.state(time)[:2]
            expected_axis = self.tracker.axis
        elif axis is not None:
            expected_at = position
            expected_axis = axis
        else:
            return 1.0
        area = silhouette_area(self.camera, expected_at, expected_axis, self.cylinder.radius, self.cylinder.half_length)
        if area <= 0:
            return 1.0
        self.last_visible = min(float(detection.mask.sum()) / area, 1.0)
        if self.last_visible < self.min_visible:
            return None
        sigma = self.occlusion_std * (1.0 - self.last_visible)
        return max(1.0, sigma / self.tracker_config.measurement_std)

    def act(self, positions: np.ndarray, velocities: np.ndarray) -> np.ndarray | None:
        """Joint targets (rad, in `joints` order) for the measured joints, or None before the object is seen."""
        if not self.tracker.tracking:
            return None
        ids = torch.tensor([0])
        q = torch.as_tensor(positions, dtype=torch.float32)[None]
        qd = torch.as_tensor(velocities, dtype=torch.float32)[None]
        self.sim.set_joint_state(ids, q, qd)
        state = torch.as_tensor(self.tracker.state(), dtype=torch.float32)[None]
        action = self.policy.act(self.task.observation(self.sim, state))
        self.task.previous_action[:] = action
        return self.sim.target_of(action)[0].numpy()

    def object_state(self) -> np.ndarray | None:
        return self.tracker.state() if self.tracker.tracking else None
