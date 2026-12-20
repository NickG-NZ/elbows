"""`so101_reactive` with the SO-101 swapped for an I2RT YAM (6-DoF arm, parallel linear gripper), for the tip ceiling
test: does a 6-DoF arm with a longer reach catch tipping objects that the SO-101 can't?

Everything but the robot is `So101Reactive`'s: the table scene, the objects and scenarios, where standing objects
start (base edge 8-14 cm from the ready gripper, never leaning within 45 deg of straight away from the arm's base, at
the origin), rewards, success, episode length and the rig randomisation (but `servo_response_scale`, which needs a
fitted servo response the YAM's motors don't have). The YAM's ready pose puts its gripper frame (the point between
its fingertips) where the SO-101's sits in its ready pose, pointing down and tilted forward the same, jaws opening
in the arm's vertical plane, ~4.5 cm apart; see `ready_pose.py`.

`YAM_READY_X` (environment, metres; default the SO-101's 0.2258) moves that ready gripper further out, for an arm
twice the SO-101's size, at the same height and tilt; the table's far edge moves out with it (so the table around
the objects is the SO-101's), and standing objects start relative to it. The base stays at the origin, so the
away-from-the-base cone is unchanged. This patches so101_reactive's and catch-roll's TABLE_X and READY_GRIPPER_XY
module constants, and the scene is written to a temporary copy with the longer table.

The robot is menagerie's `i2rt_yam/yam.xml` (MIT, I2RT Robotics) with its visual meshes, actuators and keyframe
stripped (`yam.xml` here; collision is primitives only) and a `gripper_frame_link` site at its grasp point. Its
actuators come from `actuators_<name>.toml` (elbows_sim actuator files): `real` (DM4340 / DM4310 torque and speed
limits) or `ideal`.

elbows_sim reads a robot's links from its URDF; this robot is an MJCF, so importing this module teaches the CPU
backend (which the Warp backend builds on) to read an MJCF's bodies, and points catch-roll's gripper-softness
randomisation at the YAM's finger bodies. Import it only in processes that simulate the YAM.
"""

from __future__ import annotations

import math
import os
import re
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import elbows_sim.backends.mujoco_cpu as cpu_backend
import elbows_sim.tasks.so101_catch_roll as catch_roll
import elbows_sim.tasks.so101_reactive as reactive
import torch
from elbows_sim.core.sim import Sim
from elbows_sim.core.spec import RobotSpec, SceneSpec
from elbows_sim.formats.actuators import load_actuators
from elbows_sim.formats.urdf import urdf_links
from elbows_sim.scenes import ARM_TABLETOP_REACTIVE
from elbows_sim.tasks.pose import GRIPPER_FRAME
from elbows_sim.tasks.so101_catch_roll import RandomisationConfig, RewardConfig, SpawnConfig, _config
from elbows_sim.tasks.so101_reactive import BODIES, ScenarioConfig, So101Reactive
from jaxtyping import Int
from torch import Tensor

HERE = Path(__file__).parent
YAM_MJCF = HERE / "yam.xml"
ACTUATOR_SETS = ("real", "ideal")
ARM_JOINTS = ("joint1", "joint2", "joint3", "joint4", "joint5", "joint6")
GRIPPER_JOINT = "left_finger"  # the right finger follows it (an equality constraint)
JOINTS = (*ARM_JOINTS, GRIPPER_JOINT)
# Bodies with collision geometry: the fingers, and the whole robot.
FINGER_BODIES = ("lf_rot", "lf_down", "rf_rot", "rf_down")
# Ready poses (rad; the finger in m of travel, 0 closed, 0.0375 open) by the gripper frame's x (m): at the SO-101's
# ready gripper height (0.125 m), its approach axis tilted 26 deg forward of straight down as the SO-101's is, fingers
# ~4.5 cm apart, as the SO-101's ready jaws (3.5-6 cm) (`ready_pose.py`). 0.2258 is the SO-101's own position.
READY_POSES = {
    0.2258: (0.0, 0.9491, 0.8064, -0.9672, 0.0, -1.5708, 0.022),
    0.30: (0.0, 1.2612, 0.9722, -0.821, 0.0, -1.5708, 0.022),
    0.35: (0.0, 1.4581, 1.1259, -0.7778, 0.0, -1.5708, 0.022),
    0.40: (0.0, 1.6482, 1.3125, -0.7743, 0.0, -1.5708, 0.022),
    0.45: (0.0, 1.8381, 1.5365, -0.8084, 0.0, -1.5708, 0.022),
    0.50: (0.0, 2.0396, 1.8138, -0.8842, 0.0, -1.5708, 0.022),
}
SO101_READY_X = 0.2258
READY_X = float(os.environ.get("YAM_READY_X", SO101_READY_X))
READY_POSE = READY_POSES[READY_X]
# The table's far edge moves out with the ready gripper; the near edge (behind the base) and the sides stay.
TABLE_X = (catch_roll.TABLE_X[0], catch_roll.TABLE_X[1] + READY_X - SO101_READY_X)
# Start noise per joint, uniform +-: half the SO-101's 0.15 rad on the three big joints (the YAM's links are about
# twice as long, so the gripper moves about as much), the same on the wrist, and the same fraction of the range on
# the finger.
START_NOISE = (0.075, 0.075, 0.075, 0.15, 0.15, 0.15, 0.003)
# The observed-joint-offset randomisation draws radians; on the finger (m) scale it to the same fraction of range
# (SO-101 gripper ~1.9 rad, YAM finger ~0.04 m).
FINGER_OFFSET_SCALE = 0.04 / 1.9
# Solver rows per world on Warp: the YAM's many finger geoms, its finger equality and friction rows peaked at 416 on
# the CPU backend under random actions with the ideal actuators (so101_reactive's 256 overflowed).
MAX_CONSTRAINT_ROWS_YAM = 640


def mjcf_bodies(path: Path) -> list[str]:
    return [body.get("name") for body in ET.parse(path).getroot().iter("body") if body.get("name")]


def mjcf_collision_bodies(path: Path) -> list[str]:
    """Bodies that hold at least one geom (contact properties can only be set on those)."""
    return [body.get("name") for body in ET.parse(path).getroot().iter("body") if body.find("geom") is not None]


def mjcf_joint_ranges(path: Path, joints: tuple[str, ...]) -> tuple[list[float], list[float]]:
    found = {j.get("name"): j.get("range") for j in ET.parse(path).getroot().iter("joint")}
    ranges = [tuple(float(v) for v in found[name].split()) for name in joints]
    return [r[0] for r in ranges], [r[1] for r in ranges]


def _robot_links(path: str | Path) -> list[str]:
    """URDF links, or an MJCF's bodies."""
    if ET.parse(path).getroot().tag == "mujoco":
        return mjcf_bodies(Path(path))
    return urdf_links(path)


cpu_backend.urdf_links = _robot_links
catch_roll.GRIPPER_BODIES = FINGER_BODIES
catch_roll.TABLE_X = TABLE_X
reactive.TABLE_X = TABLE_X
reactive.READY_GRIPPER_XY = (READY_X, 0.0)


def scene_file() -> Path:
    """The reactive table scene, with the table's far edge at TABLE_X[1] (the scene itself when unchanged)."""
    if READY_X == SO101_READY_X:
        return ARM_TABLETOP_REACTIVE
    centre, half = (TABLE_X[0] + TABLE_X[1]) / 2, (TABLE_X[1] - TABLE_X[0]) / 2
    text, count = re.subn(
        r'<geom name="table" type="box" pos="[^"]*" size="[^"]*"',
        f'<geom name="table" type="box" pos="{centre:.4f} 0 -0.02" size="{half:.4f} 0.32 0.02"',
        ARM_TABLETOP_REACTIVE.read_text(),
    )
    if count != 1:
        raise ValueError("the reactive scene's table geom has changed; update scene_file")
    path = Path(tempfile.gettempdir()) / f"yam_tip_table_{TABLE_X[1]:.4f}.xml"
    path.write_text(text)
    return path


def yam_robot(actuators: str = "real", self_collision: bool = True) -> RobotSpec:
    if actuators not in ACTUATOR_SETS:
        raise ValueError(f"actuators must be one of {ACTUATOR_SETS}, got {actuators!r}")
    return RobotSpec(
        urdf=YAM_MJCF,
        actuators=load_actuators(HERE / f"actuators_{actuators}.toml", list(JOINTS)),
        self_collision=self_collision,
    )


class YamReactive(So101Reactive):
    instruction = So101Reactive.instruction
    mirror_joint_signs = (-1.0, 1.0, 1.0, -1.0, 1.0, -1.0, 1.0)  # unused: the reactive task doesn't mirror

    def __init__(
        self,
        actuators: str = "real",
        max_episode_steps: int = 150,
        *,
        self_collision: bool = True,
        spawn: SpawnConfig | dict | None = None,
        reward: RewardConfig | dict | None = None,
        randomisation: RandomisationConfig | dict | None = None,
        scenarios: ScenarioConfig | dict | None = None,
        **overrides,
    ):
        # So101CatchRoll's and So101Reactive's construction, with the YAM in place of the SO-101.
        self.scenarios = _config(ScenarioConfig, scenarios, overrides)
        self.spawn = _config(SpawnConfig, spawn, overrides)
        self.reward_config = _config(RewardConfig, reward, overrides)
        self.randomisation = _config(RandomisationConfig, randomisation, overrides)
        if overrides:
            raise TypeError(f"Unexpected arguments: {', '.join(overrides)}")
        if self.randomisation.servo_response_scale:
            raise ValueError("the YAM's actuators have no fitted response stage to scale: servo_response_scale = 0")
        self.actuator_set = actuators
        robot = yam_robot(actuators, self_collision)
        self.scene = SceneSpec(
            name=f"yam_reactive:{actuators}",
            assets={"mjcf": scene_file()},
            actuated_joints=JOINTS,
            frames=(GRIPPER_FRAME,),
            bodies=BODIES,
            cameras=("front", "top"),
            physics_dt=0.005,
            decimation=4,
            robot=robot,
            max_constraint_rows=MAX_CONSTRAINT_ROWS_YAM,
        )
        lower, upper = mjcf_joint_ranges(YAM_MJCF, JOINTS)
        lower_t, upper_t = torch.tensor(lower), torch.tensor(upper)
        self.joint_middle, self.joint_half_range = (upper_t + lower_t) / 2, (upper_t - lower_t) / 2
        self.joint_lower, self.joint_upper = lower_t, upper_t
        self.max_episode_steps = max_episode_steps
        self.spawn_bearing = math.radians(self.spawn.spawn_bearing_deg)
        control_dt = self.scene.physics_dt * self.scene.decimation
        self.object_delay_steps = tuple(round(t / control_dt) for t in self.randomisation.object_delay)
        self.robot_links = tuple(mjcf_collision_bodies(YAM_MJCF))

    def _start_arm(self, sim: Sim, env_ids: Int[Tensor, " num_ids"], rng: torch.Generator) -> None:
        noise = (torch.rand(len(env_ids), self.num_joints, generator=rng) * 2 - 1) * torch.tensor(START_NOISE)
        start = (torch.tensor(READY_POSE) + noise).clamp(self.joint_lower, self.joint_upper).to(sim.device)
        sim.set_joint_state(env_ids, start, torch.zeros_like(start))
        self.previous_action[env_ids] = sim.action_of(start)
        self.approach_potential[env_ids] = math.nan

    def _randomise(self, sim: Sim, env_ids: Int[Tensor, " num_ids"], rng: torch.Generator) -> None:
        super()._randomise(sim, env_ids, rng)
        self.observed_joint_offset[env_ids, -1] *= FINGER_OFFSET_SCALE
