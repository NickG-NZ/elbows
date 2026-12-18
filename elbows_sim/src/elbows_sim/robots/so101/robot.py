"""SO-101 arm with XLeRobot soft-fin jaws by default, or a caller-supplied URDF.

    so101_robot()                          # six-joint follower with the desk rig's jaws
    so101_robot(STOCK_URDF)                # upstream rigid-jaw follower
    so101_robot("path/to/so101_6dof.urdf") # e.g. with a forearm roll; joints are read from the file

What the URDF doesn't say lives in TOML files in this folder: `actuators.toml` (STS3215 servos on every
joint) and `hard_stops.toml`. A modified arm uses the stock files, or its own:

    so101_robot(urdf, actuators="~/Documents/so101-6dof/actuators.toml")
"""

from __future__ import annotations

from pathlib import Path

from ...core.spec import BodyCamera, RobotSpec
from ...formats.actuators import load_actuators
from ...formats.limits import load_hard_stops
from ...formats.urdf import urdf_joints

HERE = Path(__file__).parent
STOCK_URDF = HERE / "upstream" / "so101_new_calib.urdf"
SOFT_FIN_URDF = HERE / "soft_fin" / "so101_soft_fin.urdf"
STOCK_ACTUATORS = HERE / "actuators.toml"
STOCK_HARD_STOPS = HERE / "hard_stops.toml"
# A camera beside the jaws, looking along them (tilted 20 degrees toward them) so both tips enter the bottom of the
# image, as in SO-101 datasets' wrist views. In gripper_link's frame the tips are about 10 cm along -z and the jaws
# open along x; the camera sits 4.5 cm off along +y, and the image's up is +y.
WRIST_CAMERA = BodyCamera(
    name="wrist", body="gripper_link", pos=(0.005, 0.045, -0.01), quat=(0.9848, -0.1736, 0.0, 0.0), fovy=80.0
)


def actuator_file(actuators: str | Path | None) -> Path:
    """The actuator file: the stock one, a path, or the name of a file in this folder."""
    if actuators is None:
        return STOCK_ACTUATORS
    path = Path(actuators).expanduser()
    if not path.exists() and (HERE / path).is_file():
        return HERE / path
    return path


def so101_robot(
    urdf: str | Path | None = None,
    actuators: str | Path | None = None,
    hard_stops: str | Path | None = STOCK_HARD_STOPS,
    self_collision: bool = True,
    clip_commands_to_stops: bool = False,
    wrist_camera: bool = False,
) -> RobotSpec:
    """`actuators`: the robot's actuator file (default: the stock STS3215s), or the name of one in this folder
    (e.g. "actuators_robotd.toml": the limits robotd and the configured servos add). The stock hard stops are
    applied to the joints the URDF has, so they also fit modified arms that keep the stock wrist.
    `clip_commands_to_stops`: see RobotSpec (off: actions map onto the URDF limits, as policies expect).
    `wrist_camera`: add `WRIST_CAMERA`, rendered as camera "wrist" (the stock gripper's link names)."""
    path = Path(urdf).expanduser().resolve() if urdf else SOFT_FIN_URDF
    if not path.is_file():
        raise FileNotFoundError(path)
    joints = [j.name for j in urdf_joints(path)]
    stops = load_hard_stops(Path(hard_stops).expanduser()) if hard_stops else {}
    return RobotSpec(
        urdf=path,
        actuators=load_actuators(actuator_file(actuators), joints),
        hard_stops={j: s for j, s in stops.items() if j in joints},
        self_collision=self_collision,
        clip_commands_to_stops=clip_commands_to_stops,
        cameras=(WRIST_CAMERA,) if wrist_camera else (),
    )
