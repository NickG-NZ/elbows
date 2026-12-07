"""Show a chunk policy's mapped joint state live, to check its [policies.<name>.mapping] on the rig.

Read-only: subscribes to robotd's state and never publishes plans or calls robotd services other
than `describe`. Run robotd Disabled (torque off), move each joint by hand and compare the model
values with the poses the model was trained on. Reached through the policy command's
--show-mapping flag, for example `elbows-groot --setup hardware/setups/so101 --show-mapping`.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import TextIO

import numpy as np

from elbows_learn.deploy.chunk_node import ChunkPolicy, JointMapping, clock_ns, load_setup
from elbows_rt import Node

REFRESH_HZ = 10
CLEAR_SCREEN = "\x1b[H\x1b[J"


def unclipped_model_state(mapping: JointMapping, radians: np.ndarray) -> np.ndarray:
    """Model-space values before the policy's state bounds clip them, so out-of-range readings show."""
    return mapping.order.to_policy(radians) * mapping.scale + mapping.offset


class MappingTable:
    """Robot and model values per joint, side by side in degrees, with changes since the view started."""

    def __init__(self, mapping: JointMapping) -> None:
        self.mapping = mapping
        count = len(mapping.model_joints)
        self.lowest = np.full(count, np.inf)
        self.highest = np.full(count, -np.inf)
        self.start_robot: np.ndarray | None = None
        self.start_model: np.ndarray | None = None

    def render(self, radians: np.ndarray, header: str) -> str:
        """Map one measurement (robotd joint order) and tabulate it in model joint order."""
        robot_degrees = np.degrees(self.mapping.order.to_policy(radians))
        model_values = unclipped_model_state(self.mapping, radians)
        if self.start_robot is None or self.start_model is None:
            self.start_robot = robot_degrees
            self.start_model = model_values
        self.lowest = np.minimum(self.lowest, model_values)
        self.highest = np.maximum(self.highest, model_values)
        robot_change = robot_degrees - self.start_robot
        model_change = model_values - self.start_model
        lines = [
            header,
            "robot: robotd's position in degrees. model: the policy's state value (its training units).",
            "change: since this view started. min/max: model values seen since then.",
            "",
            f"{'joint':<16}{'robot':>9}{'model':>9}{'robot change':>15}{'model change':>15}{'min':>9}{'max':>9}",
        ]
        for index, joint in enumerate(self.mapping.model_joints):
            bounds = self.mapping.state_bounds.get(joint)
            outside = bounds is not None and not bounds[0] <= model_values[index] <= bounds[1]
            lines.append(
                f"{joint:<16}{robot_degrees[index]:>9.1f}{model_values[index]:>9.1f}"
                f"{robot_change[index]:>+15.1f}{model_change[index]:>+15.1f}"
                f"{self.lowest[index]:>9.1f}{self.highest[index]:>9.1f}"
                + (f"  outside {bounds[0]:g}..{bounds[1]:g}; clipped for inference" if outside else "")
            )
        return "\n".join(lines)


def show_mapping(setup: Path, robot: str, policy: ChunkPolicy, *, out: TextIO = sys.stdout) -> None:
    """Redraw the mapped state until interrupted."""
    config = load_setup(setup, policy)[0]
    node = Node(robot, f"{policy.name}-mapping")
    description = node.call("describe")
    mapping = policy.mapping(config["mapping"]["scale"], config["mapping"]["offset"], description["joints"])
    verified = "verified" if config["mapping"].get("verified") is True else "NOT verified"
    states = node.subscriber("state")
    table = MappingTable(mapping)
    title = f"{policy.label} mapping [policies.{policy.name}.mapping], {verified}. Ctrl-C to stop."
    state = None
    while True:
        latest = states.latest()
        if latest is not None:
            state = latest
        if state is None:
            out.write(f"{CLEAR_SCREEN}{title}\n\nwaiting for robot state\n")
        else:
            age_s = (clock_ns() - state.stamp_ns) / 1e9
            header = f"{title}\nrobotd mode: {state.mode}, state age {age_s:.2f} s"
            out.write(CLEAR_SCREEN + table.render(np.asarray(state.q_meas, dtype=np.float64), header) + "\n")
        out.flush()
        time.sleep(1 / REFRESH_HZ)
