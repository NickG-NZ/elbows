"""Shared surroundings (floor, lights, cameras, mount sites) that robots are placed into."""

from pathlib import Path

HERE = Path(__file__).parent
ARM_TABLETOP = HERE / "arm_tabletop.xml"  # floor, light, front/top cameras, `robot_mount` site for URDF arms
ARM_TABLETOP_PICK = HERE / "arm_tabletop_pick.xml"  # table, a red cube and a blue plate, front camera facing the arm
ARM_TABLETOP_ROLL = HERE / "arm_tabletop_roll.xml"  # finite table and a free cylinder `object` that can roll off it
ARM_TABLETOP_REACTIVE = HERE / "arm_tabletop_reactive.xml"  # the roll table with a free cylinder, box and sphere

__all__ = ["ARM_TABLETOP", "ARM_TABLETOP_PICK", "ARM_TABLETOP_REACTIVE", "ARM_TABLETOP_ROLL"]
