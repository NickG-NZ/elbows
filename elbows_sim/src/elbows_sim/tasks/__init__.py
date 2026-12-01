"""Tasks: what the robot should do. Registered by name in `registry.py`."""

from .reach import Reach
from .registry import TASKS
from .so101_dance import So101Dance
from .so101_pose import So101Pose

__all__ = ["TASKS", "Reach", "So101Dance", "So101Pose"]
