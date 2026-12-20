"""Tasks by name, as recipes and the command line give them. Register a new task here."""

from ..core.task import Task
from .reach import Reach
from .so101_catch_roll import So101CatchRoll
from .so101_dance import So101Dance
from .so101_pose import So101Pose
from .so101_reactive import So101Reactive
from .so101_reactive_execution import So101ReactiveExecution
from .so101_tracking import So101Tracking

TASKS: dict[str, type[Task]] = {
    "reach": Reach,
    "so101_catch_roll": So101CatchRoll,
    "so101_dance": So101Dance,
    "so101_pose": So101Pose,
    "so101_reactive": So101Reactive,
    "so101_reactive_execution": So101ReactiveExecution,
    "so101_tracking": So101Tracking,
}
