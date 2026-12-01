"""Python side of elbows_rt: talk to robotd from a policy or tool, locally or from another machine.

- `msgs`: robotd's messages (Plan, JointState, Status) and their wire codec.
- `client.Robot`: state in, plans out, and robotd's services, over Zenoh.
"""

from .client import DEFAULT_ENDPOINT, Robot, RobotError
from .msgs import JOINT_STATE, MAX_JOINTS, MAX_WAYPOINTS, PLAN, STATUS, Mode, decode, encode, make_plan

__all__ = [
    "DEFAULT_ENDPOINT",
    "JOINT_STATE",
    "MAX_JOINTS",
    "MAX_WAYPOINTS",
    "PLAN",
    "STATUS",
    "Mode",
    "Robot",
    "RobotError",
    "decode",
    "encode",
    "make_plan",
]
