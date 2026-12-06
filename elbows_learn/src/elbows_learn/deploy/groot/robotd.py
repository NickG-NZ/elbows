"""GR00T N1.7 on the robot's host: cameras and joint state in, action-chunk plans out through robotd.

Run with --setup and --task; default is observation/inference only. --execute requires a verified
joint mapping and explicit confirmation. Never enables robotd. Settings: [policies.groot] in the
rig's setup.toml; the shared node behavior is in `elbows_learn.deploy.chunk_node`.
"""

from __future__ import annotations

import numpy as np

from elbows_learn.deploy.chunk_node import ChunkPolicy
from elbows_learn.deploy.chunk_node import main as run_node
from elbows_learn.deploy.protocol import ChunkClient
from elbows_rt import ImageFrame, JointState

# The checkpoint's state/action order: LeRobot so101_follower's, as in upstream
# examples/SO100/modality.json (single_arm = first five, gripper = last).
JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
CAMERAS = frozenset({"front", "wrist"})


class GrootClient(ChunkClient):
    """Chunk client that checks the server serves this joint order and these cameras."""

    def __init__(self, url: str, timeout: float = 30):
        super().__init__(url, action_key="joints", joint_count=len(JOINTS), timeout=timeout)
        try:
            if self.metadata.get("joints") != JOINTS or set(self.metadata.get("cameras", ())) != CAMERAS:
                raise ValueError(f"server serves a different model: {self.metadata}")
        except BaseException:
            self.close()
            raise


def connect(url: str, timeout: float) -> GrootClient:
    return GrootClient(url, timeout=timeout)


def inference_request(
    state: JointState,
    frames: dict[str, ImageFrame],
    model_state: np.ndarray,
    config: dict,
    task: str,
    frequency: float,
) -> dict:
    """Pack one observation: HWC RGB images by camera role, model-space state and the instruction."""
    return {
        "images": {slot: np.ascontiguousarray(frame.rgb) for slot, frame in frames.items()},
        "state": np.asarray(model_state, dtype=np.float32),
        "task": task,
    }


GROOT = ChunkPolicy(
    name="groot",
    label="GR00T",
    joints=JOINTS,
    cameras=CAMERAS,
    # Its SO-101 training datasets were recorded at 30 fps.
    frequency=30,
    connect=connect,
    request=inference_request,
    # Training data's gripper spans about -6..98 (LeRobot's 0..100 between calibrated endpoints).
    state_bounds={"gripper": (0, 100)},
)


def main() -> None:
    run_node(GROOT, __doc__)


if __name__ == "__main__":
    main()
