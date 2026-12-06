"""G0.5 on the robot's host: cameras and joint state in, action-chunk plans out through robotd.

Run with --setup and --task; default is observation/inference only. --execute requires a verified
joint mapping and explicit confirmation. Never enables robotd. Settings: [policies.g05] in the rig's
setup.toml; the shared node behavior is in `elbows_learn.deploy.chunk_node`.
"""

from __future__ import annotations

import numpy as np

from elbows_learn.deploy.chunk_node import ChunkPolicy
from elbows_learn.deploy.chunk_node import main as run_node
from elbows_learn.deploy.g05.protocol import PolicyClient
from elbows_rt import ImageFrame, JointState

# Joint ordering expected by the G0.5 SO-101 policy (not necessarily robotd order).
# Upstream _MOTOR_NAMES and state/action packing:
# https://github.com/OpenGalaxea/GalaxeaVLA/blob/89f2322b4ad016e192437adc1a2c253b05bab246/experiments/so100/so100_policy_client.py#L182-L186
JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]


def connect(url: str, timeout: float) -> PolicyClient:
    return PolicyClient(url, timeout=timeout)


def inference_request(
    state: JointState,
    frames: dict[str, ImageFrame],
    model_state: np.ndarray,
    config: dict,
    task: str,
    frequency: float,
) -> dict:
    """Pack one observation; G0.5 takes CHW images and zero-pads the camera slots this rig lacks."""
    images = {slot: np.ascontiguousarray(frame.rgb.transpose(2, 0, 1)) for slot, frame in frames.items()}
    for slot in config.get("zero_camera_slots", ["wrist_left"]):
        if slot in images:
            raise ValueError("cannot zero-pad a physical camera")
        images[slot] = np.zeros((3, 480, 640), dtype=np.uint8)
    return {
        "images": images,
        "state": {"right_arm": model_state},
        "task": task,
        "embodiment_type": "so100",
        "frequency": frequency,
    }


G05 = ChunkPolicy(
    name="g05",
    label="G0.5",
    joints=JOINTS,
    cameras=frozenset({"exterior", "wrist_right"}),
    frequency=15,
    connect=connect,
    request=inference_request,
    # The gripper is 0..100 between its calibrated endpoints; a hand-moved one can travel beyond them.
    state_bounds={"gripper": (0, 100)},
)


def main() -> None:
    run_node(G05, __doc__)


if __name__ == "__main__":
    main()
