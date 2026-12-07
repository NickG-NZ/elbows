"""Run FLUX 3 Action on SO-101 observations through robotd. Defaults to dry-run."""

import time
from collections import deque

import numpy as np

from elbows_learn.deploy.chunk_node import ChunkPolicy, HistoryObservations, JointMapping
from elbows_learn.deploy.chunk_node import main as run_node
from elbows_learn.deploy.flux.client import CAMERAS, FPS, HISTORY, JOINTS, FluxClient, visual_pair
from elbows_rt import ImageFrame, JointState, Node

Sample = tuple[JointState, dict[str, ImageFrame]]
TICK_NS = round(1e9 / FPS)


class FluxObservations(HistoryObservations):
    """Retain recent robotd samples, including the command active at each measured state."""

    def __init__(self, node: Node, cameras: dict[str, str]) -> None:
        super().__init__(node, cameras)
        self.samples: deque[Sample] = deque()

    def poll(self) -> None:
        super().poll()
        if self.state is None or self.frames.keys() != self.cameras.keys():
            return
        stamp = self.state.stamp_ns
        if self.samples and stamp <= self.samples[-1][0].stamp_ns:
            return
        self.samples.append((self.state, dict(self.frames)))
        while self.samples[0][0].stamp_ns < stamp - HISTORY * TICK_NS:
            self.samples.popleft()

    def window(self) -> list[Sample]:
        newest = self.samples[-1][0].stamp_ns
        window = []
        for tick in reversed(range(HISTORY)):
            target = newest - tick * TICK_NS
            sample = min(self.samples, key=lambda item: abs(item[0].stamp_ns - target))
            if abs(sample[0].stamp_ns - target) > TICK_NS // 2:
                return []
            window.append(sample)
        return window

    def snapshot(self, max_age_ns: int, max_skew_ns: int) -> tuple[JointState, dict[str, ImageFrame], int]:
        # Cold start and operator confirmation can leave a gap. Refill from live topics.
        deadline = time.monotonic() + 1
        while True:
            super().snapshot(max_age_ns, max_skew_ns)
            window = self.window()
            if window:
                for sample, frames in window:
                    stamps = [sample.stamp_ns, *(frame.stamp_ns for frame in frames.values())]
                    if max(stamps) - min(stamps) > max_skew_ns:
                        break
                else:
                    # Return the same synchronized newest sample that anchors the action chunk.
                    return sample, frames, min(stamps)
            if time.monotonic() >= deadline:
                raise ValueError("could not collect eight synchronized FLUX observations at 30 Hz")
            time.sleep(0.004)

    def make_request(self, mapping: JointMapping, frames: dict[str, ImageFrame], task: str, frequency: float) -> dict:
        if frequency != FPS:
            raise ValueError("FLUX SO-101 requires 30 Hz")
        window = self.window()
        return {
            "images": {slot: visual_pair(window[0][1][slot].rgb, frames[slot].rgb) for slot in CAMERAS},
            "state": np.stack([mapping.to_model(sample.q_meas) for sample, _ in window]),
            "command_history": np.stack([mapping.to_model(sample.q_cmd) for sample, _ in window]),
            "task": task,
        }


def initial_request(
    state: JointState, frames: dict[str, ImageFrame], model_state: np.ndarray, config: dict, task: str, frequency: float
) -> dict:
    """Single-observation callers start a new episode, as in upstream's offline inference."""
    initial = np.repeat(model_state[None], HISTORY, axis=0)
    return {
        "images": {k: visual_pair(f.rgb, f.rgb) for k, f in frames.items()},
        "state": initial,
        "command_history": initial,
        "task": task,
    }


FLUX = ChunkPolicy(
    name="flux",
    label="FLUX",
    joints=JOINTS,
    cameras=frozenset(CAMERAS),
    frequency=FPS,
    connect=FluxClient,
    request=initial_request,
    observations_type=FluxObservations,
    state_bounds={"gripper": (0, 100)},
)


def main() -> None:
    run_node(FLUX, __doc__)


if __name__ == "__main__":
    main()
