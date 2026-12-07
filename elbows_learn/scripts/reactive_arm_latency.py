"""CPU batch-one compute timing with synthetic 128x128 RGB input and cached planner references."""

from time import perf_counter_ns

import numpy as np
import torch
from elbows_learn.reactive.policy import ReactiveArmPolicy


@torch.inference_mode()
def main() -> None:
    torch.manual_seed(17)
    torch.set_num_threads(1)
    policy = ReactiveArmPolicy().eval()
    frames = torch.rand(32, 1, 3, 128, 128)
    reference = policy.encode_frames(torch.rand(1, 4, 3, 128, 128))
    commands = torch.zeros(1, 4, 6)
    state = torch.zeros(1, 6)
    ages = torch.tensor([[1 / 30, 0]])
    times = torch.arange(4)[None, :] / 30
    for mode, video, joints in [("video", reference, None), ("joints", None, commands), ("both", reference, commands)]:
        elapsed = []
        prev = policy.encode_frames(frames[:1])
        target = state
        for tick in range(550):
            image = frames[tick % len(frames)].unsqueeze(0)
            start = perf_counter_ns()
            current = policy.encode_frames(image)
            target = policy(torch.cat([prev, current], dim=1), state, target, ages, times, video, joints)
            duration_ms = (perf_counter_ns() - start) / 1e6
            if tick >= 50:
                elapsed.append(duration_ms)
            prev = current
        assert target.shape == state.shape and torch.isfinite(target).all()
        p50, p95, p99 = np.percentile(elapsed, [50, 95, 99])
        print(f"{mode:6s}  p50 {p50:.2f} ms  p95 {p95:.2f} ms  p99 {p99:.2f} ms")


if __name__ == "__main__":
    main()
