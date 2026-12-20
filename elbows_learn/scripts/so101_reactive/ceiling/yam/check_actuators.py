"""Step responses of the YAM's actuator sets at the task's 5 ms physics step: from the ready pose, each joint in turn
is commanded 0.4 rad further (the finger 1 cm) and held for 1 s. Prints the time to 90%, overshoot, peak speed and
whether the joint settles (a stiff loop that's unstable at this step shows as growing oscillation or NaN).

    PYTHONPATH=elbows_learn/scripts/so101_reactive/ceiling/yam uv run python .../check_actuators.py
"""

from __future__ import annotations

import numpy as np
import torch
from yam_tip.task import ACTUATOR_SETS, JOINTS, READY_POSE, YamReactive

from elbows_sim import make_sim


def main() -> None:
    for actuators in ACTUATOR_SETS:
        task = YamReactive(actuators)
        sim = make_sim("mujoco", task.scene, 1, torch.device("cpu"))
        print(f"--- {actuators}")
        for joint, name in enumerate(JOINTS):
            start = torch.tensor([READY_POSE])
            sim.set_joint_state(torch.tensor([0]), start, torch.zeros_like(start))
            target = start.clone()
            step_size = 0.01 if name == "left_finger" else 0.4
            target[0, joint] += step_size if joint != 1 else -step_size
            sim.set_action(sim.action_of(start))
            for _ in range(50):  # settle at the start
                sim.step()
            begin = sim.joint_pos()[0, joint].item()
            sim.set_action(sim.action_of(target))
            positions, speeds = [], []
            for _ in range(50):  # 1 s at 50 Hz (4 physics steps each)
                sim.step()
                positions.append(sim.joint_pos()[0, joint].item())
                speeds.append(abs(sim.joint_vel()[0, joint].item()))
            travel = (np.array(positions) - begin) / (target[0, joint].item() - begin)
            reached = np.nonzero(travel >= 0.9)[0]
            t90 = f"{(reached[0] + 1) * 20} ms" if len(reached) else "never"
            tail = travel[-10:]
            settled = np.isfinite(travel).all() and np.ptp(tail) < 0.02
            print(
                f"{name:12s} t90 {t90:>8s} overshoot {100 * (travel.max() - 1):6.1f}% final {travel[-1]:.3f} "
                f"peak speed {max(speeds):6.2f} settled {settled}"
            )


if __name__ == "__main__":
    main()
