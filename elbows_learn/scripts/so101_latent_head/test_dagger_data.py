import dagger_collect as collector
import numpy as np
import pytest
import torch
from varied_bc import HISTORY, HORIZONS


def test_recovery_windows_keep_rollout_context_and_expert_labels(monkeypatch):
    class Replay:
        def joint_pos(self):
            return torch.full((1, 6), float(self.tick))

        def render(self, *args, **kwargs):
            return torch.full((1, 2, 2, 3), self.tick, dtype=torch.uint8)

        def action_of(self, action):
            return action

        def set_action(self, action):
            self.action = action

        def step(self):
            self.tick += 1

        def frame_pos(self, name):
            return torch.zeros(1, 3)

    sim = Replay()
    monkeypatch.setattr(collector, "environment", lambda _: (sim, None, None, None))
    monkeypatch.setattr(collector, "reset_case", lambda sim, case: setattr(sim, "tick", 0))
    prefix = [np.full(6, -10 - i) for i in range(10)]
    rows = [{"command": np.full(6, 100 + i), "q_before": np.full(6, 10 + i)} for i in range(120)]
    case = {"objects": {"brick": [0.2, 0, 0]}, "target": "brick"}
    out = collector.windows(case, prefix, rows, 10, np.zeros(3))
    assert np.all(out["first"] == 0) and np.all(out["live"][0] == 10)
    np.testing.assert_array_equal(out["robot"][0, :, 0], 10 + np.asarray(HISTORY))
    np.testing.assert_array_equal(out["robot"][0, :, 6], [-12, -16, -19])
    np.testing.assert_array_equal(out["delta"][0, :, 0], 100 + np.asarray(HORIZONS) - 10)
    assert out["ticks"][0] == 10 and out["ticks"][-1] == 129 and len(set(out["ticks"])) == collector.WINDOWS
    with pytest.raises(ValueError, match="Learner actions"):
        collector.windows(case, prefix, rows, 9, np.zeros(3))
