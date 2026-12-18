"""evaluate() averages every env's episodes in order, not whichever finish first."""

import torch
from elbows_sim.core.env import StepResult, VecEnv
from elbows_sim.evaluate import evaluate


class AlternatingLengths(VecEnv):
    """Env 0's episodes fail after one step; env 1's succeed after three."""

    num_envs = 2
    device = torch.device("cpu")

    def __init__(self):
        self.t = 0

    def reset(self, seed=None):
        self.t = 0
        return {"policy": torch.zeros(2, 1)}

    def step(self, action):
        self.t += 1
        ended = torch.tensor([True, self.t % 3 == 0])
        ids = ended.nonzero().squeeze(-1)
        success = torch.tensor([0.0, 1.0])[ids]
        info = {"episode": {"return": success.clone(), "success": success}}
        zero = torch.zeros(2, dtype=torch.bool)
        return StepResult({"policy": torch.zeros(2, 1)}, torch.zeros(2), ended, zero, info)

    def render(self, camera=None, env_ids=None, **kw):
        raise NotImplementedError


class Still:
    def act(self, obs):
        return torch.zeros(2, 1)

    def reset(self, env_ids=None):
        pass


def test_short_episodes_do_not_crowd_out_long_ones():
    stats, _ = evaluate(AlternatingLengths(), Still(), episodes=2)
    assert stats["success"] == 0.5  # one episode from each env, though env 0 finished two first
    stats, _ = evaluate(AlternatingLengths(), Still(), episodes=4)
    assert stats["success"] == 0.5  # two rounds: two of each
