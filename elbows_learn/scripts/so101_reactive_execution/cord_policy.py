"""A causal, single-intervention temporal filter with full-arm feedback at 50 Hz."""

import torch
from cord_shutter import Trial, run
from cord_trials import measure
from elbows_learn.rl.ppo import mlp
from torch import Tensor, nn

# One rail descent per episode. The history of running maxima retains the onset
# of a rapid descent through the slower lowering and withdrawal.
LAGS = 256
CURRENT = 6 + 6 + 6 + 2  # nominal target, joint error, velocity, rail displacement and speed
OBS = CURRENT + LAGS + 1


def windows(peaks: Tensor) -> Tensor:
    return nn.functional.pad(peaks, (LAGS, 0)).unfold(-1, LAGS + 1, 1)


class ShutterActor(nn.Module):
    """One Gaussian mean in joint radians. No script, event flag or plan clock at inference."""

    def __init__(self):
        super().__init__()
        self.center = nn.Parameter(torch.zeros(()))
        self.kernel = nn.Parameter(torch.zeros(LAGS, 6))
        self.feedback = mlp(CURRENT, (64, 32), 6, 0.0, nn.SiLU)

    def weights(self, history: Tensor) -> Tensor:
        # A smooth increase in activation distributes weight across adjacent lags.
        return torch.sigmoid((history - self.center) / 0.006).diff(dim=-1)

    def forward(self, obs: Tensor) -> Tensor:
        w = self.weights(obs[:, CURRENT:])
        command = (1 - w.sum(-1, keepdim=True)) * obs[:, :6] + w @ self.kernel
        return command + 0.1 * self.feedback(obs[:, :CURRENT])

    @torch.no_grad()
    def fit(self, examples: dict) -> float:
        """Fit onset from first changed commands and motor weights by regularised regression."""
        if not examples:
            raise ValueError("No verified shutter demonstrations")
        active, quiet, plan, targets = map(torch.stack, zip(*examples.values(), strict=True))
        changed = (targets - plan).abs().amax(-1) > 1e-5
        first = changed.int().argmax(-1)
        rows = torch.arange(len(first))
        low = torch.maximum(quiet.amax(), active[rows, first - 1].amax())
        high = active[rows, first].amin()
        self.center.copy_((low + high) / 2)
        w = self.weights(windows(torch.cat((active, quiet)))).flatten(0, 1).double()
        ref = plan.repeat(2, 1, 1).flatten(0, 1).double()
        target = torch.cat((targets, plan)).flatten(0, 1).double()
        y = target - (1 - w.sum(-1, keepdim=True)) * ref
        # Penalise curvature between adjacent taps during initialisation only.
        eye = torch.eye(LAGS, dtype=w.dtype)
        smooth = eye.diff(n=2, dim=0)
        gram = w.T @ w + len(examples) * (0.05 * smooth.T @ smooth + 1e-6 * eye)
        self.kernel.copy_(torch.linalg.solve(gram, w.T @ y))
        return (w @ self.kernel.double() - y).square().mean().sqrt().item()


@torch.no_grad()
def episode(trial: Trial, actor: ShutterActor, noise: Tensor | None = None, capture=None):
    """Record pre-action observations and raw Gaussian actions, before servo saturation."""
    history = torch.zeros(LAGS + 1)
    observations = []
    actions = []

    def act(sim, ref, displacement, speed):
        nonlocal history
        history = history.roll(-1)
        history[-1] = max(float(history[-2]), float(speed))
        rail = ref.new_tensor([displacement, speed])
        obs = torch.cat((ref, sim.joint_pos()[0] - ref, sim.joint_vel()[0], rail, history))
        command = actor(obs[None])[0]
        if noise is not None:
            command = command + noise[len(actions)]
        observations.append(obs)
        actions.append(command)
        return command

    data, _ = run(trial, control=act, capture=capture)
    x, u = torch.stack(observations), torch.stack(actions)
    metrics = measure(data)
    metrics["deviation"] = (u - x[:, :6]).abs().max().item()
    return x, u, metrics
