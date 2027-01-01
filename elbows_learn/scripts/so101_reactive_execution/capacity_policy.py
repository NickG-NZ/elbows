"""One SO-101 actor for the composition benchmark and the cord pull."""

from pathlib import Path

import torch
from carry import HZ
from composition_policy import STATE_DIM, TRACK_DIM, CompositionActor
from cord_policy import LAGS
from cord_shutter import Trial, nominal, run
from cord_trials import measure
from elbows_learn.rl.ppo import mlp
from elbows_sim.tasks.so101_tracking import HISTORY, PREVIEW
from torch import Tensor, nn

WIDTHS = {
    "small": (256, 256, 128),
    "medium": (1024, 1024, 512, 512, 256),
    "large": (2048, 2048, 1024, 1024, 512, 512),
}
RAIL = 2 + LAGS + 1
RAIL_SCALE = 5.0
INPUT = STATE_DIM + RAIL
ROBOT = 64 + 64 + 18  # Frozen plan and history embeddings plus the latest proprioception.
ENVIRONMENT = INPUT - TRACK_DIM


class Feedback(nn.Module):
    """The same scene encoder and six outputs serve every task, without a task selector."""

    def __init__(self, size: str):
        super().__init__()
        self.scene = mlp(ENVIRONMENT, (128,), 128, 1.0, nn.SiLU)
        self.motor = mlp(ROBOT + 128, WIDTHS[size], 6, 0.0, nn.SiLU)

    def forward(self, features: Tensor) -> Tensor:
        robot, scene = features.split([ROBOT, ENVIRONMENT], dim=-1)
        return self.motor(torch.cat([robot, self.scene(scene)], dim=-1))


class SharedActor(CompositionActor):
    """The pretrained plan tracker is fixed. PPO updates the whole learned correction."""

    def __init__(self, size: str):
        super().__init__()
        self.feedback = Feedback(size)

    def encode(self, obs: Tensor) -> tuple[Tensor, Tensor]:
        if obs.size(-1) == STATE_DIM:
            obs = nn.functional.pad(obs, (0, RAIL))
        if obs.size(-1) != INPUT:
            raise ValueError("Expected composition state with optional rail measurements")
        return super().encode(obs)


def load(folder: Path, size: str, stage: str) -> SharedActor:
    actor = SharedActor(size)
    actor.load_state_dict(torch.load(folder / size / f"{stage}.pt", weights_only=True, map_location="cpu"))
    return actor.eval()


def preview(plan: Tensor) -> Tensor:
    """Use the same joint and velocity preview as CarryInputs, including the endpoint convention."""
    padded = torch.cat((plan[:1], plan, plan[-1:]))
    motion = torch.cat((plan, (padded[2:] - padded[:-2]) * (HZ / 2)), -1)
    ticks = torch.arange(len(plan))[:, None] + torch.tensor(PREVIEW)
    return motion[ticks.clamp_max(len(plan) - 1)].flatten(1)


def without_rail(obs: Tensor) -> Tensor:
    """Remove the entire rail stream, keeping the executed robot and plan history intact."""
    if obs.size(-1) != INPUT:
        raise ValueError("Expected a full observation with the rail channels")
    masked = obs.clone()
    masked[..., STATE_DIM:] = 0
    masked[..., STATE_DIM + 2] = -1  # The oldest running peak is always nonnegative when observed.
    return masked


@torch.no_grad()
def shutter(
    trial: Trial,
    *,
    actor=None,
    teacher: Tensor | None = None,
    noise: Tensor | None = None,
    reference=None,
    handoff_m: float | None = None,
    mask_rail: bool = False,
):
    """Live CPU MuJoCo rollout. An optional frozen prefix ends once at a measured displacement."""
    if (actor is None) == (teacher is None) or (noise is not None and teacher is not None):
        raise ValueError("Supply either a teacher trajectory or a live policy")
    if handoff_m is not None and (reference is None or actor is None or handoff_m <= 0):
        raise ValueError("A handoff requires a reference, a learner and a positive distance")
    plan = nominal(trial)
    policy_start = 0 if handoff_m is None else len(plan)
    motion = preview(plan)
    history = None
    previous = None
    peaks = torch.zeros(LAGS + 1)
    scene = torch.zeros(STATE_DIM - TRACK_DIM)
    observations, actions, commands = [], [], []
    device = next(actor.parameters()).device if actor is not None else None

    def control(sim, ref, distance, speed):
        nonlocal previous, history, peaks, policy_start
        tick = len(actions)
        q = sim.joint_pos()
        if previous is None:
            previous = sim.action_of(q)
        newest = torch.cat((q, sim.joint_vel(), previous), -1)
        history = newest.expand(HISTORY, -1) if history is None else torch.cat((newest, history[:-1]))
        peaks = peaks.roll(-1)
        peaks[-1] = max(float(peaks[-2]), float(speed))
        rail = ref.new_tensor([distance, speed])
        obs = torch.cat((motion[tick], history.flatten(), scene, RAIL_SCALE * rail, RAIL_SCALE * peaks))
        if mask_rail:
            obs = without_rail(obs)
        if teacher is not None:
            command = teacher[tick]
            action = sim.action_of(command[None])[0]
        else:
            if handoff_m is not None and tick < policy_start and distance >= handoff_m:
                policy_start = tick
            controller = reference if tick < policy_start else actor
            action = controller(obs[None].to(device))[0].cpu()
            if noise is not None and tick >= policy_start:
                action = action + noise[tick]
            command = sim.target_of(action.clamp(-1, 1)[None])[0]
        previous = action.clamp(-1, 1)[None]
        observations.append(obs)
        actions.append(action)
        commands.append(command)
        return command

    trace, _ = run(trial, control=control)
    result = measure(trace)
    if handoff_m is not None:
        result["policy_start"] = policy_start
    commands = torch.stack(commands)
    result["deviation"] = (commands - plan).abs().max().item()
    return torch.stack(observations), torch.stack(actions), commands, result
