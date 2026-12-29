"""Collect full, successful teacher episodes for the shared SO-101 actor, on fold zero only."""

import argparse
import json
from contextlib import closing, nullcontext
from dataclasses import asdict
from pathlib import Path

import torch
from carry import PARAMETERS, CarryPolicy, world
from carry_actor import OBS_DIM, Actor
from carry_unified import UnifiedActor
from composition import Pair, matrix, scenarios
from composition_cylinder import overhead_transfer
from composition_fixture_demos import brace_drawer, door_actions
from composition_policy import CARRY_DIM, STATE_DIM, CompositionActor
from composition_ppo import cases, counts, quiet_replay, run_policy
from elbows_sim.tasks.so101_tracking import MOTION_DIM
from torch import Tensor, nn


def accepted(pair: Pair, outcomes: dict[str, Tensor], replay_protected: Tensor) -> Tensor:
    """Require a clean matched start and reject passive saves. Controls can succeed independently."""
    valid = outcomes["joint"].clone()
    if "unsafe_release" in outcomes:
        valid &= ~outcomes["unsafe_release"]
    results = valid.view(len(cases(pair)), -1)
    results[0] &= results[-1] & ~replay_protected
    if pair.event != "tip":
        results[0] &= results[1]  # Require the opposite intent on this exact launch too.
    return valid


@torch.no_grad()
def collect_teacher(
    pair: Pair, seed: int, count: int, expert: nn.Module | None, *, overhead: str | None = None
) -> tuple[dict, dict]:
    if pair not in matrix(0, "train"):
        raise ValueError("Demonstrations are restricted to the training pairs of fold 0")
    if overhead and pair.payload != "cylinder":
        raise ValueError("Only cylinder demonstrations use the overhead reference")
    batch = scenarios(pair, count, seed, overhead=overhead)
    plan, trials, crossing = batch
    door = None
    if pair.task == "door":
        assert crossing is not None
        door = door_actions(plan[:, :count], trials.tick[:count], -crossing.delta[:count, 1].sign())
    if pair.payload == "cylinder":
        reference = plan if overhead else overhead_transfer(plan)
        controller = CarryPolicy(torch.zeros(plan.size(1), PARAMETERS), plan[0], torch.zeros(plan.size(1)))
    elif expert is None:
        raise ValueError("Expected a teacher for this task")
    samples = torch.empty(*plan.shape[:2], STATE_DIM + 6)

    def record(tick: int, obs: Tensor) -> Tensor:
        if mapper is not None:
            command = controller.servo(reference[tick], obs[:, MOTION_DIM : MOTION_DIM + 6])
            # Restore the plan wrist roll as the open gripper withdraws.
            if not overhead and tick >= 629:
                command[:, 4] = plan[-1, :, 4]
            action = mapper.action_of(command).clamp(-1, 1)
        else:
            assert expert is not None
            action = expert(obs).clamp(-1, 1)
        if door is not None:
            block, reach, pull, resume = door
            active = action[:count].lerp(block[tick], reach[tick, :, None])
            action[:count] = active.lerp(pull[tick], resume[tick, :, None])
        elif pair.task == "drawer":
            action[:count] = brace_drawer(action[:count], tick - trials.tick[:count])
        samples[tick] = torch.cat([obs, action], dim=1)
        return action

    with closing(world(1)) if pair.payload == "cylinder" else nullcontext() as mapper:
        outcomes = run_policy(pair, batch, seed, record, perturb_carry=bool(overhead))
    replay_protected = torch.zeros(count, dtype=torch.bool)
    if outcomes["joint"][:count].any():
        replay_protected = quiet_replay(
            pair, seed, samples[:, -count:, STATE_DIM:], overhead=overhead, perturb_carry=bool(overhead)
        )

    valid = accepted(pair, outcomes, replay_protected)
    if overhead:
        # This demonstrator only follows a plan. Never label an incidental block as a rescue.
        valid[:count] = False
    row = dict(
        overhead=overhead,
        **asdict(pair),
        seed=seed,
        count=count,
        outcomes=counts(pair, outcomes),
        kept=valid.view(-1, count).sum(1).tolist(),
        incidental=int((replay_protected & outcomes["joint"][:count]).sum()),
    )
    data = {
        "pair": asdict(pair),
        "overhead": overhead,
        "seed": seed,
        "count": count,
        "indices": valid.nonzero().flatten(),
        "launch": trials.tick[valid],
        "samples": samples[:, valid].contiguous(),
    }
    return data, row


class Teacher(nn.Module):
    """An offline expert. Only the recorded observation and six commands go to the student."""

    def __init__(self, pair: Pair, args: argparse.Namespace):
        super().__init__()
        self.pair = pair
        if pair.payload:
            self.model = UnifiedActor(rotation=True)
            self.model.load_state_dict(torch.load(args.carry, map_location="cpu", weights_only=True))
        elif pair.task == "general" and pair.event != "tip":
            self.model = Actor()
            self.model.load_state_dict(torch.load(args.reach, map_location="cpu", weights_only=True))
        else:
            self.model = CompositionActor.from_tracker(args.tracker)

    def forward(self, obs: Tensor) -> Tensor:
        if self.pair.payload:
            return self.model(obs[:, :CARRY_DIM])
        if self.pair.task == "general" and self.pair.event != "tip":
            return self.model(obs[:, :OBS_DIM])
        return self.model(obs)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--tracker", type=Path)
    parser.add_argument("--reach", type=Path)
    parser.add_argument("--carry", type=Path)
    parser.add_argument("--group", choices=("general", "door", "drawer", "box", "cylinder"), required=True)
    parser.add_argument(
        "--overhead", choices=("low", "high"), help="Use the perturbed overhead plan for cylinder controls"
    )
    parser.add_argument("--seed", type=int, default=24000)
    parser.add_argument("--count", type=int, default=6)
    args = parser.parse_args()
    if args.overhead and args.group != "cylinder":
        parser.error("--overhead applies only to cylinder controls")
    if args.group == "box" and not args.carry:
        parser.error("Box demonstrations require --carry")
    if args.group in ("door", "drawer", "general") and not args.tracker:
        parser.error("This group requires --tracker")
    if args.group == "general" and not args.reach:
        parser.error("General interception requires --reach")
    torch.set_num_threads(1)
    args.out.mkdir(exist_ok=True, parents=True)
    for i, pair in enumerate(matrix(0, "train")):
        if (pair.payload or pair.task) != args.group:
            continue
        path = args.out / f"{args.group}-{pair.event}-{args.seed}.pt"
        if path.exists():
            raise FileExistsError(path)
        expert = None if pair.payload == "cylinder" else Teacher(pair, args).eval()
        data, row = collect_teacher(pair, args.seed + i, args.count, expert, overhead=args.overhead)
        print(pair, row["kept"], "incidental", row["incidental"], flush=True)
        path.with_suffix(".json").write_text(json.dumps(row, indent=2) + "\n")
        torch.save(data, path)


if __name__ == "__main__":
    main()
