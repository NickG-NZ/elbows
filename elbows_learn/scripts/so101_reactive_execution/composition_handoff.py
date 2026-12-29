"""Test recovery after an oracle prefix on one early box carry. This is outside the scored benchmark."""

import argparse
import json
from pathlib import Path

import torch
from carry import transfer
from carry_setdown import early_roll, scripted_roll
from composition import Pair, measure
from composition_policy import CompositionActor
from composition_ppo import run_policy
from torch import Tensor

PAIR = Pair("pick_place", "roll", "box")
# Sweep withdrawal first, then placement, approach, contact and reset.
HANDOFFS = (710, 700, 695, 690, 685, 680, 675, 670, 640, 610, 590, 510, 405, 335, 245, 210, 185, 158, 0)


def successful_prefix() -> Tensor:
    """Skip the 22-tick wait after closing again so withdrawal meets the composition deadline."""
    crossing = early_roll()
    plan = transfer()[:, None].repeat(1, len(crossing.trials.tick), 1)
    script = scripted_roll(record=True, regrasp_hold=0)
    metrics = measure(PAIR, plan, crossing.trials, crossing, script)
    if not metrics["joint"].all() or not metrics["upright_delivery"][0]:
        raise RuntimeError("Expected a safe stop with upright redelivery and all three controls")
    return script["action"]


def probe(actor: CompositionActor, actions: Tensor, start: int) -> dict[str, Tensor]:
    """Expose only the unmodified nominal plan, even while replaying the scripted prefix."""
    crossing = early_roll()
    plan = transfer()[:, None].repeat(1, len(crossing.trials.tick), 1)
    if not 0 <= start <= len(plan) or actions.shape != plan.shape:
        raise ValueError("Invalid scripted handoff")

    def act(tick: int, obs: Tensor) -> Tensor:
        return actions[tick] if tick < start else actor(obs)

    return run_policy(PAIR, (plan, crossing.trials, crossing), 0, act)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    actions = successful_prefix()
    cfg = json.loads((args.run / "config.json").read_text())
    actor = CompositionActor(wide=cfg.get("wide", False), reach=bool(cfg.get("reach"))).eval()
    for file in ("initial.pt", "final.pt"):
        actor.load_state_dict(torch.load(args.run / file, map_location="cpu", weights_only=True))
        for start in (len(actions), *HANDOFFS):
            result = probe(actor, actions, start)
            stop = {k: v[0].item() for k, v in result.items()}
            print(
                json.dumps({"policy": file, "start": start, "stop": stop, "controls": result["joint"][1:].tolist()}),
                flush=True,
            )


if __name__ == "__main__":
    main()
