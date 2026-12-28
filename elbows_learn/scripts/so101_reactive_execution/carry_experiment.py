"""Train the mixed carry policy and run unassisted, matched CPU MuJoCo tests."""

import argparse
import json
from pathlib import Path

import torch
from carry_brake import BRAKE_CASES, brake_trials, response
from carry_choice import CHOICE_EVENTS, CHOICE_SEED, collect_choices, fit_choice
from carry_crossing import CASES, CHECKPOINT, EVENTS, crossings, outcomes, run
from carry_mixed import MixedActor
from carry_mixed_data import TRAIN_SEED, collect, early_crossings, lift_crossings
from carry_mixed_train import FIT_SEED, warm_start
from carry_policy_search import SEARCH_SEED
from carry_recovery import stop_trials
from carry_transfer import CASES as TIP_CASES
from carry_transfer import EVAL_SEED as TIP_SEED
from carry_transfer import run as tip_run
from carry_transfer import scenarios
from carry_unified import UnifiedActor
from torch import Tensor

EARLY_SEED = 75113
CROSSING_SEED = 41201
SUITES = (*CHOICE_EVENTS, "tip", "brake")


@torch.no_grad()
def evaluate(
    actor: MixedActor | UnifiedActor, event: str, output: Path, count: int, record: bool, seed: int | None = None
) -> dict[str, object]:
    if isinstance(actor, MixedActor):
        actor.reset()
    actor.eval()
    rotation = isinstance(actor, UnifiedActor) and actor.rotation is not None
    if event == "tip":
        seed = TIP_SEED if seed is None else seed
        cases = TIP_CASES
        metrics, _ = tip_run(*scenarios(seed, count), actor, rotation=rotation)
        trace = None
    else:
        cases = CASES
        if event == "early_stop":
            seed = EARLY_SEED if seed is None else seed
            batch = stop_trials(seed, count)
            cases = ("stop",)
        elif event == "brake":
            seed = EARLY_SEED if seed is None else seed
            batch = brake_trials(seed, count)
            cases = BRAKE_CASES
        elif event in ("early", "early_diagonal"):
            seed = EARLY_SEED if seed is None else seed
            batch = early_crossings(seed, count, "roll" if event == "early" else "diagonal")
        elif event == "lift":
            seed = EARLY_SEED if seed is None else seed
            batch = lift_crossings(seed, count)
        else:
            seed = CROSSING_SEED if seed is None else seed
            batch = crossings(event, seed, count)
        decisions = []

        def act(obs: Tensor) -> Tensor:
            action = actor(obs)
            if isinstance(actor, MixedActor):
                assert actor.committed is not None
                decisions.append(actor.committed.flatten())
            return action

        trace = run(batch, act, record=record or event == "brake", rotation=rotation)
        metrics = outcomes(batch, trace, stop_only=event == "early_stop")
        if decisions:
            committed = torch.stack(decisions)
            metrics["interrupted"] = committed.any(0)
            metrics["anticipated"] = (committed & (torch.arange(len(trace["post"]))[:, None] < batch.trials.tick)).any(
                0
            )
            if record:
                trace["committed"] = committed
        if record:
            trace["launch"] = batch.trials.tick
            if batch.brake_tick is not None:
                trace["brake"] = batch.brake_tick

    result = {k: v.view(len(cases), count).sum(1).tolist() for k, v in metrics.items() if v.dtype == torch.bool}
    summary: dict[str, object] = {"seed": seed, "starts": count, "cases": cases, **result}
    if event == "brake":
        assert trace is not None
        fork = response(batch, trace, metrics)
        fork["upright_cancelled"] = fork["cancelled"] & metrics["upright_delivery"][2 * count : 3 * count]
        fork["upright_stop_and_cancel"] = fork["upright_cancelled"] & metrics["upright_success"][:count]
        metrics.update(fork)
        for name in ("cancelled", "stop_and_cancel", "upright_cancelled", "upright_stop_and_cancel"):
            summary[name] = int(fork[name].sum())
    if event not in ("tip", "early_stop"):
        summary["stop_and_pass"] = int(metrics["success"].view(len(cases), count)[:2].all(0).sum())
    torch.save({"metrics": metrics, "trace": trace if record else None}, output / f"{event}.pt")
    (output / f"{event}.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(event, json.dumps(summary), flush=True)
    return summary


def train(output: Path, source: Path, seed: int) -> MixedActor:
    data = output / "data"
    data.mkdir(exist_ok=True)
    for name in (*EVENTS, "tip", "early"):
        collect(data, name, 12 if name == "early" else 6)
    actor = warm_start(data, output, 16000, source=source, fit_seed=seed)
    for event in CHOICE_EVENTS:
        count = {"early": 24, "early_diagonal": 8, "lift": 8}.get(event, 4)
        collect_choices(actor.eval(), output, event, count)
    fit_choice(actor, data, output)
    config = {"source": str(source), "fit_seed": seed, "demonstrations": TRAIN_SEED, "choices": CHOICE_SEED}
    (output / "train.json").write_text(json.dumps(config, indent=2) + "\n")
    return actor


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--train", action="store_true")
    mode.add_argument("--checkpoint", type=Path)
    parser.add_argument("--source", type=Path, default=CHECKPOINT)
    parser.add_argument("--fit-seed", type=int, default=FIT_SEED)
    parser.add_argument("--event", choices=(*SUITES, "early_stop"))
    parser.add_argument("--count", type=int)
    parser.add_argument("--seed", type=int, help="Override the benchmark seeds for a new evaluation")
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    if args.seed in (CHOICE_SEED, TRAIN_SEED, SEARCH_SEED):
        parser.error("Use an evaluation seed distinct from training")
    if args.count is not None and args.count < 1:
        parser.error("Use at least one start")
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    if args.train:
        actor = train(args.output, args.source, args.fit_seed)
    else:
        weights = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        actor = UnifiedActor(rotation="rotation.weight" in weights) if "history.0.weight" in weights else MixedActor()
        actor.load_state_dict(weights)
    for event in (args.event,) if args.event else SUITES:
        count = args.count or (32 if event == "tip" else 16)
        evaluate(actor, event, args.output, count, args.record, args.seed)


if __name__ == "__main__":
    main()
