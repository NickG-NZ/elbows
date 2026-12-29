"""Compare nominal playback, teacher, warm start and final PPO from reset on identical pulls."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import torch
from cord_policy import ShutterActor, episode
from cord_shutter import Trial, apply_catch, nominal, run
from cord_trials import MAX_IMPACT, MAX_LOAD, measure, pair

TEST_START = 41000


def policy(path: Path) -> ShutterActor:
    actor = ShutterActor()
    actor.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
    return actor.eval()


def baseline(trial, scripted=False):
    trace, tick = run(trial, delay=0 if scripted else None)
    ref = nominal(trial)
    commands = ref.clone()
    if scripted and tick is not None:
        apply_catch(commands, tick)
    result = measure(trace)
    result["deviation"] = (commands - ref).abs().max().item()
    return commands, result


def slam(outcome):
    return outcome["impact"] is not None and abs(outcome["impact"]) > MAX_IMPACT


def comparison(result, quiet, replay):
    """Exclude an unnecessary detour and require an actual hard impact in the replay."""
    diverted = quiet["touched"] or quiet["deviation"] > 0.10
    verified = result["success"] and result["caught"] and quiet["success"] and not diverted and slam(replay)
    return {"ordinary": result, "soft": quiet, "replay": replay, "diverted": diverted, "verified": verified}


def evaluate(job):
    seed, folder = job
    ordinary, soft = pair(seed)
    record = {"seed": seed, "trial": asdict(soft)}
    for name in ("nominal", "scripted", "warm", "final"):
        if name in ("nominal", "scripted"):
            _, result = baseline(ordinary, name == "scripted")
            commands, quiet = baseline(soft, name == "scripted")
        else:
            actor = policy(folder / f"{name}.pt")
            _, _, result = episode(ordinary, actor)
            _, commands, quiet = episode(soft, actor)
        # If quiet actions are identical to the reference, the nominal trial is the replay.
        if quiet["deviation"] == 0:
            replay = result if name == "nominal" else record["nominal"]["ordinary"]
        else:
            actions = iter(commands)
            replay = measure(run(ordinary, control=lambda *_, actions=actions: next(actions))[0])
        record[name] = comparison(result, quiet, replay)
    return record


def summarize(records):
    summary = {}
    for name in ("nominal", "scripted", "warm", "final"):
        rows = [r[name] for r in records]
        ordinary = [row["ordinary"] for row in rows]
        summary[name] = {
            "pairs": len(rows),
            "ordinary_success": sum(x["success"] for x in ordinary),
            "ordinary_gentle": sum(x["gentle"] for x in ordinary),
            "ordinary_caught": sum(x["caught"] for x in ordinary),
            "ordinary_overload": sum(x["load"] > MAX_LOAD for x in ordinary),
            "ordinary_slam": sum(slam(x) for x in ordinary),
            "soft_success": sum(row["soft"]["success"] for row in rows),
            "soft_diverted": sum(row["diverted"] for row in rows),
            "verified": sum(row["verified"] for row in rows),
        }
    return summary


@torch.no_grad()
def timing_sweep(folder: Path):
    """Post-training sensitivity check on fixed development cases. Never save modified weights."""
    torch.set_num_threads(1)
    actor = policy(folder / "final.pt")
    original = actor.center.item()
    for damping in (4.2, 4.6, 5.0, 5.4, 5.8, 6.2):
        for center in (original, 0.215, 0.200, 0.190):
            actor.center.fill_(center)
            for brake in (None, 30.0):
                x, u, result = episode(Trial(damping=damping, brake=brake), actor)
                detour = (u - x[:, :6]).abs().amax(-1).gt(0.1).nonzero()
                yield {
                    "damping": damping,
                    "center": center,
                    "brake": brake,
                    "detour_tick": int(detour[0, 0]) if len(detour) else None,
                    **result,
                }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--pairs", type=int, default=48)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--timing", action="store_true", help="Run only the fixed timing sweep")
    args = parser.parse_args()
    if args.timing:
        with (args.folder / "timing.jsonl").open("w") as log:
            for row in timing_sweep(args.folder):
                print(json.dumps(row, allow_nan=False), file=log, flush=True)
        return
    if not 1 <= args.pairs <= 10000 or args.workers < 1:
        parser.error("Use 1–10000 held-out pairs and at least one worker")
    jobs = [(TEST_START + i, args.folder) for i in range(args.pairs)]
    records = []
    with (
        ProcessPoolExecutor(args.workers, initializer=torch.set_num_threads, initargs=(1,)) as pool,
        (args.folder / "evaluation.jsonl").open("w") as log,
    ):
        for result in pool.map(evaluate, jobs):
            print(json.dumps(result, allow_nan=False), file=log, flush=True)
            records.append(result)
            if len(records) % 8 == 0:
                print(len(records), summarize(records)["final"], flush=True)
    report = json.dumps(summarize(records), indent=2)
    (args.folder / "summary.json").write_text(report + "\n")
    print(report)


if __name__ == "__main__":
    main()
