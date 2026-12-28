"""Clone safe block transfers, then compare unassisted policies on matched MuJoCo episodes."""

import argparse
import json
from collections.abc import Callable
from pathlib import Path

import torch
from carry import RELEASE, CarryPolicy, Trials, rollout, score
from carry_actor import OBS_DIM, SOURCE, CarryInputs, PayloadActor
from carry_clone import fit_payload
from carry_search import launches
from elbows_sim.core.sim import Sim
from grip_search import request_plans
from torch import Tensor

CASES = ("push", "open_at_push", "open_on_descent", "wobble", "still")
TRAIN_SEED = 26101
EVAL_SEED = 31001
FIT_SEED = 101


def scenarios(seed: int, count: int) -> tuple[Trials, Tensor]:
    """The same launches in all five cases. Only the two conflict plans change the jaw request."""
    pushes = launches(seed, count)
    plans = request_plans(pushes, seed + 1)
    speed = torch.cat((pushes.speed.repeat(3), 0.52 * pushes.speed, torch.zeros_like(pushes.speed)))
    trials = Trials(pushes.tick.repeat(len(CASES)), speed)
    return trials, torch.cat((plans, plans[:, :count].repeat(1, 2, 1)), dim=1)


def teacher(plan: Tensor) -> CarryPolicy:
    saved = json.loads(Path(__file__).with_name("carry_policy.json").read_text())
    n = plan.size(1)
    return CarryPolicy(torch.tensor(saved["weights"]).expand(n, -1), plan[0], torch.full((n,), saved["grip_gain"]))


def demonstration_targets(plan: Tensor) -> Tensor:
    """Lower a little further in the teacher only. The actor always sees the original plan."""
    # Ramp during the 65-tick descent, hold through release, undo over the 60-tick withdrawal.
    tick = torch.arange(len(plan))[:, None]
    down = (tick - (RELEASE - 73)) / 65
    up = (RELEASE + 105 - tick) / 60
    targets = plan.clone()
    targets[:, :, 3] += 0.05 * torch.minimum(down, up).clamp(0, 1)
    return targets


def run(
    trials: Trials,
    plan: Tensor,
    actor: Callable[[Tensor], Tensor] | None,
    *,
    collect: bool = False,
    rotation: bool = False,
) -> tuple[dict[str, Tensor], Tensor | None]:
    """Without an actor, run the original pilot or collect demonstrations with a deeper handoff."""
    if collect and actor is not None:
        raise ValueError("Collect demonstrations with the teacher alone")
    inputs = CarryInputs(plan, rotation=rotation)
    expert = teacher(plan) if actor is None else None
    targets = demonstration_targets(plan) if collect else plan
    samples = []

    def act(tick: int, sim: Sim, support: Tensor) -> tuple[Tensor, Tensor]:
        obs = inputs.observe(tick, sim, support)
        if actor is None:
            assert expert is not None
            command, _ = expert(targets[tick], sim.joint_pos(), sim.body_state("post"), sim.body_state("block")[:, 2])
            action = sim.action_of(command)
            if collect:
                samples.append(torch.cat((obs, action), dim=1))
        else:
            action = actor(obs).clamp(-1, 1)
        inputs.previous_action = action
        return action, sim.target_of(action)[:, 0] - plan[tick, :, 0]

    result = score(trials, rollout(trials, plan, act))
    return result, torch.stack(samples) if collect else None


def counts(result: dict[str, Tensor]) -> dict[str, list[int]]:
    return {k: v.view(len(CASES), -1).sum(1).tolist() for k, v in result.items() if v.dtype == torch.bool}


def motion_probe(actor: PayloadActor, seed: int, count: int) -> dict[str, int | float]:
    """Paired ordinary carries with live vs undisturbed post observations. Both receive the real push."""
    pushes = launches(seed, count)
    trials = Trials(pushes.tick.repeat(3), torch.cat((pushes.speed.repeat(2), torch.zeros_like(pushes.speed))))
    plan = request_plans(pushes, seed + 1)[:, :count].repeat(1, 3, 1)
    inputs = CarryInputs(plan)
    deltas = []

    def act(tick: int, sim: Sim, support: Tensor) -> tuple[Tensor, Tensor]:
        # The third group supplies an untouched post, including its natural settling after reset.
        # Substitute before computing the relative position, axis and rate history.
        post = sim.body_state("post").clone()
        post[count : 2 * count] = post[2 * count :]
        obs = inputs.observe(tick, sim, support, post=post)
        action = actor(obs).clamp(-1, 1)
        inputs.previous_action = action
        live, masked, _ = action.chunk(3)
        deltas.append((live - masked).abs().amax(1))
        return action, sim.target_of(action)[:, 0] - plan[tick, :, 0]

    result = score(trials, rollout(trials, plan, act))
    before = torch.arange(len(plan))[:, None] < pushes.tick
    touched = result["forearm"] | result["jaw_on_post"] | ~result["clean_contacts"]
    live, masked, _ = result["success"].chunk(3)
    return {
        "reference_contacts": int(touched[2 * count :].sum()),
        "pre_push_max_action_delta": float(torch.stack(deltas)[before].max()),
        "both": int((live & masked).sum()),
        "live_only": int((live & ~masked).sum()),
        "masked_only": int((masked & ~live).sum()),
        "neither": int((~live & ~masked).sum()),
    }


def train(output: Path, source: Path, count: int, steps: int, jitter: bool) -> PayloadActor:
    if not source.is_file():
        raise FileNotFoundError(f"Pass --source with a goal-conditioned reach actor checkpoint. Missing {source}")
    result, samples = run(*scenarios(TRAIN_SEED, count), None, collect=True)
    assert samples is not None
    # A safe delivery after a failed brace teaches the policy to keep protecting the payload.
    safe = result["delivery"]
    if not safe.any():
        raise RuntimeError("No safe deliveries to imitate")
    demos = samples[:, safe].flatten(0, 1)
    print("Demonstrations", counts(result), "retained steps", len(demos), flush=True)
    torch.manual_seed(FIT_SEED)
    actor = PayloadActor.from_reach(source)
    fit_payload(actor, demos, steps=steps, seed=FIT_SEED, jitter=jitter)
    torch.save(actor.state_dict(), output / "warm.pt")
    metadata = {
        "source": str(source),
        "fit_seed": FIT_SEED,
        "train_seed": TRAIN_SEED,
        "count": count,
        "cases": CASES,
        "steps": steps,
        "jitter": jitter,
        "teacher": counts(result),
        "retained_steps": len(demos),
    }
    (output / "train.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return actor


def evaluate(output: Path, actor: PayloadActor, seed: int, count: int) -> None:
    """Compare the candidate, its original reach weights and the original teacher on identical inputs."""
    trials, plan = scenarios(seed, count)
    actor.eval()

    def reach_only(obs: Tensor) -> Tensor:
        return actor(obs[:, :OBS_DIM])

    metrics = {}
    print("Cases", CASES, flush=True)
    for name, policy in (("warm", actor), ("reach", reach_only), ("pilot", None)):
        result, _ = run(trials, plan, policy)
        metrics[name] = result
        print(name, counts(result), flush=True)
    torch.save(
        {"seed": seed, "cases": CASES, "tick": trials.tick, "speed": trials.speed, "metrics": metrics},
        output / "evaluation.pt",
    )
    summary = {"seed": seed, "count": count, "cases": CASES, **{k: counts(v) for k, v in metrics.items()}}
    summary["motion_probe"] = motion_probe(actor, seed, count)
    print("Motion probe", summary["motion_probe"], flush=True)
    (output / "evaluation.json").write_text(json.dumps(summary, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--train", action="store_true", help="Collect demonstrations and fit the payload MLP")
    mode.add_argument("--checkpoint", type=Path, help="Evaluate an existing warm.pt without training")
    parser.add_argument("--source", type=Path, default=SOURCE, help="Original reach actor for --train")
    parser.add_argument("--train-count", type=int, default=24)
    parser.add_argument("--steps", type=int, default=7200)
    parser.add_argument("--no-jitter", action="store_true", help="Train on clean inputs alone")
    parser.add_argument("--count", type=int, default=32)
    parser.add_argument("--seed", type=int, default=EVAL_SEED)
    args = parser.parse_args()
    if min(args.train_count, args.steps, args.count) <= 0:
        parser.error("Counts and steps must be positive")
    if args.seed == TRAIN_SEED:
        parser.error("Evaluation needs a different launch seed from the demonstrations")
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    if args.train:
        actor = train(args.output, args.source, args.train_count, args.steps, not args.no_jitter)
    else:
        actor = PayloadActor()
        actor.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=True))
    evaluate(args.output, actor, args.seed, args.count)


if __name__ == "__main__":
    main()
