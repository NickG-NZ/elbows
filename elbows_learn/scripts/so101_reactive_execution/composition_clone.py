"""Warm up one shared residual network on complete demonstrations before on-policy PPO."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import torch
from composition import Pair, matrix
from composition_policy import STATE_DIM, CompositionActor
from composition_ppo import cases
from torch import Tensor


def demonstrations(folder: Path, fold: int) -> tuple[list[Tensor], dict]:
    """Balance skills and controls. Give the short interruption a separate sampling group."""
    groups = defaultdict(list)
    files = {}
    cylinder_plans: set[str | None] = set()
    for path in sorted(folder.glob("*.pt")):
        data = torch.load(path, weights_only=True, map_location="cpu")
        pair = Pair(**data["pair"])
        if fold != 0 or pair not in matrix(fold, "train"):
            raise ValueError("Teacher data must be from the fold 0 training combinations")
        if pair.payload == "cylinder":
            route = data.get("overhead")
            if route not in (None, "low", "high"):
                raise ValueError("Unknown cylinder reference plan")
            cylinder_plans.add(route)
            if len(cylinder_plans) > 1:
                raise ValueError("Mixed cylinder reference plans in one training dataset")
        samples = data["samples"]
        indices = data["indices"]
        if samples.ndim != 3 or samples.shape[1:] != (len(indices), STATE_DIM + 6) or not samples.isfinite().all():
            raise ValueError("Expected finite pre-action observations and six actions")
        if indices.ndim != 1 or data["launch"].shape != indices.shape:
            raise ValueError("Expected one launch time for each trajectory")
        if (indices < 0).any() or (indices >= len(cases(pair)) * data["count"]).any():
            raise ValueError("Invalid demonstration index")
        active = indices < data["count"]
        family = pair.payload or pair.task
        if active.any():
            saved = samples[:, active]
            groups[family, "save"].append(saved.flatten(0, 1))
            launch = data["launch"][active]
            if (launch < 0).any() or (launch >= len(samples)).any():
                raise ValueError("Launch outside demonstration")
            age = torch.arange(len(samples))[:, None] - launch
            groups[family, "reaction"].append(saved[(age >= 0) & (age < 100)])
        if (~active).any():
            groups[family, "control"].append(samples[:, ~active].flatten(0, 1))
        files[path.name] = {
            "seed": data["seed"],
            "starts": data["count"],
            "active": int(active.sum()),
            "episodes": len(indices),
            "steps": samples.shape[0] * len(indices),
        }
    if not groups or not any(k[1] == "save" for k in groups):
        raise ValueError("Demonstrations need at least one actual rescue")
    batches = [torch.cat(values) for values in groups.values()]
    return batches, {
        "files": files,
        "overhead": next(iter(cylinder_plans), None),
        "sampling_groups": {"/".join(k): len(v) for k, v in zip(groups, batches, strict=True)},
    }


@torch.no_grad()
def cache(actor: CompositionActor, group: Tensor, *, retain: bool = False) -> Tensor:
    rows = []
    for block in group.split(2048):
        base, features = actor.encode(block[:, :STATE_DIM])
        target = actor.feedback(features) if retain else block[:, STATE_DIM:] - base
        rows.append(torch.cat([features, target], 1))
    return torch.cat(rows)


def family_draws(names: list[str]) -> list[int]:
    """Allocate an equal part of a 512-row batch to each family, then each group within it."""
    families = [name.split("/")[0] for name in names]
    sizes = Counter(families)
    return [max(1, 512 // len(sizes) // sizes[family]) for family in families]


def fit(
    actor: CompositionActor,
    groups: list[Tensor],
    steps: int,
    seed: int,
    *,
    retained: set[int] | None = None,
    draws: list[int] | None = None,
) -> None:
    """Only the shared feedback MLP trains. No specialist runs in the student."""
    rng = torch.Generator().manual_seed(seed)
    optimizer = torch.optim.Adam(actor.feedback.parameters(), lr=0.0004 if retained else 0.002)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=1e-5)
    # Cache the previous policy's actions before the first gradient step.
    retained = retained or set()
    cached = [cache(actor, g, retain=i in retained) for i, g in enumerate(groups)]
    draws = draws or [max(1, 512 // len(groups))] * len(groups)
    for i in range(1, steps + 1):
        batch = torch.cat([g[torch.randint(len(g), (n,), generator=rng)] for g, n in zip(cached, draws, strict=True)])
        error = actor.feedback(batch[:, :-6]) - batch[:, -6:]
        loss = error.square().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(actor.feedback.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        schedule.step()
        if i % 1000 == 0 or i == steps:
            print(i, "sampled action RMSE", loss.detach().sqrt().item(), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--data", type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--tracker", type=Path)
    source.add_argument("--retain", type=Path, help="Rehearse an earlier clone's actions on its original groups")
    parser.add_argument(
        "--balance-families",
        action="store_true",
        help="Equalise box, cylinder, general, door and drawer sampling during cloning",
    )
    parser.add_argument("--wide", action="store_true", help="Use a 256–128 feedback MLP with the same observations")
    parser.add_argument("--steps", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=141)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("Expected a positive number of cloning steps")
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    groups, metadata = demonstrations(args.data, 0)
    retained = set()
    if args.retain:
        previous = json.loads((args.retain / "config.json").read_text())
        if previous["fold"] != 0 or previous.get("wide", False) != args.wide:
            parser.error("Retained policy must have the same fold and width")
        if any(metadata["files"].get(k) != v for k, v in previous["files"].items()):
            parser.error("Include the original demonstration files in --data")
        old = previous["sampling_groups"]
        if any(metadata["sampling_groups"].get(k) != v for k, v in old.items()):
            parser.error("Only add new sampling groups when rehearsing")
        retained = {i for i, k in enumerate(metadata["sampling_groups"]) if k in old}
        if len(retained) == len(groups):
            parser.error("No new sampling groups")
        actor = CompositionActor(wide=args.wide)
        actor.load_state_dict(torch.load(args.retain / "warm.pt", map_location="cpu", weights_only=True))
    else:
        actor = CompositionActor.from_tracker(args.tracker, wide=args.wide)
    args.out.mkdir(parents=True)
    (args.out / "config.json").write_text(json.dumps({**vars(args), **metadata, "fold": 0}, default=str, indent=2))
    print(metadata["sampling_groups"], flush=True)
    draws = family_draws(list(metadata["sampling_groups"])) if args.balance_families else None
    fit(actor, groups, args.steps, args.seed, retained=retained, draws=draws)
    torch.save(actor.state_dict(), args.out / "warm.pt")


if __name__ == "__main__":
    main()
