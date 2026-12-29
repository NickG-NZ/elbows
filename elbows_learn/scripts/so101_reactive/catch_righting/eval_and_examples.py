"""Deterministic evaluation for `catch_righting` on 2,048 starts (`tip` 50%, `wobble` 25%, `still` 25%),
reporting per-scenario & per-shape catch/recovery metrics and writing diverse `examples.json` configs."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import task as cr_task
from train import load_policy

VISIBLE_SEED = 20261221


def _pick_examples(
    snapshot: dict[str, torch.Tensor | None],
    outcome: dict[str, torch.Tensor],
    seed: int,
    per_bucket: int = 3,
) -> dict:
    """Select diverse successful examples across (mid-air catch, floor recovery, untouched wobble, untouched still)
    and across all 5 shapes so rendering showcases every behavior immediately after training."""
    scenario = outcome["scenario"].long().cpu()
    shape = outcome["shape"].long().cpu()
    succ = outcome["success"].cpu() > 0.5
    caught = outcome["caught_midair"].cpu() > 0.5
    recov = outcome["recovered_floor"].cpu() > 0.5
    half_extents = snapshot["half_extents"]
    obj_state = snapshot["object_state"]
    assert half_extents is not None and obj_state is not None

    buckets = (
        ("tip_caught", (scenario == cr_task.TIP) & caught),
        ("tip_recovered", (scenario == cr_task.TIP) & recov),
        ("wobble", (scenario == cr_task.WOBBLE) & succ),
        ("still", (scenario == cr_task.STILL) & succ),
    )

    episodes: list[dict] = []
    counts: dict[str, dict[str, int]] = {}
    for bucket_name, bmask in buckets:
        counts[bucket_name] = {}
        for sh_idx, sh_name in enumerate(cr_task.RIGHT_SHAPES):
            cands = (bmask & (shape == sh_idx)).nonzero().squeeze(-1).tolist()
            variants = cr_task.SHAPE_BODY_IDS[sh_idx]
            if len(variants) > 1 and per_bucket >= len(variants):
                body_idx_t = snapshot["body_idx"]
                assert body_idx_t is not None
                chosen: list[int] = []
                for v in variants:
                    vcands = [i for i in cands if int(body_idx_t[i].item()) == v]
                    if vcands:
                        vcands.sort(key=lambda i: (math.atan2(float(obj_state[i, 1]), float(obj_state[i, 0])), i))
                        chosen.append(vcands[len(vcands) // 2])
                if len(chosen) < per_bucket:
                    rem = [i for i in cands if i not in chosen]
                    chosen.extend(rem[: per_bucket - len(chosen)])
            else:
                cands.sort(key=lambda i: (float(half_extents[i, 2]), float(half_extents[i, 0]), i))
                if len(cands) <= per_bucket:
                    chosen = cands
                elif per_bucket <= 1:
                    chosen = cands[:per_bucket]
                else:
                    step = (len(cands) - 1) / (per_bucket - 1)
                    chosen = [cands[round(k * step)] for k in range(per_bucket)]
            counts[bucket_name][sh_name] = len(chosen)
            for env_id in chosen:
                ep_out = {
                    "bucket": bucket_name,
                    "success": float(outcome["success"][env_id].item()),
                    "caught_midair": float(outcome["caught_midair"][env_id].item()),
                    "recovered_floor": float(outcome["recovered_floor"][env_id].item()),
                    "standing_free": float(outcome["standing_free"][env_id].item()),
                    "touched": float(outcome["touched"][env_id].item()),
                    "final_tilt_deg": float(outcome["final_tilt_deg"][env_id].item()),
                    "max_tilt_deg": float(outcome["max_tilt_deg"][env_id].item()),
                    "length": int(outcome["length"][env_id].item()),
                }
                episodes.append(cr_task.extract_episode_config(snapshot, env_id, outcome=ep_out))

    return {
        "task": "so101-catch-righting",
        "eval_seed": seed,
        "eval_episodes": int(shape.numel()),
        "counts": counts,
        "episodes": episodes,
    }


@torch.no_grad()
def evaluate(
    policy,
    *,
    episodes: int = 2048,
    seed: int = VISIBLE_SEED,
    save_examples_path: Path | None = None,
    backend: str | None = None,
) -> dict[str, float]:
    env = cr_task.make_env(episodes, seed, cr_task.eval_task_kwargs(), backend=backend)
    snapshot = None
    if save_examples_path is not None:
        obs, snapshot = cr_task.reset_and_record(env, seed)
    else:
        obs = env.reset(seed=seed)
    policy.reset(torch.arange(episodes, device=env.device))
    done = torch.zeros(episodes, dtype=torch.bool, device=env.device)
    keys = (
        "success",
        "upright_success",
        "standing_free",
        "caught_midair",
        "recovered_floor",
        "ever_fell_flat",
        "propped_upright",
        "fell_off",
        "touched",
        "false_intervention",
        "scenario",
        "shape",
        "final_tilt_deg",
        "max_tilt_deg",
        "length",
    )
    outcome = {k: torch.zeros(episodes, device=env.device) for k in keys}
    while not bool(done.all()):
        res = env.step(policy.act(obs["policy"]).clamp(-1, 1))
        obs = res.obs
        ended = (res.terminated | res.truncated).nonzero().squeeze(-1)
        if len(ended):
            ep = res.info["episode"]
            first = ~done[ended]
            for k, vals in outcome.items():
                vals[ended[first]] = ep[k][first].to(env.device).float()
            done[ended] = True
            policy.reset(ended)
    env.close()

    if save_examples_path is not None and snapshot is not None:
        payload = _pick_examples(snapshot, outcome, seed)
        save_examples_path.write_text(json.dumps(payload, indent=2) + "\n")

    sc = outcome["scenario"].long()
    sh = outcome["shape"].long()
    tip_m = sc == cr_task.TIP
    wob_m = sc == cr_task.WOBBLE
    stl_m = sc == cr_task.STILL
    harm_m = wob_m | stl_m

    stats: dict[str, float] = {}
    stats["tip_score"] = 100.0 * outcome["success"][tip_m].mean().item() if bool(tip_m.any()) else 0.0
    stats["tip_caught_midair"] = 100.0 * outcome["caught_midair"][tip_m].mean().item() if bool(tip_m.any()) else 0.0
    stats["tip_recovered_floor"] = 100.0 * outcome["recovered_floor"][tip_m].mean().item() if bool(tip_m.any()) else 0.0
    stats["tip_standing_free"] = 100.0 * outcome["standing_free"][tip_m].mean().item() if bool(tip_m.any()) else 0.0
    stats["tip_fell_off"] = 100.0 * outcome["fell_off"][tip_m].mean().item() if bool(tip_m.any()) else 0.0
    stats["wobble_score"] = 100.0 * outcome["success"][wob_m].mean().item() if bool(wob_m.any()) else 0.0
    stats["still_score"] = 100.0 * outcome["success"][stl_m].mean().item() if bool(stl_m.any()) else 0.0
    stats["false_intervention"] = 100.0 * outcome["touched"][harm_m].mean().item() if bool(harm_m.any()) else 0.0
    stats["catch_righting_score"] = (stats["tip_score"] + stats["wobble_score"] + stats["still_score"]) / 3.0

    for idx, name in enumerate(cr_task.RIGHT_SHAPES):
        tm = tip_m & (sh == idx)
        stats[f"tip_{name}_score"] = 100.0 * outcome["success"][tm].mean().item() if bool(tm.any()) else 0.0
        stats[f"tip_{name}_midair"] = 100.0 * outcome["caught_midair"][tm].mean().item() if bool(tm.any()) else 0.0
        stats[f"tip_{name}_recov"] = 100.0 * outcome["recovered_floor"][tm].mean().item() if bool(tm.any()) else 0.0
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--policy", type=Path, default=Path(os.environ.get("AR_OUT_DIR", "artifacts")) / "policy.pt")
    parser.add_argument("--episodes", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=VISIBLE_SEED)
    parser.add_argument("--examples-out", type=Path, default=None)
    parser.add_argument("--backend", choices=["mjwarp", "mujoco"], default=None)
    args = parser.parse_args()

    ex_out = args.examples_out or (args.policy.parent / "examples.json")
    dev = torch.device("cpu") if args.backend == "mujoco" else cr_task.device()
    policy = load_policy(str(args.policy), dev)
    stats = evaluate(policy, episodes=args.episodes, seed=args.seed, save_examples_path=ex_out, backend=args.backend)
    for k, v in stats.items():
        print(f"METRIC {k}={v:.3f}")
    print("RESULT " + json.dumps(stats))


if __name__ == "__main__":
    main()
