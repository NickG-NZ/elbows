"""Summarise the YAM tip runs: success and fell by fall direction and height (mean over seeds), and a failure
breakdown from eval.py's per-episode records (and, if given, reachability.py's per-start results).

    uv run python elbows_learn/scripts/so101_reactive/ceiling/yam/analyze.py runs/ceiling/yam/v1 [REACHABLE.npy]

Failures (tip episodes that didn't succeed), by the robot's first contact with the object:
- no contact: never touched it (didn't get there in time, or didn't try);
- arm first: first contact more than 6 cm out from the object's surface to the gripper frame (the YAM's finger
  plates reach ~4.5 cm past it), i.e. a link other than the fingers hit it, on the way;
- gripper first: the fingers touched it first, and it still fell or didn't come to rest (knocked by the fingers,
  or not held by them).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ARM_CONTACT_GAP = 0.06  # m beyond the object's surface


def load(run_dir: Path, policy: str) -> dict[str, np.ndarray] | None:
    path = run_dir / f"episodes_{policy}.npz"
    return dict(np.load(path)) if path.exists() else None


def rates(episodes: dict[str, np.ndarray]) -> dict[str, float]:
    toward = episodes["off_toward_deg"] < 45
    height = 2 * episodes["half_extents"][:, 2]
    out = {
        "success": episodes["success"].mean(),
        "saved": episodes["object_rest"].mean() if "object_rest" in episodes else float("nan"),
        "fell": episodes["fell"].mean(),
        "toward success": episodes["success"][toward].mean(),
        "toward fell": episodes["fell"][toward].mean(),
        "sideways success": episodes["success"][~toward].mean(),
        "sideways fell": episodes["fell"][~toward].mean(),
    }
    for low, high in ((0.12, 0.24), (0.24, 0.36), (0.36, 0.48), (0.48, 0.61)):
        mask = (height >= low) & (height < high)
        out[f"{round(100 * low)}-{round(100 * high)} cm success"] = episodes["success"][mask].mean()
    return {key: 100 * value for key, value in out.items()}


def failure_breakdown(episodes: dict[str, np.ndarray]) -> dict[str, float]:
    failed = episodes["success"] < 0.5
    touched = episodes["first_touch_step"] >= 0
    surface_gap = episodes["touch_gripper_gap"] - episodes["half_extents"][:, 0]
    arm_first = touched & (surface_gap > ARM_CONTACT_GAP)
    gripper_first = touched & ~arm_first
    total = failed.sum()
    return {
        "failed": 100 * failed.mean(),
        "no contact": 100 * (failed & ~touched).sum() / total,
        "arm first": 100 * (failed & arm_first).sum() / total,
        "gripper first": 100 * (failed & gripper_first).sum() / total,
        "fell of failed": 100 * (failed & (episodes["fell"] > 0.5)).sum() / total,
        "median tilt at gripper-first contact (failed)": float(
            np.nanmedian(episodes["touch_tilt_deg"][failed & gripper_first])
        ),
        "success | gripper first": 100 * episodes["success"][gripper_first].mean(),
        "success | arm first": 100 * episodes["success"][arm_first].mean(),
        "success | no contact": 100 * episodes["success"][~touched].mean(),
    }


def learning_curve(run_dirs: list[Path]) -> None:
    """Success (toward / sideways) of each checkpoint eval.py evaluated (episodes_trained_tNNN.npz), mean over seeds."""
    minutes = sorted({int(p.stem.split("_t")[-1]) for d in run_dirs for p in d.glob("episodes_trained_t*.npz")})
    if not minutes:
        return
    print("  learning curve (deterministic policy, all eval starts): minutes, success, toward, sideways (seeds)")
    for minute in minutes:
        per_seed = [e for e in (load(d, f"trained_t{minute:03d}") for d in run_dirs) if e is not None]
        table = [rates(e) for e in per_seed]
        mean = {key: np.mean([t[key] for t in table]) for key in ("success", "toward success", "sideways success")}
        seeds = ", ".join(f"{t['success']:.1f}" for t in table)
        print(
            f"    {minute:4d} {mean['success']:5.1f} {mean['toward success']:5.1f} {mean['sideways success']:5.1f} ({seeds})"
        )


def main() -> None:
    root = Path(sys.argv[1])
    reachable = np.load(sys.argv[2]) if len(sys.argv) > 2 else None
    by_set: dict[str, list[Path]] = {}
    for run_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        by_set.setdefault(run_dir.name.rsplit("-s", 1)[0], []).append(run_dir)
    for actuators, run_dirs in by_set.items():
        for policy in ("held", "trained"):
            per_seed = [e for e in (load(d, policy) for d in run_dirs) if e is not None]
            if not per_seed:
                continue
            table = [rates(e) for e in per_seed]
            print(f"== {actuators} / {policy} ({len(per_seed)} seed{'s' if len(per_seed) > 1 else ''})")
            for key in table[0]:
                values = [t[key] for t in table]
                spread = f" (seeds {', '.join(f'{v:.1f}' for v in values)})" if len(values) > 1 else ""
                print(f"  {key:24s} {np.mean(values):5.1f}{spread}")
            if policy == "trained":
                learning_curve(run_dirs)
                breakdowns = [failure_breakdown(e) for e in per_seed]
                print("  failure breakdown (share of failures, mean over seeds):")
                for key in breakdowns[0]:
                    print(f"    {key:48s} {np.mean([b[key] for b in breakdowns]):5.1f}")
                if reachable is not None:
                    n = len(reachable)
                    for column, name in ((1, "real"), (2, "ideal")):
                        in_time = reachable[:, column].astype(bool)
                        success = np.mean([e["success"][:n][in_time].mean() for e in per_seed])
                        failed_unreachable = np.mean(
                            [
                                ((e["success"][:n] < 0.5) & ~in_time).sum() / (e["success"][:n] < 0.5).sum()
                                for e in per_seed
                            ]
                        )
                        print(
                            f"    first {n} starts, {name}-speed intercept in time: {100 * in_time.mean():.1f}% of starts; "
                            f"success on those {100 * success:.1f}%; failures with none {100 * failed_unreachable:.1f}%"
                        )


if __name__ == "__main__":
    main()
