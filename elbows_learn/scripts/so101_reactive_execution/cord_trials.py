"""Matched cord pulls, physical outcomes and demonstrations for the shutter pilot."""

from dataclasses import replace

import numpy as np
import torch
from carry import SUBSTEPS
from cord_scene import SILL
from cord_shutter import RATE, Trace, Trial, apply_catch, nominal, report, run

# Pilot criteria, not calibrated hardware limits.
MAX_IMPACT = 0.06
MAX_LOAD = 10.0
MAX_REBOUND = 0.005


def pair(seed: int) -> tuple[Trial, Trial]:
    """Two identical pulls. Only the second shutter has a passive soft-close damper."""
    rng = np.random.default_rng(seed)
    trial = Trial(
        damping=rng.uniform(4.2, 6.2),
        mass=rng.uniform(0.084, 0.090),
        stiffness=rng.uniform(5.45, 5.75),
        cord=rng.uniform(0.167, 0.171),
        wait=int(rng.integers(16, 33)),
        pull=int(rng.integers(37, 48)),
    )
    return trial, replace(trial, brake=rng.uniform(28, 32))


def measure(data: Trace) -> dict:
    """Same world-space goal on both shutters. No event or reference labels enter the reward."""
    stats = report(data, None)
    impact = stats["sill_mps"]
    load = stats["peak_contact_n"]
    caught = stats["catch_s"] is not None
    touched = stats["rail_touch_s"] is not None
    # Withdrawal must last through the end, even if the rail has already hit the sill.
    tail = slice(-RATE // 4, None)
    clear = not (data["rail_contact"] | data["held"] | data["cord"])[tail].any()
    closed = impact is not None and np.abs(data["height"][tail] - SILL).max() < 0.001
    pulled = data["both"].sum() >= RATE // 4
    clean = not data["table_hit"].any() and clear and pulled
    if touched:
        clean &= (
            caught
            and stats["catch_s"] == stats["rail_touch_s"]
            and not stats["cord_recontact"]
            and stats["rebound_m"] <= MAX_REBOUND
        )
    gentle = impact is not None and abs(impact) <= MAX_IMPACT
    success = closed and clean and gentle and load <= MAX_LOAD
    # Encourage smooth landings and low forces even within the pass band.
    reward = float(closed) + float(success) - float(not clean)
    reward -= min(1.5, abs(impact) / 0.2) if impact is not None else 1.5
    reward -= min(2.0, load / MAX_LOAD)
    return {
        "reward": float(reward),
        "closed": bool(closed),
        "caught": caught,
        "touched": touched,
        "clear": clear,
        "clean": bool(clean),
        "gentle": bool(gentle),
        "impact": float(impact) if impact is not None else None,
        "load": float(load),
        "success": bool(success),
    }


def peak_history(data: Trace) -> torch.Tensor:
    """Downward speed available immediately before each action, including the initial rest state."""
    previous = torch.from_numpy(data["speed"][SUBSTEPS - 1 :: SUBSTEPS].copy()).float()
    return torch.cat((torch.zeros(1), previous[:-1])).cummax(0).values


def demonstration(seed: int):
    """Accept only a successful rescue and its quiet twin, with a failed unassisted pull."""
    fast, soft = pair(seed)
    original, _ = run(fast)
    baseline = measure(original)
    if baseline["success"] or not baseline["clean"]:
        return None
    saved, tick = run(fast, delay=0)
    result = measure(saved)
    if tick is None or not result["caught"] or not result["success"]:
        return None
    quiet, _ = run(soft)
    quiet_result = measure(quiet)
    if not quiet_result["success"] or quiet_result["touched"]:
        return None
    ref = nominal(fast)
    targets = ref.clone()
    apply_catch(targets, tick)
    return peak_history(saved), peak_history(quiet), ref, targets
