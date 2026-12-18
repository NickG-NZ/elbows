"""Score the issued commands under current contact physics and capture both cameras at each decision."""

from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from placement import LIFT_HEIGHT_M, BrickContacts, score_placement
from rollout import BRICK_HALF_HEIGHT_M, FPS, inside_basket
from scripted_expert import TIP

WIDTH, HEIGHT = 128, 96


def replay(sim, rig, target, commands, phases, *, capture=False):
    """Start at the caller's reset state. Scoring uses post-step contacts. Images and q precede the command."""
    commands = np.asarray(commands, dtype=np.float32)
    phases = np.asarray(phases)
    if commands.shape != (len(phases), 6) or not np.isfinite(commands).all():
        raise ValueError("Invalid command stream")
    release = np.flatnonzero(phases == "open")
    if not len(release):
        raise ValueError("A full placement must include the release command")
    release_tick = int(release[0])
    q = np.empty_like(commands)
    frames = {}
    if capture:
        frames = {k: np.empty((len(q), HEIGHT, WIDTH, 3), np.uint8) for k in ("rgb", "rgb_wrist")}
    probe = BrickContacts(sim, target)
    initial = sim.body_state(target)[0, :3].numpy().copy()
    blocks, tips, contacts = [], [], []
    error_ticks = np.zeros(6, dtype=int)
    safety = rig["safety"]
    limit = np.deg2rad(safety["max_tracking_error_deg"])
    clearance = probe.table_clearance_m()
    for i, action in enumerate(torch.from_numpy(commands)):
        q[i] = sim.joint_pos()[0].numpy()
        if capture:
            frames["rgb"][i] = sim.render("front", width=WIDTH, height=HEIGHT)[0].numpy()
            frames["rgb_wrist"][i] = sim.render("wrist", width=WIDTH, height=HEIGHT)[0].numpy()
        sim.set_action(sim.action_of(action[None]))
        sim.step()
        measured = sim.joint_pos()[0].numpy()
        error_ticks = np.where(np.abs(measured - commands[i]) > limit, error_ticks + 1, 0)
        if (error_ticks >= np.ceil(FPS * safety["tracking_error_s"])).any():
            return {"status": "tracking_stop", "stop_tick": i}, {}
        blocks.append(sim.body_state(target)[0, :3].numpy().copy())
        tips.append(sim.frame_pos(TIP)[0].numpy().copy())
        contacts.append(probe.read())
        clearance = min(clearance, probe.table_clearance_m())
    blocks, tips = np.asarray(blocks), np.asarray(tips)
    only, supported, floor = np.asarray(contacts).T
    check = score_placement(
        blocks,
        tips,
        only & (blocks[:, 2] > BRICK_HALF_HEIGHT_M + LIFT_HEIGHT_M),
        supported,
        floor,
        commands[:, 5],
        0,
        0.0,
        release_tick,
    )
    settled = blocks[-FPS:]
    placed = (
        check["placed"]
        and len(settled) == FPS
        and inside_basket(settled).all()
        and np.linalg.norm(settled - settled[-1], axis=1).max() < 0.001
        and blocks[:, 2].max() - initial[2] > LIFT_HEIGHT_M
        and np.linalg.norm(tips[-1] - blocks[-1]) > 0.06
        and measured[5] > 0.35
    )
    result = {
        "status": "placed" if placed else "failed_placement",
        "check": check,
        "target": target,
        "ticks": len(q),
        "final_brick_m": blocks[-1].tolist(),
        "min_table_clearance_m": clearance,
    }
    return result, {**frames, "q": q, "command": commands, "phase": phases}


def save_archive(path, arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as tmp:
        try:
            np.savez_compressed(tmp, **arrays)
            tmp.close()
            Path(tmp.name).replace(path)
        finally:
            Path(tmp.name).unlink(missing_ok=True)
