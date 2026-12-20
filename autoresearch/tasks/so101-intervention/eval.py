"""Deterministic full episodes from reset with no experts. Pair rolls by reset seed and object goal."""

import hashlib
import json
import os
from pathlib import Path

import torch
from elbows_sim.tasks.so101_reactive_execution import SCENARIOS
from intervention import DEVICE, Actor, Inputs, make_worlds


@torch.no_grad()
def score(actor: Actor, seed: int, n: int = 128) -> dict[str, float]:
    env = make_worlds(n)
    task = env.task
    successes = {}
    stats = {}

    def percent(x):
        return 100 * x.float().mean().item()

    try:
        for name in SCENARIOS:
            task.scenario = name
            raw = env.reset(seed=seed)["policy"]
            launch = task.launch.clone()
            inputs = Inputs(env)
            path = []
            for tick in range(task.max_episode_steps):
                path.append(env.sim.joint_pos().clone())
                action = actor(inputs.observe(tick, raw)).clamp(-1, 1)
                result = env.step(action)
                if result.truncated.any():
                    raise RuntimeError("Failed simulation in paired evaluation")
                raw = result.obs["policy"]
            ep = result.info["episode"]
            successes[name] = ep["success"].bool()
            stats[name] = percent(successes[name])
            if name == "still":
                clean = torch.stack(path)
                stats["clean_rmse"] = ep["tracking_rmse"].mean().item()
            if name == "save":
                stats["save_touch"] = percent(ep["touched"])
                stats["stopped_released"] = percent(ep["object_goal"])
                stats["save_reach"] = percent(ep["reach"])
                change = (torch.stack(path) - clean).abs().amax(-1)
                since = torch.arange(len(path), device=env.device)[:, None] - launch
                stats["prelaunch_delta"] = change.masked_fill(since >= 0, 0).amax().item()
                stats["diverted"] = percent(change.masked_fill(since < 0, 0).amax(0) > 0.2)
            else:
                stats[f"{name}_touch"] = percent(ep["touched"])
        pair = successes["save"] & successes["pass"]
        stats["paired"] = percent(pair)
        stats["intervention_score"] = percent(pair & successes["still"] & successes["settle"])
        return stats
    finally:
        env.close()


if __name__ == "__main__":
    torch.set_num_threads(1)
    actor = Actor().to(DEVICE).eval()
    actor.load_state_dict(
        torch.load(Path(os.environ["AR_OUT_DIR"]) / "policy.pt", map_location=DEVICE, weights_only=True)
    )
    for name, value in score(actor, 31).items():
        print(f"METRIC {name}={value:.6f}")
    if salt := os.environ.get("AR_HOLDOUT_SALT"):
        seed = int.from_bytes(hashlib.sha256(salt.encode()).digest()[:4], "little")
        Path(os.environ["AR_HIDDEN_METRICS_FILE"]).write_text(json.dumps(score(actor, seed)))
