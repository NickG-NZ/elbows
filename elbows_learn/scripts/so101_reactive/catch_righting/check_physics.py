"""Quick CPU MuJoCo verification of tip/wobble/still physics across all 5 shapes under a held-still arm,
plus zero-shot evaluation of the existing `afcae951` righting policy."""

from __future__ import annotations

import dataclasses
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import task as cr_task


@torch.no_grad()
def check_policy(label: str, policy=None, episodes: int = 160, max_steps: int = 150, seed: int = 7) -> None:
    for sc_name in ("tip", "wobble", "still"):
        weights = {k: (1.0 if k == sc_name else 0.0) for k in cr_task.SCENARIOS}
        kw = {
            **cr_task.TASK_KWARGS,
            "max_episode_steps": max_steps,
            "catch_righting": dataclasses.replace(cr_task.CatchRightingConfig(), scenario_weights=weights),
        }
        env = cr_task.make_env(episodes, seed, kw, backend="mujoco")
        obs = env.reset(seed=seed)
        hold_act = env.task.previous_action.clone()
        if policy is not None:
            policy.reset(torch.arange(episodes))
        t_45 = torch.full((episodes,), float("nan"))
        t_75 = torch.full((episodes,), float("nan"))
        done = torch.zeros(episodes, dtype=torch.bool)
        keys = (
            "success",
            "caught_midair",
            "recovered_floor",
            "ever_fell_flat",
            "fell_off",
            "touched",
            "shape",
            "final_tilt_deg",
        )
        outcome = {k: torch.zeros(episodes) for k in keys}
        for step in range(1, max_steps + 1):
            act = hold_act if policy is None else policy.act(obs["policy"]).clamp(-1, 1)
            res = env.step(act)
            obs = res.obs
            tilt = env.task._outcome(env.sim)["tilt_deg"]
            hit45 = (~done) & t_45.isnan() & (tilt > 45.0)
            hit75 = (~done) & t_75.isnan() & (tilt > 75.0)
            t_45[hit45] = step / cr_task.CONTROL_HZ
            t_75[hit75] = step / cr_task.CONTROL_HZ
            ended = (res.terminated | res.truncated).nonzero().squeeze(-1)
            if len(ended):
                ep = res.info["episode"]
                first = ~done[ended]
                for k, vals in outcome.items():
                    vals[ended[first]] = ep[k][first].float()
                done[ended] = True
                if policy is not None:
                    policy.reset(ended)
            if bool(done.all()):
                break
        env.close()

        print(f"\n=== {label}: {sc_name.upper()} (n={episodes}, {max_steps / 50:.1f}s) ===")
        shapes = outcome["shape"].long()
        for idx, name in enumerate(cr_task.RIGHT_SHAPES):
            m = shapes == idx
            if not bool(m.any()):
                continue
            succ = 100.0 * outcome["success"][m].mean().item()
            mid = 100.0 * outcome["caught_midair"][m].mean().item()
            rec = 100.0 * outcome["recovered_floor"][m].mean().item()
            flat = 100.0 * outcome["ever_fell_flat"][m].mean().item()
            off = 100.0 * outcome["fell_off"][m].mean().item()
            touch = 100.0 * outcome["touched"][m].mean().item()
            v45 = t_45[m & ~t_45.isnan()]
            v75 = t_75[m & ~t_75.isnan()]
            t45_s = f"{v45.median().item():.2f}s" if len(v45) else "-"
            t75_s = f"{v75.median().item():.2f}s" if len(v75) else "-"
            print(
                f"  {name:8s} (n={int(m.sum()):2d}): succ={succ:5.1f}% (mid={mid:4.1f}% rec={rec:4.1f}%)  "
                f"fell_flat={flat:5.1f}%  off={off:4.1f}%  touched={touch:5.1f}%  t45={t45_s:>5s} t75={t75_s:>5s}"
            )


def load_afcae951():
    import importlib.util
    import subprocess
    import tempfile

    repo = HERE.parents[3]
    policy_path = repo / "runs" / "righting" / "afcae951" / "policy.pt"
    if not policy_path.is_file():
        return None
    sys.path.insert(0, str(repo / "autoresearch" / "tasks" / "so101-righting"))
    src = subprocess.run(
        ["git", "show", "afcae951:autoresearch/tasks/so101-righting/train.py"],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    with tempfile.NamedTemporaryFile("w", suffix="_train.py", delete=False) as tf:
        tf.write(src)
        tmp = Path(tf.name)
    try:
        spec = importlib.util.spec_from_file_location("afcae951_train", tmp)
        mod = importlib.util.module_from_spec(spec)
        sys.modules["afcae951_train"] = mod
        spec.loader.exec_module(mod)
    finally:
        tmp.unlink(missing_ok=True)
    return mod.load_policy(str(policy_path), torch.device("cpu"))


if __name__ == "__main__":
    check_policy("HELD ARM", policy=None, episodes=160, max_steps=200)
    pol = load_afcae951()
    if pol is not None:
        check_policy("ZERO-SHOT afcae951", policy=pol, episodes=80, max_steps=300)
