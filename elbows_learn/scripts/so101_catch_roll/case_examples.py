"""One example episode per case for a catch-roll checkpoint: object types (tape-roll-like, bottle-like, thin rod,
heavy, hollow, bouncy), roll types (aimed at the arm, fast) and failure modes (fell untouched, fell after a touch,
still moving, arm not still). Runs the policy and a held arm on the same starts (`failures.py`), picks the first
episode of each case, replays them with rendering (same seed, so the same episodes) and writes one labelled video per
case, a grid video and a sheet of stills.

With --object D,L,M,H (as in failures.py) every episode uses that one real object.

usage: uv run python elbows_learn/scripts/so101_catch_roll/case_examples.py [--recipe NAME] [--object D,L,M,H]
           [--episodes 512] CHECKPOINT OUT_DIR
"""

from __future__ import annotations

import argparse
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import torch
from elbows_learn.rl import MLPPolicy
from elbows_learn.rl.recipes import RECIPES
from elbows_sim.tasks.so101_catch_roll import So101CatchRoll
from failures import categories, run, with_object
from PIL import Image, ImageDraw

from elbows_sim import TaskEnv, make_sim

SIZE = 320


def cases(conditions: dict[str, torch.Tensor], groups: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    radius = conditions["radius (m)"]
    half_length = conditions["half-length (m)"]
    return {
        "short (len < 6 cm)": half_length < 0.03,
        "long (len > 20 cm)": half_length > 0.10,
        "thin (D < 4 cm)": radius < 0.02,
        "heavy (> 0.5 kg)": conditions["mass (kg)"] > 0.5,
        "hollow": conditions["hollowness"] > 0.85,
        "bouncy": conditions["contact damping ratio"] < 0.4,
        "aimed at the arm": conditions["aimed at the arm"] > 0,
        "fast (< 0.9 s to edge)": conditions["time to edge (s)"] < 0.9,
        "FAIL: fell, untouched": groups["fell, missed (untouched)"],
        "FAIL: fell after a touch": groups["fell after a touch"],
        "FAIL: still moving": groups["object still moving"],
        "FAIL: arm not still": groups["object at rest, arm not still"],
    }


def outcome_of(i: int, groups: dict[str, torch.Tensor]) -> str:
    return next(label for label, mask in groups.items() if mask[i])


def label(frame: np.ndarray, lines: list[str], colour: tuple[int, int, int]) -> np.ndarray:
    image = Image.fromarray(frame)
    draw = ImageDraw.Draw(image)
    draw.rectangle([0, 0, SIZE, 14 * len(lines) + 6], fill=(0, 0, 0))
    for k, line in enumerate(lines):
        draw.text((5, 3 + 14 * k), line, fill=colour if k < 2 else (230, 230, 230))
    return np.asarray(image)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint")
    parser.add_argument("out", type=Path)
    parser.add_argument("--recipe", default="so101_catch_roll_ppo_v9")
    parser.add_argument("--episodes", type=int, default=512)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--object", default=None, metavar="D,L,M,H", help="one real object: mm, mm, g, hollowness")
    args = parser.parse_args()
    task_kwargs = with_object(dict(RECIPES[args.recipe].task_kwargs), args.object)
    policy = MLPPolicy.load(args.checkpoint)[0]
    held = run(None, task_kwargs, args.episodes, args.seed)
    rollout = run(policy, task_kwargs, args.episodes, args.seed)
    groups = categories(rollout, held)
    chosen: list[tuple[str, int]] = []
    for name, mask in cases(rollout.conditions, groups).items():
        ids = mask.nonzero().squeeze(-1).tolist()
        if ids:
            chosen.append((name, ids[0]))
        print(f"{name:26s} {len(ids):4d} episodes" + (f", showing env {ids[0]}" if ids else ""))

    task = So101CatchRoll(**task_kwargs)
    env = TaskEnv(task, make_sim("mujoco", task.scene, args.episodes, "cpu"), seed=args.seed)
    obs = env.reset(seed=args.seed)
    render_ids = torch.tensor([i for _, i in chosen])
    frames: dict[int, list[np.ndarray]] = {i: [] for _, i in chosen}
    done = torch.zeros(args.episodes, dtype=torch.bool)
    for _ in range(task.max_episode_steps):
        images = env.render("front", render_ids, width=SIZE, height=SIZE).cpu().numpy()
        for k, i in enumerate(render_ids.tolist()):
            if not done[i]:
                frames[i].append(images[k])
        result = env.step(policy.act(obs))
        obs = result.obs
        done |= result.terminated | result.truncated
        if bool(done[render_ids].all()):
            break
    env.close()

    args.out.mkdir(parents=True, exist_ok=True)
    c = rollout.conditions
    labelled = []
    for name, i in chosen:
        result_text = outcome_of(i, groups)
        colour = (110, 230, 110) if result_text == "success" else (240, 90, 80)
        lines = [
            name,
            result_text,
            (
                f"r {100 * c['radius (m)'][i]:.1f} cm, half-len {100 * c['half-length (m)'][i]:.1f} cm,"
                f" {1000 * c['mass (kg)'][i]:.0f} g"
            ),
            f"hollow {c['hollowness'][i]:.2f}, damping {c['contact damping ratio'][i]:.2f}",
            f"{c['roll speed (m/s)'][i]:.2f} m/s, edge in {c['time to edge (s)'][i]:.2f} s",
        ]
        clip = [label(f, lines, colour) for f in frames[i]]
        imageio.mimwrite(
            args.out
            / f"{name.replace(' ', '_').replace(':', '').replace('(', '').replace(')', '').replace('>', 'over').replace('<', 'under')}.mp4",
            clip,
            fps=50,
        )
        labelled.append(clip)
    longest = max(len(clip) for clip in labelled)
    padded = [clip + [clip[-1]] * (longest - len(clip)) for clip in labelled]
    columns = 4
    blank = np.zeros_like(padded[0][0])
    while len(padded) % columns:
        padded.append([blank] * longest)
    rows = [padded[r : r + columns] for r in range(0, len(padded), columns)]
    grid = [np.vstack([np.hstack([clip[t] for clip in row]) for row in rows]) for t in range(longest)]
    imageio.mimwrite(args.out / "grid.mp4", grid, fps=50)
    stills = [
        np.hstack([clip[min(t, len(clip) - 1)] for t in (0, len(clip) // 3, 2 * len(clip) // 3, -1)])
        for clip in labelled
    ]
    imageio.imwrite(args.out / "contact_sheet.png", np.vstack(stills))
    print(f"wrote {len(labelled)} cases to {args.out}")


if __name__ == "__main__":
    main()
