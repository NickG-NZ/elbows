"""Example so101_catch_roll episodes for a checkpoint: classify 64 episodes, pick three that ended at rest, three
still moving and three that fell (the fastest, middle and slowest rolls of each), replay them with rendering (same
seed, so the replay is identical) and write a labelled 3x3 grid video, one video per episode and a sheet of stills.

With --rig, episodes are drawn under the SO-101 rig's domain randomisation; with --recipe, under that recipe's task
settings (e.g. so101_catch_roll_ppo_v8). Notes: .notes/research/rl-policies.md.

usage: uv run python elbows_learn/scripts/so101_catch_roll/examples.py [--rig | --recipe NAME] CHECKPOINT OUT_DIR
"""

import argparse
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import torch
from elbows_learn.rl import MLPPolicy
from elbows_learn.rl.recipes import RECIPES
from elbows_learn.rl.recipes.so101_catch_roll_ppo import SO101_RIG_RANDOMISATION
from elbows_sim.tasks.so101_catch_roll import OBJECT, So101CatchRoll, distance_to_table_edge
from PIL import Image, ImageDraw

from elbows_sim import TaskEnv, make_sim

NUM_ENVS = 64
SEED = 11
SIZE = 256


def rollout(policy, task_kwargs, render_ids=None):
    task = So101CatchRoll(**task_kwargs)
    env = TaskEnv(task, make_sim("mujoco", task.scene, NUM_ENVS, "cpu"), seed=SEED)
    obs = env.reset(seed=SEED)
    state = env.sim.body_state(OBJECT)
    speed = state[:, 7:10].norm(dim=-1)
    time_to_edge = distance_to_table_edge(state[:, :2], state[:, 7:9] / speed[:, None]) / speed
    shape = task.object_shape.clone()
    done = torch.zeros(NUM_ENVS, dtype=torch.bool)
    outcome = {}
    frames = {i: [] for i in (render_ids or [])}
    for _ in range(task.max_episode_steps):
        if render_ids:
            live = [i for i in render_ids if not done[i]]
            if live:
                images = env.render("front", torch.tensor(live), width=SIZE, height=SIZE)
                for i, image in zip(live, images):
                    frames[i].append(image.numpy())
        result = env.step(policy.act(obs))
        obs = result.obs
        ended = (result.terminated | result.truncated).nonzero().squeeze(-1).tolist()
        episode = result.info.get("episode")
        for k, i in enumerate(ended):
            if not done[i]:
                outcome[i] = {key: float(episode[key][k]) for key in ("success", "fell", "final_speed")}
                outcome[i]["steps"] = int(episode["length"][k]) if "length" in episode else None
                done[i] = True
    return time_to_edge, shape, speed, outcome, frames


def label(image, lines, colour):
    tile = Image.fromarray(image)
    draw = ImageDraw.Draw(tile)
    draw.rectangle([0, 0, SIZE, 14 * len(lines) + 4], fill=(0, 0, 0))
    for row, text in enumerate(lines):
        draw.text((4, 2 + 14 * row), text, fill=colour)
    return np.asarray(tile)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint")
    parser.add_argument("out", type=Path)
    parser.add_argument("--rig", action="store_true", help="under the SO-101 rig's domain randomisation")
    parser.add_argument("--recipe", default=None, help="under this recipe's task settings")
    args = parser.parse_args()
    task_kwargs = {"randomisation": SO101_RIG_RANDOMISATION} if args.rig else {}
    if args.recipe:
        task_kwargs = dict(RECIPES[args.recipe].task_kwargs)
    policy = MLPPolicy.load(args.checkpoint)[0]
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    time_to_edge, shape, speed, outcome, _ = rollout(policy, task_kwargs)

    def kind(i):
        o = outcome[i]
        return "at rest" if o["success"] else "fell off" if o["fell"] else "still moving"

    chosen = []
    for name in ("at rest", "still moving", "fell off"):
        ids = sorted((i for i in outcome if kind(i) == name), key=lambda i: float(time_to_edge[i]))
        print(f"{name}: {len(ids)}/{NUM_ENVS}")
        picks = [ids[0], ids[len(ids) // 2], ids[-1]] if len(ids) >= 3 else ids
        chosen += [(name, i) for i in picks]

    _, _, _, replay, frames = rollout(policy, task_kwargs, [i for _, i in chosen])
    colours = {"at rest": (90, 220, 90), "still moving": (240, 200, 60), "fell off": (240, 90, 90)}
    tiles = []
    for name, i in chosen:
        assert kind(i) == name and replay[i] == outcome[i], "replay diverged"
        o = outcome[i]
        lines = [
            f"{name.upper()}  env {i}",
            f"edge in {float(time_to_edge[i]):.2f}s at {float(speed[i]):.2f} m/s",
            f"r {shape[i, 0] * 100:.1f}cm  half-len {shape[i, 1] * 100:.1f}cm  {shape[i, 2] * 1000:.0f}g",
            f"final speed {o['final_speed']:.3f} m/s",
        ]
        clip = [label(f, lines, colours[name]) for f in frames[i]]
        slug = name.replace(" ", "_")
        imageio.mimsave(out / f"{slug}_env{i}.mp4", clip, fps=50, macro_block_size=1)
        print(
            f"{name:12s} env {i:2d}: edge in {float(time_to_edge[i]):.2f}s, {lines[2]}, {lines[3]}, {len(clip)} frames"
        )
        tiles.append(clip)

    length = max(len(c) for c in tiles) + 50  # hold the last frame for a second
    grid = []
    for t in range(length):
        rows = [
            np.concatenate([tiles[r * 3 + c][min(t, len(tiles[r * 3 + c]) - 1)] for c in range(3)], 1) for r in range(3)
        ]
        grid.append(np.concatenate(rows, 0))
    imageio.mimsave(out / "grid.mp4", grid, fps=50, macro_block_size=1)
    sheet = [np.concatenate([c[min(t, len(c) - 1)] for t in (0, 40, 80, 149)], 1) for c in tiles]
    Image.fromarray(np.concatenate(sheet, 0)).save(out / "contact_sheet.png")


if __name__ == "__main__":
    main()
