"""Render the same held-out pull for all three sizes before and after PPO at real-time speed."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from capacity_policy import WIDTHS, load, shutter
from carry import HZ, SUBSTEPS
from cord_scene import render
from cord_shutter import nominal, run
from cord_trials import MAX_LOAD, measure, pair
from nominal_video import HEIGHT, MUTED, PAPER, TEXT, WIDTH, font, movie_writer
from PIL import Image, ImageDraw

PANEL = (506, 372)
TEAL = "#76e3ca"
CORAL = "#ffab89"


def capture(path, seed, frames, stage):
    traces = []
    params = []
    for col, size in enumerate(WIDTHS):
        actor = load(path, size, stage)
        params.append(sum(p.numel() for p in actor.parameters()) / 1e6)
        with (path / size / f"{stage}-shutter.jsonl").open() as f:
            row = next(item for item in map(json.loads, f) if item["seed"] == seed)
        ordinary, soft = pair(seed)
        for line, (name, trial) in enumerate((("soft", soft), ("ordinary", ordinary))):
            _, _, commands, result = shutter(trial, actor=actor)
            actions = iter(commands)

            def draw(step, sim, i=col, j=line):
                if step % SUBSTEPS == 0:
                    t = step // SUBSTEPS - 1
                    view = render(sim, 4.0 <= (t + 1) / HZ < 5.7)
                    frames[t, i, j] = Image.fromarray(view).resize(PANEL, Image.Resampling.LANCZOS)

            trace, _ = run(trial, control=lambda *_, a=actions: next(a), capture=draw)
            filmed = measure(trace)
            if result != row[name] or any(result[k] != v for k, v in filmed.items()):
                raise RuntimeError(f"Replay differs from evaluation for {size} {name}")
            traces.append((col, line, trace, result))
            print(stage, size, name, result, flush=True)
    return traces, params


def layout(images, traces, params, tick, seed, stage):
    canvas = Image.new("RGB", (WIDTH, HEIGHT), PAPER)
    draw = ImageDraw.Draw(canvas)
    title = "01    /    Demonstration warm start" if stage == "warm" else "02    /    After outcome-only PPO"
    draw.text((25, 12), title, font=font(37, True), fill=TEXT)
    draw.text(
        (1574, 22), f"REAL TIME     /     {(tick + 1) / HZ:04.2f} s", anchor="rt", font=font(22, True), fill=MUTED
    )
    for col, (name, count) in enumerate(zip(WIDTHS, params, strict=True)):
        x = 25 + 522 * col
        draw.text((x, 72), f"{name.title()}    /    {count:.2f}M parameters", font=font(24, True), fill=TEXT)
    end = (tick + 1) * SUBSTEPS
    for col, line, trace, result in traces:
        x, y = 25 + 522 * col, 115 + 418 * line
        canvas.paste(Image.fromarray(images[col, line]), (x, y))
        label = "Soft close" if line == 0 else "Free descent"
        draw.rectangle((x, y, x + 150, y + 37), fill=PAPER)
        draw.text((x + 10, y + 4), label, font=font(20, True), fill=TEXT)
        touched = trace["rail_contact"][:end].any()
        speed = trace["speed"][end - 1]
        load = trace["load"][:end].max()
        state = f"Rail speed   {max(speed, 0):.2f} m/s"
        color = MUTED
        if touched:
            state = f"Peak load   {load:.1f} N"
            color = TEAL if line != 0 and load <= MAX_LOAD else CORAL
        if trace["impact"][:end].any():
            state = f"Impact   {result['impact']:.3f} m/s" + (f"      Peak   {load:.1f} N" if touched else "")
        elif end == len(trace["speed"]):
            state = "Did not close"
            color = CORAL
        draw.text((x, y + 377), state, font=font(20, True), fill=color)
    draw.line((25, 950, 1575, 950), fill="#435569")
    draw.text(
        (25, 961), f"SO-101    /    Matched pull {seed}    /    Same policy in each column", font=font(19), fill=MUTED
    )
    draw.text((1574, 961), "MuJoCo    /    50 Hz    /    Contact limit 10 N", anchor="rt", font=font(19), fill=MUTED)
    return canvas


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("seed", type=int)
    args = parser.parse_args()
    torch.set_num_threads(1)
    n = len(nominal())
    with TemporaryDirectory() as folder:
        frames = np.memmap(
            Path(folder) / "comparison.rgb", dtype=np.uint8, mode="w+", shape=(n, 3, 2, PANEL[1], PANEL[0], 3)
        )
        writer = movie_writer(args.folder / f"comparison-{args.seed}.mp4", fps=HZ)
        writer.send(None)
        try:
            for stage in ("warm", "final"):
                traces, params = capture(args.folder, args.seed, frames, stage)
                for i in range(n):
                    writer.send(layout(frames[i], traces, params, i, args.seed, stage).tobytes())
        finally:
            writer.close()


if __name__ == "__main__":
    main()
