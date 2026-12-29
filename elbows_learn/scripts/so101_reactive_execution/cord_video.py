"""Synchronise the pull-only and scripted catch runs at the physics rate."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from carry import HZ, SUBSTEPS
from cord_scene import SILL, render
from nominal_video import ACCENTS, FPS, HEIGHT, MUTED, PANEL, PAPER, TEXT, WIDTH, font, movie_writer
from PIL import Image, ImageDraw

RATE = HZ * SUBSTEPS


def timeline(n):
    step = 0
    while step < n:
        slow = 4 if 3.76 <= step / RATE < 4.96 else 1
        step = min(n, step + RATE // (FPS * slow))
        yield step, slow


def caption(stats, t, soft=False):
    if stats["sill_s"] is not None and t >= stats["sill_s"]:
        return f"Closed    /    Sill impact at {stats['sill_mps']:.3f} m/s"
    if stats["catch_s"] is not None and t >= stats["catch_s"]:
        if t < stats["catch_s"] + 0.55:
            return f"Caught {stats['catch_gap_m'] * 1000:.0f} mm above the sill"
        return "Guiding the rail down"
    if t >= stats["release_s"]:
        if soft:
            return "Soft-close damper slows the rail"
        return "Reaching under the rail" if stats["catch_s"] is not None else "Shutter runs ahead of the hand"
    if t >= stats["pull_s"]:
        return "Pulling on the cord"
    return "Reaching for the pull cord"


def layout(views, data, stats, step, slow, *, learned=False):
    t = step / RATE
    image = Image.new("RGB", (WIDTH, HEIGHT), PAPER)
    draw = ImageDraw.Draw(image)
    draw.text((32, 16), "SO-101    /    PULL-CORD SHUTTER", font=font(21, True), fill=MUTED)
    title = "One policy, two descents" if learned else "Catch the descending rail"
    draw.text((30, 43), title, font=font(47, True), fill=TEXT)
    draw.text((1568, 26), f"{t:05.2f} s", anchor="rt", font=font(32, True), fill=TEXT)
    draw.text(
        (1568, 71),
        "1/4 SPEED" if slow > 1 else "REAL TIME",
        anchor="rt",
        font=font(20, True),
        fill="#ffe19e" if slow > 1 else MUTED,
    )
    labels = ("Nominal pull and withdrawal", "Scripted catch and lowering")
    if learned:
        labels = ("Soft close    /    Withdraw", "Free descent    /    Catch and lower")
    for i, (view, trace, result, label, color) in enumerate(
        zip(views, data, stats, labels, reversed(ACCENTS), strict=True)
    ):
        x = 32 + 776 * i
        draw.rectangle((x, 118, x + 759, 178), fill="#1b2a39")
        draw.rectangle((x, 118, x + 5, 178), fill=color)
        draw.text((x + 21, 147), label, font=font(28, True), anchor="lm", fill=TEXT)
        image.paste(Image.fromarray(view), (x, 179))
        draw.text((x, 750), caption(result, t, learned and i == 0), font=font(26, True), fill=color)
        gap = max(0, trace["height"][step - 1] - SILL)
        speed = trace["speed"].clip(min=0)
        for offset, metric, value in [
            (0, "Gap to sill", f"{gap * 1000:.0f} mm"),
            (200, "Downward speed", f"{speed[step - 1]:.2f} m/s"),
        ]:
            draw.text((x + offset, 812), metric, font=font(21, True), fill=MUTED)
            draw.text((x + offset, 841), value, font=font(35, True), fill=TEXT)
        left = x + 438
        for y in (818, 851, 884):
            draw.line((left, y, x + 755, y), fill="#334353", width=1)
        draw.text((left, 790), "Rail speed", font=font(18), fill=MUTED)
        points = np.column_stack([left + 317 * np.arange(step) / (len(speed) - 1), 884 - 66 * speed[:step] / 0.42])
        draw.line(points.round().astype(np.int32).ravel().tolist(), fill=color, width=3)
        px, py = points[-1]
        draw.ellipse((px - 5, py - 5, px + 5, py + 5), fill=color)
    draw.line((32, 921, 1568, 921), fill="#384958", width=2)
    footer = "Same pull and shutter dynamics    /    Response triggered by rail speed"
    if learned:
        footer = "Same nominal pull    /    PPO after demonstration warm start    /    Privileged state"
    draw.text((32, 942), footer, font=font(22), fill=MUTED)
    draw.text(
        (1568, 948), f"MuJoCo     {HZ} Hz control    ·    {RATE} Hz physics", font=font(21), anchor="rt", fill=MUTED
    )
    return image


def render_pair(out: Path, experiment, n: int):
    times = dict(timeline(n))
    indices = {step: i for i, step in enumerate(times)}
    names = ("nominal", "catch_0")
    with TemporaryDirectory() as folder:
        frames = np.memmap(
            Path(folder) / "shutter.rgb", dtype=np.uint8, mode="w+", shape=(2, len(times), PANEL[1], PANEL[0], 3)
        )

        def capture(name):
            side = names.index(name)

            def record(step, sim):
                if step in indices:
                    frames[side, indices[step]] = render(sim, 3.96 <= step / RATE < 5.85)

            return record

        results = experiment(out, capture)
        stats = [results["main"]["trials"][name] for name in names]
        data = []
        for name in names:
            with np.load(out / f"{name}.npz") as trace:
                data.append(dict(trace))
        writer = movie_writer(out / "cord-shutter.mp4")
        writer.send(None)
        try:
            for step, slow in times.items():
                raw = layout(frames[:, indices[step]], data, stats, step, slow).tobytes()
                writer.send(raw)
            for _ in range(FPS):
                writer.send(raw)
        finally:
            writer.close()


def render_learned(folder: Path, seed: int):
    """Replay a verified pair at 1×. Check both command generation and filmed physics against evaluation."""
    import json

    import torch
    from cord_evaluate import policy
    from cord_policy import episode
    from cord_shutter import nominal, report, run
    from cord_trials import measure, pair

    with (folder / "evaluation.jsonl").open() as stream:
        rows = map(json.loads, stream)
        result = next(row["final"] for row in rows if row["seed"] == seed)
    if not result["verified"]:
        raise ValueError("Select a verified final policy pair for this comparison")
    torch.set_num_threads(1)
    actor = policy(folder / "final.pt")
    ordinary, soft = pair(seed)
    ticks = len(nominal())
    traces = []
    with TemporaryDirectory() as temp:
        frames = np.memmap(Path(temp) / "pair.rgb", dtype=np.uint8, mode="w+", shape=(2, ticks, PANEL[1], PANEL[0], 3))
        for i, (name, trial) in enumerate((("soft", soft), ("ordinary", ordinary))):
            _, commands, outcome = episode(trial, actor)
            actions = iter(commands)

            def record(step, sim, side=i):
                if step % SUBSTEPS == 0:
                    frames[side, step // SUBSTEPS - 1] = render(sim, 4.0 <= step / RATE < 5.85)

            trace, _ = run(trial, control=lambda *_, actions=actions: next(actions), capture=record)
            if outcome != result[name] or measure(trace) != {k: v for k, v in outcome.items() if k != "deviation"}:
                raise RuntimeError("Rendered outcome differs from the evaluation")
            traces.append(trace)
        stats = [report(trace, None) for trace in traces]
        writer = movie_writer(folder / f"shutter-{seed}.mp4", fps=HZ)
        writer.send(None)
        try:
            for i in range(ticks):
                frame = layout(frames[:, i], traces, stats, (i + 1) * SUBSTEPS, 1, learned=True)
                writer.send(frame.tobytes())
        finally:
            writer.close()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Render one verified PPO shutter comparison at full speed")
    parser.add_argument("folder", type=Path)
    parser.add_argument("seed", type=int)
    args = parser.parse_args()
    render_learned(args.folder, args.seed)
