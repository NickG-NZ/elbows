"""Synchronous comparisons of MuJoCo rollouts. Slow motion uses actual physics frames."""

import subprocess
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import imageio_ffmpeg
import numpy as np
from carry import HZ, SUBSTEPS
from PIL import Image, ImageDraw, ImageFont

RATE = HZ * SUBSTEPS
FPS = 25
WIDTH, HEIGHT = 1600, 1000
PANEL = (760, 560)
# Replay speed only. These windows never enter the physics or the controller.
WINDOWS = {"umbrellas": (3.96, 4.56, 4), "shutter": (2.40, 2.84, 8), "grasp": (5.64, 6.28, 4)}


def times(task: str, n: int) -> dict[int, int]:
    lo, hi, slow = WINDOWS[task]
    step = RATE // FPS
    result = {}
    t = 0
    while t < n:
        rate = slow if lo <= t / RATE < hi else 1
        t = min(t + step // rate, n)
        result[t] = rate
    return result


def capture_pair(folder, task, levels, simulate, timeline):
    """Read back images and contact metrics from the same two physics runs."""
    indices = {step: i for i, step in enumerate(timeline)}
    frames = np.memmap(
        folder / f"{task}.rgb", dtype=np.uint8, mode="w+", shape=(2, len(timeline), PANEL[1], PANEL[0], 3)
    )
    traces = []
    for side, level in enumerate(levels):

        def capture(step, sim, index=side):
            if step in indices:
                frames[index, indices[step]] = sim.render("main", width=PANEL[0], height=PANEL[1])[0].numpy()

        traces.append(simulate(task, level, capture=capture))
        print(f"Rendered {task} / {level}", flush=True)
    return frames, traces


TITLES = {
    "umbrellas": ("01", "Lift the blue umbrella", "Neighbour stands alone", "Neighbour leans on the blue umbrella"),
    "shutter": ("02", "Lower the shutter", "Slide damping     16 N·s/m", "Slide damping     0.3 N·s/m"),
    "grasp": ("03", "Transfer the vial", "20 g payload", "100 g payload"),
}
TEXT = "#f3f5f7"
MUTED = "#a6b6c6"
ACCENTS = ("#6fe2c5", "#ff9974")
PAPER = "#0e1823"


@lru_cache
def font(size, bold=False):
    try:
        return ImageFont.truetype("/System/Library/Fonts/Avenir Next.ttc", size, index=2 if bold else 5)
    except OSError:
        return ImageFont.load_default(size=size)


def signal(task, data):
    if task == "umbrellas":
        return "Neighbour tilt", data["tilt"], 100, "°"
    if task == "shutter":
        return "Downward speed", data["speed"].clip(min=0), 2.5, " m/s"
    return "Vial base height", data["height"].clip(min=0) * 1000, 125, " mm"


def message(task, stats, t):
    if task == "umbrellas":
        if stats["crossed_45_s"] and t >= stats["crossed_45_s"]:
            return "Neighbour falls" if stats["direct_arm_hit"] else "Neighbour falls without direct arm contact"
        if stats["lift_s"] and t >= stats["lift_s"]:
            return "Blue umbrella lifts clear"
        return "Shared support" if stats["support_at_rest"] else "Independent support"
    if task == "shutter":
        if stats["impact_s"] and t >= stats["impact_s"]:
            return f"Sill impact at {stats['impact_mps']:.2f} m/s"
        if stats["first_touch_s"] and t >= stats["first_touch_s"]:
            if stats["free_run_s"] and t >= stats["impact_s"] - stats["free_run_s"]:
                return "Shutter moves ahead of the hand"
            return "Hand pushes down on the ledge"
        return "Spring holds the shutter open"
    if stats["lost_s"] and t >= stats["lost_s"]:
        return f"Grip lost {stats['release_height_m'] * 1000:.0f} mm above the table"
    if stats["landing_s"] and t >= stats["landing_s"]:
        return "Supported through touchdown" if stats["supported"] else "Vial touches down"
    if stats["lift_s"] and t >= stats["lift_s"]:
        return "Carrying at fixed jaw command"
    return "Approach and grasp"


def layout(task, views, signals, metrics, step, slow):
    image = Image.new("RGB", (WIDTH, HEIGHT), PAPER)
    draw = ImageDraw.Draw(image)
    t = step / RATE
    number, title, *cases = TITLES[task]
    draw.text((32, 18), f"SO-101    /    NOMINAL MOTION    /    {number}", font=font(21, True), fill=MUTED)
    draw.text((30, 43), title, font=font(47, True), fill=TEXT)
    draw.text((1568, 26), f"{t:05.2f} s", anchor="rt", font=font(32, True), fill=TEXT)
    speed = f"1/{slow} SPEED" if slow > 1 else "REAL TIME"
    draw.text((1568, 71), speed, anchor="rt", font=font(20, True), fill="#ffe19e" if slow > 1 else MUTED)
    for i, ((name, values, cap, unit), stats, view, case, color) in enumerate(
        zip(signals, metrics, views, cases, ACCENTS, strict=True)
    ):
        x = 32 + i * 776
        draw.rectangle((x, 118, x + 759, 178), fill="#1b2a39")
        draw.rectangle((x, 118, x + 5, 178), fill=color)
        draw.text((x + 21, 147), case, font=font(28, True), anchor="lm", fill=TEXT)
        image.paste(Image.fromarray(view), (x, 179))
        draw.text((x, 753), message(task, stats, t), font=font(26, True), fill=color)
        draw.text((x, 812), name, font=font(21, True), fill=MUTED)
        value = values[step - 1]
        measure = f"{value:.2f}" if task == "shutter" else f"{value:.0f}"
        draw.text((x, 836), measure + unit, font=font(38, True), fill=TEXT)
        left, right = x + 235, x + 755
        for y in [818, 851, 884]:
            draw.line((left, y, right, y), fill="#334353", width=1)
        # Retain fast events in the plot at the full physics rate.
        n = len(values)
        samples = np.arange(step)
        xy = np.column_stack([left + samples * (right - left) / (n - 1), 884 - 66 * np.minimum(values[:step] / cap, 1)])
        draw.line(xy.round().astype(np.int32).flatten().tolist(), fill=color, width=3)
        px, py = xy[-1]
        draw.ellipse((px - 5, py - 5, px + 5, py + 5), fill=color)
    draw.line((32, 921, 1568, 921), fill="#384958", width=2)
    draw.line((32, 921, 32 + 1536 * step / n, 921), fill="#dde8ee", width=3)
    draw.text((32, 942), "Identical joint plan   /   No reactive correction", font=font(22), fill=MUTED)
    draw.text(
        (1568, 948), f"MuJoCo     {HZ} Hz control    ·    {RATE} Hz physics", font=font(21), anchor="rt", fill=MUTED
    )
    return image


def movie_writer(path: Path, fps: int = FPS):
    return imageio_ffmpeg.write_frames(
        str(path),
        (WIDTH, HEIGHT),
        fps=fps,
        codec="libx264",
        macro_block_size=1,
        quality=None,
        output_params=["-crf", "17", "-preset", "fast", "-movflags", "+faststart"],
    )


def encode(path, task, timeline, frames, traces, metrics):
    signals = [signal(task, data) for data in traces]
    writer = movie_writer(path)
    writer.send(None)
    try:
        for idx, (step, slow) in enumerate(timeline.items()):
            image = layout(task, frames[:, idx], signals, metrics, step, slow)
            raw = image.tobytes()
            writer.send(raw)
        for _ in range(FPS):
            writer.send(raw)
    finally:
        writer.close()


def render_pair(path, task, levels, simulate, report, n):
    timeline = times(task, n)
    with TemporaryDirectory() as tmp:
        frames, traces = capture_pair(Path(tmp), task, levels, simulate, timeline)
        metrics = [report(task, data) for data in traces]
        encode(path, task, timeline, frames, traces, metrics)
        del frames
    return traces


def combine(movies: list[Path], path: Path):
    with TemporaryDirectory() as tmp:
        # Use neutral local names to avoid interpreting paths in the concat file.
        for i, movie in enumerate(movies):
            (Path(tmp) / f"{i}.mp4").symlink_to(movie.resolve())
        manifest = Path(tmp) / "movies.txt"
        manifest.write_text("".join(f"file '{i}.mp4'\n" for i in range(len(movies))))
        subprocess.run(
            [
                imageio_ffmpeg.get_ffmpeg_exe(),
                "-v",
                "error",
                "-y",
                "-f",
                "concat",
                "-i",
                str(manifest),
                "-c",
                "copy",
                "-movflags",
                "+faststart",
                str(path),
            ],
            check=True,
        )
