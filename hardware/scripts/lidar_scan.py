# /// script
# requires-python = ">=3.11"
# dependencies = ["mcap>=1.2", "numpy>=1.26", "rerun-sdk==0.43.2"]
# ///
"""Record a lidar for a while, then show every point it measured at once in Rerun.

    uv run hardware/scripts/lidar_scan.py                       # a minute, then opens the viewer
    uv run hardware/scripts/lidar_scan.py --seconds 20
    uv run hardware/scripts/lidar_scan.py --replay SCAN.mcap    # show an earlier recording

Records through robotd and robotlog to <setup>/recordings/scan-<time>.mcap. Uses robotd if it is already running
(e.g. under robot-launch), else starts it for the recording. Ctrl-C ends the recording early and shows what there is.

All turns are drawn in the lidar's own frame, so keep it still while recording: nothing here tracks its motion, and
moving it smears the walls. A planar lidar held still sees one slice of the room, at its own height.
"""

import argparse
import json
import signal
import subprocess
import sys
import tempfile
import threading
import time
import tomllib
from pathlib import Path

import numpy as np
from mcap.reader import make_reader

REPOSITORY = Path(__file__).resolve().parents[2]
RUNTIME = REPOSITORY / "elbows_rt"
BINARIES = RUNTIME / "target" / "release"
LIDAR_DRIVERS = {"ldrobot"}
ROBOTD_START_TIMEOUT_S = 40.0
# Weak to strong returns (or early to late); the same colours as robotview.
COLOURS = np.array([[90, 80, 200], [35, 145, 200], [80, 200, 120], [253, 231, 37]], dtype=float)
FULL_INTENSITY = 255.0


def find_lidar(setup: dict, wanted: str | None) -> str:
    """The lidar to record: `wanted`, or the only one robotd runs in this setup."""
    devices = setup.get("devices", {})
    running = setup["robotd"].get("devices", [])
    lidars = [name for name in running if devices.get(name, {}).get("driver") in LIDAR_DRIVERS]
    if wanted is not None:
        if wanted not in lidars:
            raise SystemExit(f"robotd runs no lidar named {wanted!r} in this setup; it runs {lidars}")
        return wanted
    if len(lidars) != 1:
        raise SystemExit(f"choose one with --lidar: robotd runs {lidars} in this setup")
    return lidars[0]


def robotd_is_running(robot: str) -> bool:
    status = subprocess.run([BINARIES / "robotctl", "--robot", robot, "status"], check=False, capture_output=True)
    return status.returncode == 0


def start_robotd(setup_path: Path, robot: str) -> subprocess.Popen:
    """Start robotd and wait until the lidar streams. Its later messages, except routine status, go to stderr."""
    process = subprocess.Popen(
        [BINARIES / "robotd", "--setup", setup_path], stderr=subprocess.PIPE, text=True, start_new_session=True
    )
    ready = threading.Event()

    def relay() -> None:
        for line in process.stderr:
            if line.startswith(f"robotd: {robot} at "):
                ready.set()
            elif not line.startswith("robotd: disabled plan"):
                sys.stderr.write(line)

    threading.Thread(target=relay, daemon=True).start()
    deadline = time.monotonic() + ROBOTD_START_TIMEOUT_S
    try:
        while not ready.wait(0.1):
            if process.poll() is not None:
                raise SystemExit(f"robotd exited with status {process.returncode}")
            if time.monotonic() > deadline:
                raise SystemExit("robotd didn't start in time")
    except BaseException:
        stop(process)
        raise
    return process


def stop(process: subprocess.Popen) -> None:
    if process.poll() is None:
        process.send_signal(signal.SIGTERM)
    process.wait()


def record(setup_path: Path, robot: str, lidar: str, seconds: float, output: Path) -> None:
    """Record `lidar` to `output`, for `seconds` or until Ctrl-C or robotd stops."""
    robotd = None if robotd_is_running(robot) else start_robotd(setup_path, robot)
    # A flag, not KeyboardInterrupt: `uv run` passes Ctrl-C on a second time, which would interrupt the cleanup.
    interrupted = threading.Event()
    previous_handler = signal.signal(signal.SIGINT, lambda signum, frame: interrupted.set())
    try:
        with tempfile.TemporaryDirectory() as folder:
            # Only this lidar, whatever the rig's own [robotlog] table selects.
            selection = f'[robotd]\nname = "{robot}"\n[robotlog]\ntopics = []\nlidars = ["{lidar}"]\n'
            (Path(folder) / "setup.toml").write_text(selection)
            command = [BINARIES / "robotlog", "--setup", folder, "--save", output, "--duration", str(seconds)]
            robotlog = subprocess.Popen(command, start_new_session=True)
            try:
                while robotlog.poll() is None:
                    if interrupted.is_set():
                        print("stopping early", file=sys.stderr)
                        break
                    if robotd is not None and robotd.poll() is not None:
                        print("robotd stopped early: showing what was recorded until then", file=sys.stderr)
                        break
                    time.sleep(0.1)
            finally:
                stop(robotlog)
        if robotlog.returncode != 0:
            raise SystemExit(f"robotlog exited with status {robotlog.returncode}")
    finally:
        if robotd is not None:
            stop(robotd)
        signal.signal(signal.SIGINT, previous_handler)


def read_scans(path: Path) -> dict[str, list[dict]]:
    """Every turn in a recording, by lidar."""
    scans: dict[str, list[dict]] = {}
    with path.open("rb") as file:
        for _, channel, message in make_reader(file).iter_messages():
            if channel.topic.startswith("scan/"):
                scans.setdefault(channel.topic.removeprefix("scan/"), []).append(json.loads(message.data))
    return scans


def merge(scans: list[dict]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Every point that returned something: positions (n, 3) in metres, intensities, and seconds since the first turn."""

    def column(key: str) -> np.ndarray:
        return np.concatenate([np.array(scan[key], dtype=float) for scan in scans])  # null becomes NaN

    angle = column("angle")
    distance = column("range")
    start_ns = scans[0]["stamp_ns"]
    seconds = np.concatenate([np.full(scan["n"], (scan["stamp_ns"] - start_ns) * 1e-9) for scan in scans])
    positions = np.column_stack([distance * np.cos(angle), distance * np.sin(angle), np.zeros_like(distance)])
    returned = np.isfinite(distance)
    return positions[returned], column("intensity")[returned], seconds[returned]


def colours(fraction: np.ndarray) -> np.ndarray:
    """RGB for values from 0 to 1."""
    stops = np.linspace(0.0, 1.0, len(COLOURS))
    channels = [np.interp(fraction, stops, COLOURS[:, channel]) for channel in range(3)]
    return np.column_stack(channels).round().astype(np.uint8)


def show(scans: dict[str, list[dict]], colour_by: str, save: Path | None) -> None:
    import rerun as rr
    import rerun.blueprint as rrb

    views = [rrb.Spatial3DView(name=lidar, contents=f"/lidars/{lidar}/**") for lidar in scans]
    blueprint = rrb.Blueprint(rrb.Horizontal(*views), collapse_panels=True)
    rr.init("lidar_scan")
    if save is None:
        rr.spawn(default_blueprint=blueprint)
    else:
        rr.save(save, default_blueprint=blueprint)
    rr.log("/", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
    for lidar, turns in scans.items():
        positions, intensity, seconds = merge(turns)
        fraction = (
            intensity / FULL_INTENSITY if colour_by == "intensity" else seconds / max(seconds.max(initial=0), 1e-9)
        )
        points = rr.Points3D(positions, colors=colours(fraction), radii=rr.Radius.ui_points(1.0))
        rr.log(f"lidars/{lidar}/points", points, static=True)
        front = rr.Arrows3D(vectors=[[0.15, 0.0, 0.0]], colors=[[230, 80, 60]])
        rr.log(f"lidars/{lidar}/front", front, static=True)
        duration = (turns[-1]["stamp_ns"] - turns[0]["stamp_ns"]) * 1e-9
        print(f"{lidar}: {len(positions)} points from {len(turns)} turns over {duration:.1f} s")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--setup", type=Path, default=REPOSITORY / "hardware/setups/lidar", help="rig directory")
    parser.add_argument("--lidar", help="device name, if the setup has several")
    parser.add_argument("--seconds", type=float, default=60.0, help="how long to record (default: 60)")
    parser.add_argument("--replay", type=Path, metavar="MCAP", help="show this recording instead of making one")
    parser.add_argument("--colour", choices=["intensity", "time"], default="intensity")
    parser.add_argument("--save", type=Path, metavar="RRD", help="write a Rerun file instead of opening the viewer")
    args = parser.parse_args()
    if not args.seconds > 0:
        parser.error("--seconds must be positive")

    recording = args.replay
    if recording is None:
        setup_file = args.setup / "setup.toml" if args.setup.is_dir() else args.setup
        setup = tomllib.loads(setup_file.read_text())
        lidar = find_lidar(setup, args.lidar)
        build = ["cargo", "build", "--release", "--locked", "--quiet"]
        packages = [option for name in ("robotd", "robotlog", "robotctl") for option in ("-p", name)]
        subprocess.run([*build, *packages], cwd=RUNTIME, check=True)
        folder = setup_file.parent / "recordings"
        folder.mkdir(exist_ok=True)
        recording = folder / f"scan-{time.strftime('%Y%m%d-%H%M%S')}.mcap"
        record(setup_file, setup["robotd"]["name"], lidar, args.seconds, recording)
        print(f"recorded {recording}")
    scans = read_scans(recording)
    if not scans:
        raise SystemExit(f"no lidar scans in {recording}")
    show(scans, args.colour, args.save)


if __name__ == "__main__":
    main()
