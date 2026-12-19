"""Guided calibration for a fixed UVC camera. See docs/camera-calibration.md."""

from __future__ import annotations

import argparse
import base64
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import tomli_w

from hardware import Calibration, Setup
from hardware.camera_calibration import CameraCalibration, board_image, fit_extrinsics, fit_intrinsics, verify
from hardware.camera_capture import Preview, frames

HARDWARE = Path(__file__).resolve().parents[2]
OUTPUT = HARDWARE / "outputs/camera-calibration"


def write_board(folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    png = cv2.imencode(".png", board_image())[1].tobytes()
    (folder / "board.png").write_bytes(png)
    page = folder / "board.html"
    page.write_text(f"""<!doctype html>
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>ChArUco 7 × 5 · tap for full screen</title>
<style>
body {{margin:0;background:white;overflow:hidden}}
img {{display:block;width:100vw;height:100dvh;object-fit:contain;user-select:none}}
</style>
<img alt="7 by 5 calibration board" src="data:image/png;base64,{base64.b64encode(png).decode()}">
<script>document.onclick = () => document.documentElement.requestFullscreen?.()</script>""")
    print(
        f"{page}\n{folder / 'board.png'}\nDisplay full screen, lock rotation and brightness, measure the seven-square span / 7."
    )


def check_settings(record: Calibration, device: str, settings: dict) -> None:
    if record.device != device or record.data["settings"] != settings:
        raise ValueError("camera or stream settings changed, rerun intrinsics")


def _square(preview: Preview, initial: float | None) -> float:
    while True:
        value = preview.ask(
            "Measured square side in mm (width of the grid ÷ 7).\nConfirm the current display scale.",
            1,
            str(initial) if initial else "",
        )[0]
        if value > 0:
            return float(value)


def _table(preview: Preview, previous: list[float] | None) -> np.ndarray:
    initial = "" if previous is None else " ".join(f"{v:g}" for v in previous)
    while True:
        edges = preview.ask(
            f"Distances from {preview.reference} to the four table edges (mm)\n"
            "Enter four positive distances in this order\nback   front   right   left",
            4,
            initial,
        )
        if np.all(edges > 0):
            return edges


def _record_result(setup: Setup, folder: Path, record: Calibration, reference: str) -> None:
    data = record.data
    camera = CameraCalibration.from_record(record)
    x0, x1, y0, y1 = data["table_bounds_mm"]
    quality = ", ".join(f"{k} = {v:.4f}" for k, v in record.quality.items())
    summary = f"""
## {datetime.now().date()} {record.device} calibration

- {record.method}, {camera.size}, focus {data["focus"]}, field of view {data["fov"]}.
- K {data["K"]}, distortion {data["distortion"]}.
- Camera position {camera.position_m.round(6)} m, viewing direction {camera.rotation[:, 2].round(6)}.
- Table {x1 - x0:g} × {y1 - y0:g} mm. Base origin {-x0:g} mm from back and {-y0:g} mm from right.
  Measurement reference {reference} at {data["datum_mm"]} mm in base.
- {quality}. Checks {data["errors_mm"]} mm.
- Verification captures in `{folder}`.
"""
    print(summary)
    with (setup.dir / "notes.md").open("a") as notes:
        notes.write(summary)


def calibrate(args: argparse.Namespace, datum_mm: np.ndarray, reference: str) -> None:
    setup = Setup.load(args.setup)
    device = args.camera
    settings = setup.device(device)
    if settings.get("driver") != "uvc" or Path(device).name != device:
        raise ValueError("select a UVC camera from the setup")
    directory = setup.dir / "calibration"
    intrinsics = directory / f"{device}.intrinsics.toml"
    candidate = directory / f"{device}.pose.toml"
    active = directory / f"{device}.toml"
    folder = OUTPUT / setup.dir.name / device / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    folder.mkdir(parents=True)
    print(f"Captures in {folder}")
    stage = args.stage
    previous = {}
    if args.reuse_marks:
        previous = Calibration.load(active, "camera", 1).data
        if previous["datum_mm"] != datum_mm.tolist():
            raise ValueError("measurement reference changed, measure fresh marks")
    if stage not in ("all", "intrinsics"):
        lens = Calibration.load(intrinsics, "camera_intrinsics", 1)
        check_settings(lens, device, settings)
        if (args.focus and args.focus != lens.data["focus"]) or (args.fov and args.fov != lens.data["fov"]):
            raise ValueError("focus or field of view changed, rerun intrinsics")
    if stage == "verify":
        pose = Calibration.load(candidate, "camera", 1)
        check_settings(pose, device, settings)
        if pose.data["intrinsics_created"] != lens.created or pose.data["K"] != lens.data["K"]:
            raise ValueError("lens has changed since pose measurement, rerun extrinsics")
    with frames(setup, device, args.use_running) as stream:
        # Fail on missing/stalled hardware before showing any measurement dialogs.
        next(stream)
        preview = Preview(stream, folder, datum_mm, reference)
        try:
            if stage != "verify":
                initial = None if stage in ("all", "intrinsics") else lens.data["square_mm"]
                square = _square(preview, previous.get("pose_square_mm", initial))
            if stage in ("all", "intrinsics"):
                lens = preview.capture(
                    "intrinsics", lambda views: fit_intrinsics(device, settings, views, square, args.focus, args.fov)
                )
                lens.data["intrinsics_captures"] = str(folder)
                lens.save(folder / "intrinsics.toml")
                lens.save(intrinsics)
                print(lens.quality, lens.data["K"], lens.data["distortion"])
                if stage == "intrinsics":
                    return
            if stage != "verify":
                pose = preview.capture(
                    "extrinsics",
                    lambda samples: fit_extrinsics(lens, samples, square),
                    marks=previous.get("origins_mm"),
                )
                pose.data["pose_captures"] = str(folder)
                pose.save(folder / "pose.toml")
                pose.save(candidate)
                print(pose.quality, pose.data["position_m"])
                if stage == "extrinsics":
                    return
            distances = _table(preview, previous.get("edge_distances_mm"))
            bounds = distances * [-1, 1, -1, 1] + datum_mm[[0, 0, 1, 1]]
            pose.data.update(
                table_bounds_mm=bounds.tolist(),
                edge_distances_mm=distances.tolist(),
                datum_mm=datum_mm.tolist(),
                verification_captures=str(folder),
            )
            (folder / "table.toml").write_text(tomli_w.dumps({"bounds_mm": bounds.tolist()}))
            result = preview.capture(
                "verify",
                lambda samples: verify(pose, samples),
                CameraCalibration.from_record(pose),
                bounds,
                marks=previous.get("checks_mm"),
            )
            result.save(folder / "verified.toml")
            result.save(active)
            _record_result(setup, folder, result, reference)
            print(f"Verified and saved {active}")
        finally:
            preview.root.destroy()


def parser_for_camera(*extra_stages: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage",
        choices=["board", "all", "intrinsics", "extrinsics", "verify", "moved", *extra_stages],
        help="all runs every stage, moved reuses the lens and repeats pose and checks",
    )
    parser.add_argument("--setup", type=Path, help="setup directory or setup.toml")
    parser.add_argument("--camera", default="scene_camera", help="UVC device name")
    parser.add_argument("--focus", help="fixed focus or manual focus setting to record")
    parser.add_argument("--fov", help="field of view / crop setting to record")
    parser.add_argument(
        "--reuse-marks",
        action="store_true",
        help="prefill the last measured marks in order if the base and table are unchanged",
    )
    parser.add_argument(
        "--use-running",
        action="store_true",
        help="subscribe to an existing robotd instead of starting camera-only robotd",
    )
    return parser


def run(parser: argparse.ArgumentParser, args: argparse.Namespace, datum_mm: np.ndarray, reference: str) -> None:
    if args.stage == "board":
        write_board(OUTPUT)
        return
    if not args.setup:
        parser.error("specify --setup")
    if args.stage in ("intrinsics", "all") and not (args.focus and args.fov):
        parser.error("record --focus and --fov before fitting intrinsics")
    try:
        calibrate(args, datum_mm, reference)
    except KeyboardInterrupt:
        parser.exit(130, "Calibration cancelled.\n")
    except (ImportError, KeyError, OSError, ValueError, RuntimeError, cv2.error) as error:
        parser.error(str(error))


def main() -> None:
    parser = parser_for_camera()
    run(parser, parser.parse_args(), np.zeros(3), "base origin on table")
