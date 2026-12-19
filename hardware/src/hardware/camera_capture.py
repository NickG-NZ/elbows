"""Local camera-only robotd session and live ChArUco capture. No control or motor interfaces."""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import time
import tomllib
from contextlib import contextmanager
from pathlib import Path

import cv2
import numpy as np
import tomli_w

from hardware import Setup
from hardware.camera_calibration import BOARD, CORNERS, CameraCalibration, coverage, detect
from hardware.launch import RUNTIME


def camera_setup(settings: dict, device: str, name: str) -> dict:
    """Build a fresh setup containing exactly one UVC device, with isolated topics and no motor bus."""
    if settings.get("driver") != "uvc":
        raise ValueError("expected a UVC camera")
    return {
        "robotd": {
            "name": name,
            "devices": [device],
            "joints": ["placeholder"],
            "net": {"listen": ["tcp/127.0.0.1:0"]},
        },
        "devices": {device: settings},
    }


@contextmanager
def frames(setup: Setup, camera: str, use_running: bool):
    """Read the named local topic. Only stop the dedicated daemon started here."""
    from elbows_rt import Node

    settings = setup.device(camera)
    child = None
    with tempfile.TemporaryDirectory() as folder:
        if use_running:
            name = tomllib.loads((setup.dir / "setup.toml").read_text())["robotd"]["name"]
        else:
            name = f"calibration_{os.getpid()}"
            config = camera_setup(settings, camera, name)
            Path(folder, "setup.toml").write_text(tomli_w.dumps(config))
            binary = RUNTIME / "target/release/robotd"
            if not binary.exists():
                raise FileNotFoundError("build robotd with cargo build --release --locked -p robotd in elbows_rt")
            child = subprocess.Popen([binary, "--setup", folder])
        try:
            node = Node(name, "calibration")
            stream = node.subscriber(f"camera/{camera}")
            yield next_frames(stream, child, (settings["width"], settings["height"]))
        finally:
            if child is not None:
                child.terminate()
                try:
                    child.wait(timeout=4)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()


def next_frames(stream, child: subprocess.Popen | None, size: tuple[int, int]):
    last_seq = None
    deadline = time.monotonic() + 10
    while True:
        if child is not None and child.poll() is not None:
            raise RuntimeError("camera-only robotd exited, check the camera connection and log above")
        if time.monotonic() > deadline:
            raise TimeoutError("no fresh frames from robotd, check USB, privacy permissions and camera topic")
        frame = stream.latest()
        if (
            frame is None
            or frame.seq == last_seq
            or time.clock_gettime_ns(time.CLOCK_MONOTONIC) - frame.stamp_ns > 250_000_000
        ):
            time.sleep(0.005)
            continue
        image = cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2BGR)
        if image.shape[1::-1] != size:
            raise ValueError(f"expected {size}, got {image.shape[1::-1]}")
        last_seq = frame.seq
        yield frame.seq, frame.stamp_ns, image
        deadline = time.monotonic() + 3


def mark_table(image: np.ndarray, model: CameraCalibration, bounds_mm: np.ndarray, datum_mm: np.ndarray) -> None:
    """Raw image overlay of measured edges, base origin and physical measurement reference."""
    x0, x1, y0, y1 = bounds_mm / 1000
    edges = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    # Subdivide straight lines before applying lens distortion. Clip at the camera plane.
    for start, end in zip(edges, edges[1:] + edges[:1]):
        xyz = np.column_stack([np.linspace(start, end, 101), np.zeros(101)])
        visible = xyz[(xyz - model.position_m) @ model.rotation[:, 2] > 0.05]
        if len(visible) > 1:
            uv = model.project(visible).clip(-1e6, 1e6).round().astype(np.int32)
            cv2.polylines(image, [uv], False, (0, 220, 255), 2, cv2.LINE_AA)
    base, reference = model.project(np.array([np.zeros(3), datum_mm]) / 1000).round().astype(int)
    cv2.drawMarker(image, tuple(base), (255, 150, 0), cv2.MARKER_CROSS, 18, 2)
    cv2.circle(image, tuple(reference), 5, (0, 255, 100), 2)


class Preview:
    """Native-size preview so a click is a raw pixel. Tk also works with headless OpenCV wheels."""

    def __init__(self, source, folder: Path, datum_mm: np.ndarray, reference: str):
        import tkinter as tk
        from tkinter import ttk

        self.source = source
        self.folder = folder
        self.datum = datum_mm
        self.reference = reference
        # uv's macOS Python can look for Tcl scripts relative to the venv executable.
        for library, version in [("tcl", tk.TclVersion), ("tk", tk.TkVersion)]:
            scripts = Path(sys.base_prefix) / "lib" / f"{library}{version}"
            if scripts.is_dir():
                os.environ.setdefault(f"{library.upper()}_LIBRARY", str(scripts))
        self.root = tk.Tk()
        self.root.title("Camera calibration")
        self.help = ttk.Label(self.root, justify="left", padding=8)
        self.help.pack(anchor="w")
        self.image = tk.Label(self.root, borderwidth=0, highlightthickness=0)
        self.image.pack()
        self.status = ttk.Label(self.root, padding=8)
        self.status.pack(anchor="w")
        self.event = None
        self.root.protocol("WM_DELETE_WINDOW", lambda: self.action("quit"))
        for key, action in [("space", "capture"), ("Return", "fit"), ("BackSpace", "undo"), ("Escape", "quit")]:
            self.root.bind(f"<{key}>", lambda _, a=action: self.action(a))
        self.image.bind("<Button-1>", lambda event: self.action((event.x, event.y)))
        self.detector = cv2.aruco.CharucoDetector(BOARD)

    def action(self, event):
        self.event = event

    def ask(self, prompt: str, count: int, initial: str = "") -> np.ndarray:
        from tkinter.simpledialog import askstring

        while True:
            answer = askstring("Millimetres", prompt, initialvalue=initial, parent=self.root)
            if answer is None:
                raise KeyboardInterrupt
            try:
                values = np.array(answer.replace(",", " ").split(), dtype=float)
            except ValueError:
                values = np.array([])
            if len(values) == count and np.isfinite(values).all():
                return values
            self.warn(f"Enter {count} numbers separated by spaces.")

    def warn(self, message: str):
        from tkinter.messagebox import showwarning

        showwarning("Check measurements", message, parent=self.root)

    def show(self, image: np.ndarray, status: str):
        from tkinter import PhotoImage

        # PPM avoids PNG compression on every preview frame.
        self.photo = PhotoImage(data=cv2.imencode(".ppm", image)[1].tobytes(), format="PPM")
        self.image.configure(image=self.photo)
        self.status.configure(text=status)
        self.root.update()
        event, self.event = self.event, None
        if event == "quit":
            raise KeyboardInterrupt
        return event

    def _board(self, preview: np.ndarray, stamp: int, views: list[np.ndarray] | None) -> tuple[np.ndarray | None, str]:
        """Annotate all detections, returning only a stable, distinct set of corners."""
        points = detect(self.detector, preview)
        if views is not None:
            w, h = preview.shape[1::-1]
            for ok, (x, y) in zip(coverage(views, (w, h)), [(0, 0), (w, 0), (0, h), (w, h)]):
                corner = (w // 4 if x == 0 else w * 3 // 4, h // 4 if y == 0 else h * 3 // 4)
                cv2.rectangle(preview, (x, y), corner, (0, 220, 80) if ok else (0, 150, 255), 2)
        if points is None:
            self.steady = None
            return None, "Need all 24 corners"
        cv2.aruco.drawDetectedCornersCharuco(preview, points[:, None], np.arange(len(CORNERS), dtype=np.int32))
        if self.steady is None or np.linalg.norm(self.steady[1] - points, axis=1).mean() > 1.2:
            self.steady = stamp, points
        if views and any(np.linalg.norm(view - points, axis=1).mean() < 18 for view in views):
            return None, "Move to a new viewpoint"
        if stamp - self.steady[0] < 400_000_000:
            return None, "Hold still"
        return points, "Ready"

    def _measure(self, label: str, index: int, marks: list[list[float]]) -> np.ndarray:
        """Offer previous tape marks for confirmation when only the camera moved."""
        initial = ""
        if index < len(marks):
            initial = " ".join(f"{v:g}" for v in marks[index] - self.datum)
        return self.datum + self.ask(
            f"{label} {index + 1} · x y z in mm from {self.reference}\n"
            "x forward, y left, z above table (include screen height)\n"
            "Confirm the same mark or enter a new measurement.",
            3,
            initial,
        )

    def capture(
        self,
        stage: str,
        solve,
        model: CameraCalibration | None = None,
        bounds: np.ndarray | None = None,
        marks: list[list[float]] | None = None,
    ):
        """Keep the current views on a failed fit, allowing undo and retakes."""
        intrinsic = stage == "intrinsics"
        directions = {
            "intrinsics": "Hold steady for automatic capture. Aim for 25 views, all four corners, varied distance and tilt.\n"
            "Tilt up to 45°. Keep the whole board visible. Green boxes show covered corners.",
            "extrinsics": "Lay the board flat. Screen right points forward (+x), screen down points to robot right (−y).\n"
            "Space captures a placement. Measure the marked outer corner at 3–4 positions.",
            "verify": "Click a measured point on a small object. Repeat at 3+ locations. Gold shows measured edges.\n"
            "Blue cross marks the base origin. Green circle marks the measurement reference.",
        }
        self.help.configure(text=directions[stage] + "\nReturn to finish     Delete to undo     Esc to cancel")
        self.steady = None
        samples, metadata = [], []
        folder = self.folder / stage
        folder.mkdir()
        manifest = folder / "samples.toml"
        for seq, stamp, image in self.source:
            preview = image.copy()
            if model is not None:
                mark_table(preview, model, bounds, self.datum)
                status = "Click to record"
            else:
                points, status = self._board(preview, stamp, samples if intrinsic else None)
            event = self.show(preview, f"{stage}    {len(samples)} saved    {status}")
            if event == "fit":
                try:
                    return solve(samples)
                except (ValueError, cv2.error) as error:
                    self.warn(str(error))
                continue
            if event == "undo" and samples:
                samples.pop()
                metadata.pop()
                manifest.write_text(tomli_w.dumps({"samples": metadata}))
                continue

            path = folder / f"{seq}.png"
            item = {"image": path.name, "stamp_ns": stamp}
            if model is not None:
                if not isinstance(event, tuple):
                    continue
                xyz = self._measure("Clicked point", len(samples), marks or [])
                try:
                    found = model.pixel_to_plane(*event, xyz[2] / 1000) * 1000
                except ValueError as error:
                    self.warn(str(error))
                    continue
                error_mm = np.linalg.norm(found - xyz)
                print(f"Measured {xyz} mm, recovered {found.round(2)} mm, error {error_mm:.2f} mm")
                cv2.drawMarker(preview, event, (0, 0, 255), cv2.MARKER_CROSS, 12)
                if not cv2.imwrite(str(folder / f"{seq}-overlay.png"), preview):
                    raise OSError("could not save check overlay")
                samples.append((xyz, np.array(event)))
                item.update(xyz_mm=xyz.tolist(), pixel=np.asarray(event).tolist(), error_mm=float(error_mm))
            elif points is None:
                continue
            elif intrinsic:
                samples.append(points)
                self.root.bell()
            elif event == "capture":
                xyz = self._measure("Marked outer corner", len(samples), marks or [])
                samples.append((xyz, points))
                item.update(xyz_mm=xyz.tolist())
            else:
                continue
            if not cv2.imwrite(str(path), image):
                raise OSError(f"could not write {path}")
            metadata.append(item)
            manifest.write_text(tomli_w.dumps({"samples": metadata}))
        raise RuntimeError("camera stream ended before calibration was complete")
