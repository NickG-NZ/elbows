"""SO-101 BRIO 301 workflow and catch-roll scene export. No robot control."""

from __future__ import annotations

import re
import tomllib
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from hardware import Calibration, Setup
from hardware.camera_calibration import CameraCalibration
from hardware.camera_cli import HARDWARE, check_settings, parser_for_camera, run

RIG = HARDWARE / "setups/so101"
DEVICE = "scene_camera"
# Both SO-101 URDFs put shoulder_pan here relative to base_link. The datum is on the tabletop.
PIVOT_MM = np.array([38.8353, 0, 0])


def calibrated_xml(xml: str, camera: CameraCalibration, date: str) -> str:
    """Replace only the generated camera. MuJoCo looks along -z with y up."""

    def vector(values):
        return " ".join(f"{x:.10g}" for x in values)

    axes = np.concatenate((camera.rotation[:, 0], -camera.rotation[:, 1]))
    camera_xml = (
        f"    <!-- Calibrated {date} from hardware/setups/so101/calibration/scene_camera.toml -->\n"
        f'    <camera name="scene_camera" pos="{vector(camera.position_m)}" '
        f'xyaxes="{vector(axes)}" fovy="{camera.fovy:.10g}"/>'
    )
    previous = r'(?m)^    <!-- Calibrated .* from hardware/setups/so101/calibration/scene_camera.toml -->\n    <camera name="scene_camera" .*/>$'
    if re.search(previous, xml):
        return re.sub(previous, camera_xml, xml, count=1)
    if 'name="scene_camera"' in xml or xml.count("</worldbody>") != 1:
        raise ValueError("unexpected scene or existing unmarked scene_camera, check XML")
    return xml.replace("  </worldbody>", f"\n{camera_xml}\n  </worldbody>")


def render(scene_path: Path, size: tuple[int, int], joints: list[float] | None) -> np.ndarray:
    """Render at supplied joint angles. Camera-only robotd joint readings are synthetic."""
    import torch
    from elbows_sim.backends.mujoco_cpu import MujocoSim
    from elbows_sim.tasks.so101_catch_roll import READY_POSE, So101CatchRoll

    original = So101CatchRoll().scene
    scene = replace(original, assets={"mjcf": scene_path}, cameras=(*original.cameras, DEVICE))
    sim = MujocoSim(scene, 1)
    try:
        ids = torch.tensor([0])
        q = torch.tensor([READY_POSE if joints is None else joints], dtype=torch.float32)
        sim.set_joint_state(ids, q, torch.zeros_like(q))
        # Remove the task cylinder from the comparison frame only.
        state = sim.body_state("object").clone()
        state[:, 2] = -10
        sim.set_body_state("object", ids, state)
        rgb = sim.render(DEVICE, width=size[0], height=size[1])[0].numpy()
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    finally:
        sim.close()


def compare(joints: list[float] | None, write_scene: bool) -> None:
    from elbows_sim.scenes import ARM_TABLETOP_ROLL
    from elbows_sim.tasks.so101_catch_roll import TABLE_X, TABLE_Y

    record = Calibration.load(RIG / "calibration/scene_camera.toml", "camera", 1)
    check_settings(record, DEVICE, Setup.load(RIG).device(DEVICE))
    camera = CameraCalibration.from_record(record)
    folder = Path(record.data["verification_captures"])
    checks = tomllib.loads((folder / "verify/samples.toml").read_text())["samples"]
    path = folder / "verify" / checks[-1]["image"]
    frame = cv2.imread(str(path))
    if frame is None:
        raise FileNotFoundError(path)
    real = camera.undistort_for_sim(frame)
    scene = folder / "arm_tabletop_roll.xml"
    xml = calibrated_xml(ARM_TABLETOP_ROLL.read_text(), camera, str(record.created.astimezone().date()))
    scene.write_text(xml)
    simulated = render(scene, camera.size, joints)
    overlay = cv2.addWeighted(real, 0.55, simulated, 0.45, 0)
    if joints is None:
        cv2.putText(
            overlay,
            "Reference arm pose - compare table and base only",
            (10, 23),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 200, 255),
            2,
            cv2.LINE_AA,
        )
    for name, image in [("undistorted", real), ("sim", simulated), ("overlay", overlay)]:
        if not cv2.imwrite(str(folder / f"{name}.png"), image):
            raise OSError(f"could not save {name}.png")
    difference = np.array(record.data["table_bounds_mm"]) - np.array([*TABLE_X, *TABLE_Y]) * 1000
    print(f"Measured minus simulated [xmin xmax ymin ymax] mm: {difference.round(2)}")
    print(f"Overlay: {folder / 'overlay.png'}\nScene: {scene}")
    if write_scene:
        ARM_TABLETOP_ROLL.write_text(xml)
        print(f"Updated {ARM_TABLETOP_ROLL}")


def main() -> None:
    parser = parser_for_camera("sim")
    parser.description = f"{__doc__} Use sim to render the last verified calibration without capturing."
    parser.set_defaults(setup=RIG)
    parser.add_argument(
        "--joints", type=float, nargs=6, help="joint angles in radians matching the last verification image"
    )
    parser.add_argument(
        "--write-scene", action="store_true", help="install the verified camera in the catch-roll XML after rendering"
    )
    args = parser.parse_args()
    if args.setup != RIG or args.camera != DEVICE:
        parser.error("use camera-calibrate for a different setup or device")
    if args.stage in ("all", "intrinsics") and Setup.load(RIG).device(DEVICE).get("name") == "BRIO 301":
        args.focus = args.focus or "fixed"
        args.fov = args.fov or "nominal diagonal 70 deg, native robotd stream"
    if args.stage != "sim":
        run(parser, args, PIVOT_MM, "shoulder pivot projected onto table")
    if args.stage in ("sim", "all", "moved", "verify"):
        try:
            compare(args.joints, args.write_scene)
        except (OSError, ValueError, KeyError, RuntimeError) as error:
            parser.error(str(error))
