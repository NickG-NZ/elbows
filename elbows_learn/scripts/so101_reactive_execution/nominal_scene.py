"""Passive tabletop scenes for arm-induced failures. SI units, no timed events."""

import math
import xml.etree.ElementTree as ET
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from carry import HZ, SUBSTEPS
from elbows_sim.tasks.so101_catch_roll import So101CatchRoll

from elbows_sim import make_sim

BLUE = ".025 .42 .72 1"
CORAL = ".97 .22 .08 1"
GOLD = "1 .63 .08 1"
INK = ".052 .092 .135 1"
STEEL = ".39 .49 .57 1"
TEAL = ".05 .47 .47 1"
WHITE = ".94 .91 .8 1"
TARGET = (0.240, -0.200)  # Destination pad centre on the tabletop.
TASKS = ("umbrellas", "shutter", "grasp")


def vec(x):
    return " ".join(f"{v:.9g}" for v in x)


def detail(parent, kind, pos, size, color, **attrs):
    """Render trim without changing body inertia or collision surfaces."""
    return ET.SubElement(
        parent,
        "geom",
        type=kind,
        pos=vec(pos),
        size=vec(size),
        rgba=color,
        mass="0",
        contype="0",
        conaffinity="0",
        **attrs,
    )


def camera(world, eye, target, fovy, name: str = "main"):
    z = np.subtract(eye, target)
    x = np.cross([0, 0, 1], z)
    y = np.cross(z, x)
    ET.SubElement(world, "camera", name=name, pos=vec(eye), xyaxes=vec([*x, *y]), fovy=str(fovy))


def umbrella(world, name, pos, tilt, length, color, mass):
    body = ET.SubElement(world, "body", name=name, pos=vec(pos), euler=vec([tilt, 0, 0]))
    ET.SubElement(body, "freejoint")
    # A round folded canopy and a rubber grip. The hook is decorative.
    h = length * 0.72
    ET.SubElement(
        body,
        "geom",
        name=f"{name}_fabric",
        type="cylinder",
        size=vec([0.015, h / 2]),
        pos=vec([0, 0, h / 2]),
        mass=str(mass * 0.64),
        friction=".75 .002 .0002",
        rgba=color,
    )
    ET.SubElement(
        body,
        "geom",
        name=f"{name}_grip",
        type="cylinder",
        size=vec([0.013, (length - h) / 2]),
        pos=vec([0, 0, (length + h) / 2]),
        mass=str(mass * 0.36),
        friction="1.5 .007 .001",
        condim="4",
        rgba=INK,
    )
    for i in range(10):
        phi = i * math.pi / 5
        detail(body, "capsule", (0.0138 * math.sin(phi), 0.0138 * math.cos(phi), h / 2), (0.0025, h / 2 - 0.005), color)
    for z, r, b, c in [
        (0.004, 0.0154, 0.004, INK),
        (0.65 * h, 0.0168, 0.006, INK),
        (0.65 * h + 0.004, 0.017, 0.001, WHITE),
        (h - 0.005, 0.0167, 0.005, color),
        (h + 0.005, 0.0135, 0.004, GOLD),
        (length - 0.008, 0.0135, 0.003, color),
    ]:
        detail(body, "cylinder", (0, 0, z), (r, b), c)
    # Hook arcs away from the other handle.
    side = 1 if name == "neighbor" else -1
    for j in range(12):
        t = j * math.pi / 12
        a, b = t, t + math.pi / 12
        pts = [(0, side * 0.021 * (1 - math.cos(u)), length + 0.021 * math.sin(u)) for u in (a, b)]
        ET.SubElement(
            body,
            "geom",
            type="capsule",
            fromto=vec([*pts[0], *pts[1]]),
            size=".006",
            rgba=INK,
            contype="0",
            conaffinity="0",
            mass="0",
        )
    detail(body, "capsule", (0, side * 0.042, length - 0.009), (0.006, 0.009), INK)


def umbrellas(world, lean):
    # Both canopies are free. Tip the second towards the one being extracted.
    umbrella(world, "item", (0.328, -0.011, 0.0001), 0, 0.244, BLUE, 0.032)
    tilt = math.radians(lean)
    umbrella(world, "neighbor", (0.328, 0.052, 0.015 * math.sin(tilt) + 0.0001), tilt, 0.153, CORAL, 0.011)
    for y in (-0.011, 0.052):
        detail(world, "cylinder", (0.328, y, 0.00005), (0.029, 0.00005), INK)
    camera(world, (0.89, -0.32, 0.375), (0.235, -0.035, 0.165), 36)


def shutter(root, world, damping):
    # The hand can press the gold ledge down but has no purchase to brake it from above.
    for sign in (-1, 1):
        y = sign * 0.103
        detail(world, "box", (0.381, y, 0.215), (0.016, 0.013, 0.215), INK)
        detail(world, "box", (0.362, y, 0.213), (0.004, 0.004, 0.201), STEEL)
        detail(world, "box", (0.38, y, 0.006), (0.062, 0.024, 0.006), INK)
    detail(world, "box", (0.38, 0, 0.424), (0.018, 0.118, 0.012), INK)
    ET.SubElement(world, "geom", name="sill", type="box", size=".022 .109 .008", pos=".38 0 .008", rgba=INK)
    ET.SubElement(world, "site", name="anchor", pos=".38 -.154 .141", size=".006", rgba=GOLD)
    detail(world, "box", (0.38, -0.134, 0.141), (0.009, 0.024, 0.006), STEEL)
    panel = ET.SubElement(world, "body", name="panel", pos=".38 0 .221")
    ET.SubElement(
        panel, "joint", name="down", type="slide", axis="0 0 -1", range="0 .21", limited="true", damping=str(damping)
    )
    ET.SubElement(
        panel, "geom", name="shutter", type="box", size=".008 .092 .095", pos="0 0 .095", rgba=TEAL, mass=".055"
    )
    for i in range(10):
        detail(panel, "box", (-0.008, 0, 0.0095 + 0.019 * i), (0.002, 0.091, 0.008), TEAL)
    ET.SubElement(
        panel, "geom", name="ledge", type="box", size=".052 .052 .006", pos="-.058 0 .01", mass=".014", rgba=GOLD
    )
    ET.SubElement(panel, "site", name="lug", pos="0 -.104 .012", size=".006", rgba=GOLD)
    detail(panel, "box", (-0.004, 0, 0.012), (0.012, 0.103, 0.009), INK)
    # A compressed spring passes through its shortest length midway down the rails.
    spring = ET.SubElement(
        ET.SubElement(root, "tendon"), "spatial", stiffness="32", springlength=".15", width=".003", rgba=GOLD
    )
    for site in ("anchor", "lug"):
        ET.SubElement(spring, "site", site=site)
    camera(world, (-0.12, -0.85, 0.34), (0.226, 0, 0.203), 32)


def grasp(world, mass):
    jar = ET.SubElement(world, "body", name="item", pos=".328 -.011 .0001")
    ET.SubElement(jar, "freejoint")
    ET.SubElement(
        jar,
        "geom",
        name="vial",
        type="cylinder",
        pos="0 0 .053",
        size=".013 .053",
        rgba=TEAL,
        mass=str(mass),
        priority="1",
        friction="1 .003 .0001",
        condim="4",
    )
    for z, r, b, c in [
        (0.004, 0.0135, 0.004, INK),
        (0.035, 0.0133, 0.021, WHITE),
        (0.052, 0.0136, 0.003, CORAL),
        (0.101, 0.0133, 0.005, INK),
        (0.109, 0.013, 0.003, GOLD),
    ]:
        detail(jar, "cylinder", (0, 0, z), (r, b), c)
    for y in (-0.011, 0.011):
        detail(jar, "box", (0, y, 0.032), (0.003, 0.0025, 0.01), CORAL)
    for x, y, c in [(0.328, -0.011, INK), (*TARGET, TEAL)]:
        detail(world, "cylinder", (x, y, 0.00005), (0.042, 0.00005), c)
        detail(world, "cylinder", (x, y, 0.00011), (0.036, 0.00005), WHITE)
    camera(world, (0.903, 0.085, 0.358), (0.225, -0.103, 0.121), 34)


def tabletop() -> ET.Element:
    return ET.fromstring("""<mujoco model="nominal">
        <compiler angle="radian"/>
        <option integrator="implicitfast"/>
        <visual>
          <global offwidth="1600" offheight="1200"/>
          <quality shadowsize="2048" offsamples="4"/>
          <headlight ambient=".53 .54 .57" diffuse=".28 .28 .3" specular=".07 .07 .07"/>
        </visual>
        <asset>
          <texture name="sky" type="skybox" builtin="gradient" width="512" height="3072"
                   rgb1=".35 .45 .54" rgb2=".08 .14 .19"/>
          <material name="surface" rgba=".61 .615 .59 1" specular=".02"/>
        </asset>
        <worldbody>
          <light pos=".64 -.6 1.36" dir="-.22 .27 -1" diffuse=".66 .63 .58" specular=".16 .15 .15"/>
          <light pos="-.58 .75 1" dir=".63 -.3 -.62" diffuse=".33 .37 .42" castshadow="false"/>
          <geom name="table" type="plane" size="1.15 1.15 .05" material="surface"/>
          <site name="robot_mount" pos="0 0 0"/>
        </worldbody>
    </mujoco>""")


def build(task: str, level: float) -> ET.ElementTree:
    root = tabletop()
    world = root.find("worldbody")
    if task == "umbrellas":
        umbrellas(world, level)
    elif task == "shutter":
        shutter(root, world, level)
    elif task == "grasp":
        grasp(world, level)
    else:
        raise ValueError(task)
    return ET.ElementTree(root)


def make_world(task: str, level: float):
    tracked = {"umbrellas": "neighbor", "shutter": "panel", "grasp": "item"}[task]
    return load_tabletop(build(task, level), task, (tracked,))


def load_tabletop(tree: ET.ElementTree, task: str, frames: tuple[str, ...] = ()):
    with TemporaryDirectory() as folder:
        path = Path(folder) / "nominal.xml"
        tree.write(path)
        base = So101CatchRoll().scene
        spec = replace(
            base,
            name=f"nominal_{task}",
            assets={"mjcf": path},
            cameras=tuple(camera.attrib["name"] for camera in tree.findall("worldbody/camera")),
            bodies=(),
            frames=(*base.frames, *frames),
            physics_dt=1 / (HZ * SUBSTEPS),
            decimation=1,
            max_constraint_rows=256,
        )
        return make_sim("mujoco", spec, 1, "cpu")
