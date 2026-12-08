"""Fit capsules and spheres to each link's collision meshes, for fast collision checks.

LAYOUT gives each link's shapes by hand, in the link's frame (mm): mostly grids of parallel capsules filling a
box (`block`), one capsule per cell, plus a few placed one by one. Each shape covers the mesh inside its box.
The script samples the URDF collision meshes' surfaces, moves each capsule's core (keeping its direction) to
give the smallest capsule reaching RADIUS_PERCENTILE of the points in its box, and drops cells the mesh doesn't
reach. The mesh can stick out a little where a stray boss or corner was left out; the script reports how far.
Points outside every box are left out on purpose: the pivot yokes that bolt to a servo horn sit inside the joint
and can't touch anything. The script reports how many points each link leaves out and where.

    uv run --with trimesh --with scipy python elbows_sim/scripts/fit_collision_shapes.py           # stock SO-101
    uv run --with trimesh --with scipy python elbows_sim/scripts/fit_collision_shapes.py --out shapes.toml

Takes a few minutes. Check the result with render_collision_shapes.py.
"""

from __future__ import annotations

import argparse
import warnings
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import scipy.optimize
import trimesh
from elbows_sim.core.collision import Capsule, LinkShapes, Sphere
from elbows_sim.formats.collision_shapes import dump_collision_shapes
from elbows_sim.robots.so101 import HERE, STOCK_URDF
from trimesh.transformations import euler_matrix, translation_matrix

warnings.filterwarnings("ignore", category=RuntimeWarning)  # spurious matmul warnings from macOS Accelerate

Point = tuple[float, float, float]
Box = tuple[Point, Point]


@dataclass(frozen=True)
class Shape:
    """A capsule from `a` to `b` (a sphere when b is None), enclosing the mesh inside `box`; link frame, mm."""

    a: Point
    b: Point | None
    box: Box


def block(box: Box, axis: int, counts: tuple[int, int]) -> list[Shape]:
    """A grid of parallel capsules filling `box` along `axis` (0, 1, 2 = x, y, z): `counts` cells across the
    other two axes, in order, one capsule per cell. Each core runs through its cell's centre, stopping short of
    the box's ends by half the cell's narrower side, so the end caps end near the box's faces."""
    low = np.asarray(box[0], dtype=float)
    high = np.asarray(box[1], dtype=float)
    others = [index for index in range(3) if index != axis]
    steps = [(high[other] - low[other]) / count for other, count in zip(others, counts, strict=True)]
    inset = min(min(steps) / 2, (high[axis] - low[axis]) / 2)
    shapes = []
    for first in range(counts[0]):
        for second in range(counts[1]):
            cell_low = low.copy()
            cell_high = high.copy()
            for other, step, index in zip(others, steps, (first, second)):
                cell_low[other] = low[other] + index * step
                cell_high[other] = cell_low[other] + step
            a = (cell_low + cell_high) / 2
            b = a.copy()
            a[axis] = low[axis] + inset
            b[axis] = high[axis] - inset
            shapes.append(Shape(tuple(a), tuple(b), (tuple(cell_low), tuple(cell_high))))
    return shapes


X, Y, Z = 0, 1, 2
# Grids of thin capsules (about 10 mm radius) hug the links' flat faces; a few fat ones round them off too much.
# The long links are solid bars about 28 x 64 mm: two rows across their thickness, five across their width.
LAYOUT: dict[str, list[Shape]] = {
    "base_link": [
        *block(((-25, -57, -3), (67, 57, 20)), X, (8, 2)),  # the plate
        *block(((-33, -27, 20), (55, 27, 71)), X, (4, 4)),  # pan servo, its holder, the controller plate
    ],
    "shoulder_link": [
        *block(((-53, -30, -65), (-11, 30, -9)), Y, (3, 4)),  # shoulder-lift servo in its holder
        *block(((-49, -25, -21), (15, 25, 47)), Z, (5, 4)),  # the housing that turns around the pan servo
    ],
    "upper_arm_link": [
        *block(((-131, -15, -15), (-40, 15, 55)), X, (2, 5)),  # the bar; x > -40: the yoke on the shoulder-lift servo
        *block(((-126, -41, -3), (-99, -15, 41)), Z, (2, 2)),  # elbow servo, out to the side
    ],
    "lower_arm_link": [
        *block(((-90, -15, -15), (-40, 15, 55)), X, (2, 5)),  # the bar; x > -40: the yoke on the elbow servo
        *block(((-146, -17, -11), (-90, 23, 51)), X, (3, 5)),  # wrist-flex servo in its holder
    ],
    "wrist_link": block(((-23, -71, -11), (17, -20, 55)), Y, (3, 5)),  # y > -20: the yoke on the wrist-flex servo
    "gripper_link": [
        *block(((-37, -29, -40), (33, 27, 0)), X, (4, 3)),  # gripper servo; z > 0: the plate on the wrist-roll horn
        Shape((-25, -7, -44), (-19, -5, -72), ((-37, -17, -75), (-5, 0, -40))),  # fixed jaw, two side by side
        Shape((-25, 7, -44), (-19, 5, -72), ((-37, 0, -75), (-5, 15, -40))),
        Shape((-16, 0, -76), (-12, 0, -96), ((-30, -10, -97), (-5, 10, -75))),  # its narrower end
        Shape((-11, 0, -100), None, ((-17, -7, -105), (-5, 7, -97))),  # and tip
    ],
    "moving_jaw_so101_v1_link": [
        *block(((-11, -31, -7), (11, -9, 45)), Z, (2, 2)),  # root; y > -10: the yoke on the gripper servo
        Shape((-1, -36, 14), (-4, -68, 15), ((-15, -73, 7), (9, -31, 19))),  # finger, two stacked
        Shape((-1, -36, 24), (-4, -68, 23), ((-15, -73, 19), (9, -31, 31))),
        Shape((-10, -78, 18), None, ((-15, -83, 11), (1, -73, 27))),  # tip
    ],
}
SAMPLES_PER_LINK = 40000
MINIMUM_POINTS = 20
RADIUS_PERCENTILE = 99  # each radius reaches 99% of its cell's surface points; stray bosses stick out a little


def link_meshes(urdf: Path) -> dict[str, trimesh.Trimesh]:
    """Each link's collision meshes, combined, in the link's frame."""
    meshes = {}
    for link in ET.parse(urdf).getroot().findall("link"):
        parts = []
        for collision in link.findall("collision"):
            origin = collision.find("origin")
            xyz = [float(v) for v in origin.get("xyz", "0 0 0").split()] if origin is not None else [0.0] * 3
            rpy = [float(v) for v in origin.get("rpy", "0 0 0").split()] if origin is not None else [0.0] * 3
            mesh = trimesh.load(urdf.parent / collision.find("geometry/mesh").get("filename"), force="mesh")
            mesh.apply_transform(translation_matrix(xyz) @ euler_matrix(*rpy, "sxyz"))
            parts.append(mesh)
        if parts:
            meshes[link.get("name")] = trimesh.util.concatenate(parts)
    return meshes


def segment_distances(points: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Distance from each point to segment a-b."""
    direction = b - a
    length_squared = float(direction @ direction)
    if length_squared < 1e-12:
        return np.linalg.norm(points - a, axis=1)
    t = np.clip((points - a) @ direction / length_squared, 0.0, 1.0)
    return np.linalg.norm(points - (a + t[:, None] * direction), axis=1)


def fit_core(points: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """A capsule core parallel to a-b that minimises the capsule's volume, its radius reaching
    RADIUS_PERCENTILE of `points`: the core may move sideways and its ends along its axis, so a cell the part
    only partly fills gets a thinner or shorter capsule. Starts from a-b."""
    axis = (b - a) / np.linalg.norm(b - a)
    across = np.linalg.svd(np.eye(3) - np.outer(axis, axis))[0][:, :2]  # two unit vectors normal to the axis
    length = float(np.linalg.norm(b - a))

    def core(parameters: np.ndarray) -> np.ndarray:
        offset = across @ parameters[:2]
        start = parameters[2]
        end = max(parameters[3], start)
        return np.stack([a + offset + start * axis, a + offset + end * axis])

    def volume(parameters: np.ndarray) -> float:
        ends = core(parameters)
        radius = float(np.percentile(segment_distances(points, ends[0], ends[1]), RADIUS_PERCENTILE))
        core_length = float(np.linalg.norm(ends[1] - ends[0]))
        return np.pi * radius**2 * core_length + 4 / 3 * np.pi * radius**3

    best = scipy.optimize.minimize(volume, np.array([0.0, 0.0, 0.0, length]), method="Nelder-Mead")
    return core(best.x)


def fit_link(
    mesh: trimesh.Trimesh, shapes: list[Shape], rng: np.random.Generator
) -> tuple[LinkShapes, np.ndarray, float]:
    """Each shape's radius reaches RADIUS_PERCENTILE of the sampled surface points in its box; also the points
    no box holds, and how far the mesh sticks out of its shapes at most (mm)."""
    samples = trimesh.sample.sample_surface(mesh, SAMPLES_PER_LINK, seed=int(rng.integers(1 << 31)))[0]
    points = np.vstack([samples, mesh.vertices]) * 1000
    covered = np.zeros(len(points), dtype=bool)
    outside = np.full(len(points), np.inf)  # how far each point is outside the nearest shape (mm)
    spheres = []
    capsules = []
    for shape in shapes:
        low = np.asarray(shape.box[0], dtype=float)
        high = np.asarray(shape.box[1], dtype=float)
        inside = np.all((points >= low) & (points <= high), axis=1)
        if inside.sum() < MINIMUM_POINTS:
            continue  # an empty grid cell: the part doesn't fill its whole box
        covered |= inside
        a = np.asarray(shape.a, dtype=float)
        b = a if shape.b is None else np.asarray(shape.b, dtype=float)
        if shape.b is not None:
            core = fit_core(points[inside], a, b)
            a = core[0]
            b = core[1]
        radius = float(np.percentile(segment_distances(points[inside], a, b), RADIUS_PERCENTILE)) / 1000
        outside = np.minimum(outside, segment_distances(points, a, b) - radius * 1000)
        if shape.b is None:
            spheres.append(Sphere(tuple(a / 1000), radius))
        else:
            capsules.append(Capsule(tuple(a / 1000), tuple(b / 1000), radius))
    return LinkShapes(tuple(spheres), tuple(capsules)), points[~covered], float(outside[covered].max())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--urdf", type=Path, default=STOCK_URDF)
    parser.add_argument("--out", type=Path, default=HERE / "collision_shapes.toml")
    parser.add_argument("--seed", type=int, default=0)
    arguments = parser.parse_args()
    rng = np.random.default_rng(arguments.seed)
    meshes = link_meshes(arguments.urdf)
    shapes = {}
    for link, layout in LAYOUT.items():
        shapes[link], left_out, protrusion = fit_link(meshes[link], layout, rng)
        radii = [c.radius * 1000 for c in shapes[link].capsules] + [s.radius * 1000 for s in shapes[link].spheres]
        line = (
            f"{link:<26} {len(radii)} shapes, radius mm mean {np.mean(radii):.1f} max {max(radii):.1f};"
            f" mesh sticks out up to {protrusion:.1f} mm"
        )
        if len(left_out):
            line += f"\n{'':<26} left out: {len(left_out)} points in {np.round(left_out.min(axis=0)).tolist()}..{np.round(left_out.max(axis=0)).tolist()}"
        print(line)
    header = (
        "Collision shapes of the stock SO-101 (links of so101_new_calib.urdf), in each link's frame, metres.\n"
        "Laid out by hand and fitted to the URDF's collision meshes by elbows_sim/scripts/fit_collision_shapes.py;\n"
        "they cover the meshes to within about 2 mm, except the pivot yokes, which sit inside their joints.\n"
        "Not modelled: parts added to the arm (the wrist camera, cables).\n"
        "Check by eye with elbows_sim/scripts/render_collision_shapes.py."
    )
    arguments.out.write_text(dump_collision_shapes(shapes, header))
    print(arguments.out)


if __name__ == "__main__":
    main()
