"""Read and write collision-shape files: each link's spheres and capsules, in its frame, in metres.

[[upper_arm_link.capsules]]
a = [-0.01, 0.0, 0.02]
b = [-0.10, 0.0, 0.02]
radius = 0.018

[[upper_arm_link.spheres]]
center = [-0.11, -0.015, 0.018]
radius = 0.025
"""

from __future__ import annotations

import math
import tomllib
from pathlib import Path

from ..core.collision import Capsule, LinkShapes, Sphere


def _vector(value: object, where: str) -> tuple[float, float, float]:
    if not isinstance(value, list) or len(value) != 3:
        raise ValueError(f"{where}: need [x, y, z]")
    vector = tuple(float(component) for component in value)
    if not all(math.isfinite(component) for component in vector):
        raise ValueError(f"{where}: need finite coordinates")
    return vector  # type: ignore[return-value]


def _radius(entry: dict, where: str) -> float:
    radius = float(entry.get("radius", math.nan))
    if not (math.isfinite(radius) and radius > 0):
        raise ValueError(f"{where}: need a positive radius")
    return radius


def load_collision_shapes(path: str | Path) -> dict[str, LinkShapes]:
    """Link name -> its shapes."""
    path = Path(path)
    with path.open("rb") as f:
        data = tomllib.load(f)
    shapes = {}
    for link, entry in data.items():
        unknown = set(entry) - {"spheres", "capsules"}
        if unknown:
            raise ValueError(f"{path} [{link}]: only spheres and capsules; got {sorted(unknown)}")
        spheres = []
        for index, sphere in enumerate(entry.get("spheres", [])):
            where = f"{path} {link}.spheres[{index}]"
            if set(sphere) != {"center", "radius"}:
                raise ValueError(f"{where}: need center and radius")
            spheres.append(Sphere(_vector(sphere["center"], where), _radius(sphere, where)))
        capsules = []
        for index, capsule in enumerate(entry.get("capsules", [])):
            where = f"{path} {link}.capsules[{index}]"
            if set(capsule) != {"a", "b", "radius"}:
                raise ValueError(f"{where}: need a, b and radius")
            capsules.append(
                Capsule(_vector(capsule["a"], where), _vector(capsule["b"], where), _radius(capsule, where))
            )
        shapes[link] = LinkShapes(tuple(spheres), tuple(capsules))
    return shapes


def dump_collision_shapes(shapes: dict[str, LinkShapes], header: str = "") -> str:
    """TOML text for `shapes` (millimetre precision), readable by `load_collision_shapes`."""

    def vector(values: tuple[float, float, float]) -> str:
        return "[" + ", ".join(f"{value:.4f}" for value in values) + "]"

    def radius(value: float) -> str:
        return f"{math.ceil(value * 1e4) / 1e4:.4f}"  # rounded up: shapes stay enclosing

    lines = [f"# {line}".rstrip() for line in header.splitlines()]
    for link, link_shapes in shapes.items():
        for capsule in link_shapes.capsules:
            lines += ["", f"[[{link}.capsules]]", f"a = {vector(capsule.a)}", f"b = {vector(capsule.b)}"]
            lines.append(f"radius = {radius(capsule.radius)}")
        for sphere in link_shapes.spheres:
            lines += [
                "",
                f"[[{link}.spheres]]",
                f"center = {vector(sphere.center)}",
                f"radius = {radius(sphere.radius)}",
            ]
    return "\n".join(lines).lstrip("\n") + "\n"
