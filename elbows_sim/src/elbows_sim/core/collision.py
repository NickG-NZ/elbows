"""Collision shapes for a robot's links, and distances between them.

Each link is approximated by spheres and capsules fixed in its frame (a capsule is every point within `radius`
of the segment from `a` to `b`). Two shapes are in contact when the distance between their cores (a point or
a segment) is less than the sum of their radii. Shapes are fitted to cover the link's meshes, give or take a
few millimetres: a pose they clear by more than that is collision-free; the reverse doesn't hold.

No simulator here: callers supply each link's world pose (from MuJoCo, kinematics, or the robot's runtime).
"""

from __future__ import annotations

import itertools
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

import numpy as np

Vector = tuple[float, float, float]
# Below this, a segment is treated as a point, and two segments as parallel.
EPSILON = 1e-12


@dataclass(frozen=True)
class Sphere:
    center: Vector
    radius: float


@dataclass(frozen=True)
class Capsule:
    a: Vector
    b: Vector
    radius: float


@dataclass(frozen=True)
class LinkShapes:
    """One link's shapes, in its frame (metres)."""

    spheres: tuple[Sphere, ...] = ()
    capsules: tuple[Capsule, ...] = ()


@dataclass(frozen=True)
class WorldShape:
    """A shape placed in the world: core segment from `a` to `b` (a == b for a sphere)."""

    link: str
    a: np.ndarray
    b: np.ndarray
    radius: float


def closest_segment_points(p1: np.ndarray, q1: np.ndarray, p2: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Closest points between segments p1-q1 and p2-q2, as a (2, 3) array (Ericson, Real-Time Collision
    Detection, 5.1.9). Either segment may be a point."""
    d1 = q1 - p1
    d2 = q2 - p2
    r = p1 - p2
    a = float(d1 @ d1)
    e = float(d2 @ d2)
    f = float(d2 @ r)
    if a <= EPSILON and e <= EPSILON:
        return np.stack([p1, p2])
    if a <= EPSILON:
        s = 0.0
        t = float(np.clip(f / e, 0.0, 1.0))
    else:
        c = float(d1 @ r)
        if e <= EPSILON:
            t = 0.0
            s = float(np.clip(-c / a, 0.0, 1.0))
        else:
            b = float(d1 @ d2)
            denominator = a * e - b * b
            # Parallel segments: any s works; take 0 and let t follow.
            s = float(np.clip((b * f - c * e) / denominator, 0.0, 1.0)) if denominator > EPSILON else 0.0
            t = (b * s + f) / e
            if t < 0.0:
                t = 0.0
                s = float(np.clip(-c / a, 0.0, 1.0))
            elif t > 1.0:
                t = 1.0
                s = float(np.clip((b - c) / a, 0.0, 1.0))
    return np.stack([p1 + d1 * s, p2 + d2 * t])


def bounding_capsule(link_shapes: LinkShapes, steps: int = 24) -> Capsule:
    """One capsule enclosing all of a link's shapes, for a cheap first pass before checking them pair by pair.

    Its core runs along the principal axis of the shapes' core ends; its ends are trimmed to give the smallest
    volume. A capsule is the hull of the balls at its core ends and its distance to a segment is convex along
    its own core, so reaching each shape's ends (plus its radius) encloses the whole shape."""
    ends = [np.asarray(sphere.center, dtype=float) for sphere in link_shapes.spheres]
    radii = [sphere.radius for sphere in link_shapes.spheres]
    for capsule in link_shapes.capsules:
        ends += [np.asarray(capsule.a, dtype=float), np.asarray(capsule.b, dtype=float)]
        radii += [capsule.radius, capsule.radius]
    if not ends:
        raise ValueError("a link with no shapes has no bounding capsule")
    points = np.stack(ends)
    radii_array = np.asarray(radii)
    mean = points.mean(axis=0)
    axis = np.linalg.svd(points - mean)[2][0]
    along = (points - mean) @ axis
    candidates = np.linspace(along.min(), along.max(), steps + 1)
    best = None
    for start in candidates:
        for end in candidates[candidates >= start]:
            a = mean + start * axis
            b = mean + end * axis
            t = np.clip(along, start, end)
            reach = np.linalg.norm(points - (mean + t[:, None] * axis), axis=1) + radii_array
            radius = float(reach.max())
            volume = np.pi * radius**2 * (end - start) + 4 / 3 * np.pi * radius**3
            if best is None or volume < best[0]:
                best = (volume, Capsule(tuple(a.tolist()), tuple(b.tolist()), radius))
    return best[1]


def shape_distance(first: WorldShape, second: WorldShape) -> float:
    """Signed distance between two shapes' surfaces: negative when they overlap."""
    points = closest_segment_points(first.a, first.b, second.a, second.b)
    return float(np.linalg.norm(points[0] - points[1])) - first.radius - second.radius


def plane_distance(shape: WorldShape, height: float = 0.0) -> float:
    """Signed distance from a shape to the horizontal plane z = height (its lowest point is a core end)."""
    return float(min(shape.a[2], shape.b[2])) - shape.radius - height


def place_shapes(
    shapes: Mapping[str, LinkShapes], link_poses: Mapping[str, tuple[np.ndarray, np.ndarray]]
) -> list[WorldShape]:
    """Every link's shapes in the world, given each link's (position, 3x3 rotation)."""
    placed = []
    for link, link_shapes in shapes.items():
        position, rotation = link_poses[link]
        for sphere in link_shapes.spheres:
            center = position + rotation @ np.asarray(sphere.center)
            placed.append(WorldShape(link, center, center, sphere.radius))
        for capsule in link_shapes.capsules:
            placed.append(
                WorldShape(
                    link,
                    position + rotation @ np.asarray(capsule.a),
                    position + rotation @ np.asarray(capsule.b),
                    capsule.radius,
                )
            )
    return placed


@dataclass(frozen=True)
class Contact:
    first: str
    second: str
    distance: float


def closest_link_pairs(placed: list[WorldShape], pairs: Iterable[tuple[str, str]]) -> list[Contact]:
    """The smallest signed distance for each link pair checked, closest first."""
    by_link: dict[str, list[WorldShape]] = {}
    for shape in placed:
        by_link.setdefault(shape.link, []).append(shape)
    contacts = []
    for first, second in pairs:
        distance = min(
            shape_distance(one, other)
            for one, other in itertools.product(by_link.get(first, []), by_link.get(second, []))
        )
        contacts.append(Contact(first, second, distance))
    return sorted(contacts, key=lambda contact: contact.distance)
