import numpy as np
import pytest
from elbows_sim.core.collision import (
    Capsule,
    LinkShapes,
    Sphere,
    WorldShape,
    bounding_capsule,
    closest_link_pairs,
    closest_segment_points,
    place_shapes,
    plane_distance,
    shape_distance,
)
from elbows_sim.formats.collision_shapes import dump_collision_shapes, load_collision_shapes
from elbows_sim.robots.so101 import HERE


def segment(a, b, radius, link="link"):
    return WorldShape(link, np.asarray(a, dtype=float), np.asarray(b, dtype=float), radius)


def brute_force_distance(p1, q1, p2, q2):
    s = np.linspace(0, 1, 401)
    first = p1 + s[:, None] * (q1 - p1)
    second = p2 + s[:, None] * (q2 - p2)
    return np.linalg.norm(first[:, None] - second[None], axis=2).min()


@pytest.mark.parametrize(
    ("first", "second", "expected"),
    [
        (segment([0, 0, 0], [1, 0, 0], 0.1), segment([0.5, 1, 0], [0.5, 2, 0], 0.2), 0.7),  # crossing, apart
        (segment([0, 0, 0], [1, 0, 0], 0.1), segment([0, 0.5, 0], [1, 0.5, 0], 0.1), 0.3),  # parallel
        (segment([0, 0, 0], [1, 0, 0], 0.1), segment([2, 0, 0], [3, 0, 0], 0.1), 0.8),  # collinear, end to end
        (segment([0, 0, 0], [0, 0, 0], 0.5), segment([0, 0.4, 0], [0, 0.4, 0], 0.5), -0.6),  # spheres overlap
        (segment([0, 0, 0], [1, 0, 0], 0.1), segment([0.5, 0.3, 0], [0.5, 0.3, 0], 0.1), 0.1),  # sphere by capsule
    ],
)
def test_shape_distance(first, second, expected):
    assert shape_distance(first, second) == pytest.approx(expected)
    assert shape_distance(second, first) == pytest.approx(expected)


def test_closest_segment_points_match_brute_force():
    rng = np.random.default_rng(0)
    for _ in range(200):
        p1, q1, p2, q2 = rng.uniform(-1, 1, size=(4, 3))
        points = closest_segment_points(p1, q1, p2, q2)
        assert np.linalg.norm(points[0] - points[1]) == pytest.approx(brute_force_distance(p1, q1, p2, q2), abs=5e-3)


def test_plane_distance_uses_the_lowest_end():
    assert plane_distance(segment([0, 0, 0.5], [0, 0, 0.2], 0.05)) == pytest.approx(0.15)
    assert plane_distance(segment([0, 0, 0.03], [0, 0, 0.03], 0.05)) == pytest.approx(-0.02)


def test_place_shapes_and_closest_pairs():
    shapes = {
        "upper": LinkShapes(capsules=(Capsule((0, 0, 0), (0.1, 0, 0), 0.01),)),
        "tip": LinkShapes(spheres=(Sphere((0.0, 0.0, 0.0), 0.01),)),
    }
    turned = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])  # 90 degrees about z
    poses = {"upper": (np.zeros(3), turned), "tip": (np.array([0.05, 0.05, 0.0]), np.eye(3))}
    placed = place_shapes(shapes, poses)
    np.testing.assert_allclose(placed[0].b, [0, 0.1, 0], atol=1e-12)  # the capsule now runs along y
    contact = closest_link_pairs(placed, [("upper", "tip")])[0]
    assert contact.distance == pytest.approx(0.03)


def test_shape_files_round_trip_and_radii_round_up(tmp_path):
    shapes = {
        "arm": LinkShapes(
            spheres=(Sphere((0.01, 0.02, 0.03), 0.012341),), capsules=(Capsule((0, 0, 0), (0, 0, 0.1), 0.02),)
        )
    }
    path = tmp_path / "shapes.toml"
    path.write_text(dump_collision_shapes(shapes, "header"))
    loaded = load_collision_shapes(path)
    assert loaded["arm"].capsules == shapes["arm"].capsules
    assert loaded["arm"].spheres[0].center == shapes["arm"].spheres[0].center
    assert loaded["arm"].spheres[0].radius == pytest.approx(0.0124)  # rounded up, never down


def test_shape_files_reject_bad_entries(tmp_path):
    path = tmp_path / "shapes.toml"
    path.write_text("[[arm.spheres]]\ncenter = [0, 0]\nradius = 0.1\n")
    with pytest.raises(ValueError, match=r"\[x, y, z\]"):
        load_collision_shapes(path)
    path.write_text("[[arm.capsules]]\na = [0, 0, 0]\nb = [0, 0, 1]\nradius = -1\n")
    with pytest.raises(ValueError, match="positive radius"):
        load_collision_shapes(path)


def test_stock_so101_shapes_cover_its_moving_links():
    shapes = load_collision_shapes(HERE / "collision_shapes.toml")
    for link in ("shoulder_link", "upper_arm_link", "lower_arm_link", "wrist_link", "gripper_link"):
        assert shapes[link].spheres or shapes[link].capsules
    assert len(shapes["upper_arm_link"].capsules) >= 2 and len(shapes["lower_arm_link"].capsules) >= 2


def test_bounding_capsule_encloses_every_shape():
    rng = np.random.default_rng(1)
    capsules = tuple(
        Capsule(tuple(rng.uniform(-0.1, 0.1, 3)), tuple(rng.uniform(-0.1, 0.1, 3)), float(rng.uniform(0.005, 0.02)))
        for _ in range(6)
    )
    shapes = LinkShapes(spheres=(Sphere((0.15, 0.0, 0.0), 0.01),), capsules=capsules)
    bound = bounding_capsule(shapes)
    a = np.asarray(bound.a)
    b = np.asarray(bound.b)
    for capsule in capsules:  # every point of each shape's core, pushed out by its radius, lies inside the bound
        for s in np.linspace(0, 1, 50):
            point = np.asarray(capsule.a) + s * (np.asarray(capsule.b) - np.asarray(capsule.a))
            closest = closest_segment_points(point, point, a, b)
            assert np.linalg.norm(closest[0] - closest[1]) + capsule.radius <= bound.radius + 1e-9
    closest = closest_segment_points(np.array([0.15, 0, 0]), np.array([0.15, 0, 0]), a, b)
    assert np.linalg.norm(closest[0] - closest[1]) + 0.01 <= bound.radius + 1e-9
