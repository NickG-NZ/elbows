"""Render a robot's collision shapes over its meshes, and report the closest link pairs in a few poses.

Draws each link's capsules and spheres (collision_shapes.toml) see-through over the URDF's meshes, one colour per
link, in each pose from two views (--out), and each link alone with its shapes from four views and inside its bounding capsule (--links-out); prints every non-adjacent link pair's signed distance between shapes and
each link's height above the table (negative: overlapping).

    uv run --with pillow python elbows_sim/scripts/render_collision_shapes.py                 # stock SO-101
    uv run --with pillow python elbows_sim/scripts/render_collision_shapes.py --shapes shapes.toml --pose 0,0,0,0,0,0

Poses are joint positions in radians, in the URDF's joint order (robotd's radians on a calibrated rig).
"""

from __future__ import annotations

import argparse
import itertools
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
from elbows_sim.core.collision import bounding_capsule, closest_link_pairs, place_shapes, plane_distance
from elbows_sim.formats import urdf_joints
from elbows_sim.formats.collision_shapes import load_collision_shapes
from elbows_sim.robots.so101 import HERE, STOCK_URDF
from PIL import Image, ImageDraw

# The stock SO-101 in a few poses (radians): URDF zero, folded at rest as on the rig, the pose GR00T pushed the
# arm into on 2026-12-07 (wrist curled into the folded arm), and reaching down, the gripper just above the table.
POSES = {
    "zero": (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    "rest": (-0.135, -1.798, 1.574, 1.024, -1.405, -0.2),
    "groot_tucked": (0.179, -1.617, 1.522, 1.27, -1.634, -0.201),
    "reach_down": (0.0, 0.3, 0.0, 1.2, 0.0, 0.5),
}
COLOURS = [
    (0.9, 0.3, 0.2),
    (0.2, 0.6, 0.9),
    (0.3, 0.8, 0.3),
    (0.9, 0.7, 0.1),
    (0.7, 0.3, 0.9),
    (0.1, 0.8, 0.8),
    (0.95, 0.45, 0.7),
    (0.6, 0.6, 0.2),
]
VIEWS = [("3/4 view", 0.65, 135, -25), ("side view", 0.6, 90, -5)]
SIZE = 480


def adjacent_links(urdf: Path) -> set[frozenset[str]]:
    """Parent-child link pairs: their meshes meet at the joint, so they are never checked."""
    pairs = set()
    for joint in ET.parse(urdf).getroot().findall("joint"):
        pairs.add(frozenset((joint.find("parent").get("link"), joint.find("child").get("link"))))
    return pairs


def build_model(urdf: Path, shapes: dict) -> mujoco.MjModel:
    spec = mujoco.MjSpec.from_file(str(urdf))
    spec.compiler.fusestatic = False
    spec.compiler.discardvisual = False  # the URDF importer drops non-colliding geoms (the shapes) otherwise
    spec.visual.global_.offwidth = SIZE
    spec.visual.global_.offheight = SIZE
    spec.add_texture(
        type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_FLAT,
        rgb1=[1, 1, 1],
        rgb2=[1, 1, 1],
        width=32,
        height=32,
    )
    world = spec.worldbody
    world.add_light(pos=[0.3, -0.3, 1.0], dir=[-0.3, 0.3, -1.0], diffuse=[0.8, 0.8, 0.8])
    world.add_light(pos=[-0.4, 0.4, 0.8], dir=[0.4, -0.4, -0.8], diffuse=[0.4, 0.4, 0.4])
    world.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0.4, 0.4, 0.01], rgba=[0.92, 0.92, 0.9, 1])
    for geom in spec.geoms:
        if geom.type == mujoco.mjtGeom.mjGEOM_MESH:
            geom.rgba = [0.55, 0.55, 0.58, 1.0]
    for index, (link, link_shapes) in enumerate(shapes.items()):
        body = spec.body(link)
        if body is None:
            raise KeyError(f"no link {link!r} in {urdf.name}")
        rgba = [*COLOURS[index % len(COLOURS)], 0.3]
        for sphere in link_shapes.spheres:
            body.add_geom(
                type=mujoco.mjtGeom.mjGEOM_SPHERE,
                size=[sphere.radius, 0, 0],
                pos=sphere.center,
                rgba=rgba,
                contype=0,
                conaffinity=0,
            )
        for capsule in link_shapes.capsules:
            body.add_geom(
                type=mujoco.mjtGeom.mjGEOM_CAPSULE,
                size=[capsule.radius, 0, 0],
                fromto=[*capsule.a, *capsule.b],
                rgba=rgba,
                contype=0,
                conaffinity=0,
            )
        bound = bounding_capsule(link_shapes)
        body.add_geom(  # hidden but in the links view: the link's one-capsule first pass
            name=f"bound {link}",
            type=mujoco.mjtGeom.mjGEOM_CAPSULE,
            size=[bound.radius, 0, 0],
            fromto=[*bound.a, *bound.b],
            rgba=[*COLOURS[index % len(COLOURS)], 0.0],
            contype=0,
            conaffinity=0,
        )
    return spec.compile()


def report(model: mujoco.MjModel, data: mujoco.MjData, shapes: dict, pairs: list[tuple[str, str]]) -> str:
    link_poses = {}
    for link in shapes:
        body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, link)
        link_poses[link] = (data.xpos[body].copy(), data.xmat[body].reshape(3, 3).copy())
    placed = place_shapes(shapes, link_poses)
    lines = [f"    {c.first} / {c.second}: {c.distance * 1000:+.0f} mm" for c in closest_link_pairs(placed, pairs)[:4]]
    heights = {}
    for shape in placed:
        heights[shape.link] = min(heights.get(shape.link, np.inf), plane_distance(shape))
    lowest = sorted((height, link) for link, height in heights.items() if link != "base_link")[:2]
    lines += [f"    {link} above table: {height * 1000:+.0f} mm" for height, link in lowest]
    return "\n".join(lines)


LINK_VIEWS = [
    ("front", 0, -10),
    ("side", 90, -10),
    ("top", 0, -89),
    ("shapes only", 135, -25),
    ("bounding capsule", 135, -25),
]


def render_links(model: mujoco.MjModel, data: mujoco.MjData, shapes: dict, renderer: mujoco.Renderer) -> np.ndarray:
    """One row per link at the URDF's zero pose: its meshes and shapes alone from four views, its shapes
    without the meshes, and its meshes in its bounding capsule, so the layout of each link's shapes can be checked."""
    data.qpos[:] = 0
    mujoco.mj_forward(model, data)
    original = model.geom_rgba.copy()
    is_shape = np.isin(model.geom_type, [mujoco.mjtGeom.mjGEOM_SPHERE, mujoco.mjtGeom.mjGEOM_CAPSULE])
    is_mesh = model.geom_type == mujoco.mjtGeom.mjGEOM_MESH
    is_bound = np.array([model.geom(index).name.startswith("bound ") for index in range(model.ngeom)])
    is_shape &= ~is_bound
    rows = []
    for link, link_shapes in shapes.items():
        body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, link)
        own = model.geom_bodyid == body
        position = data.xpos[body]
        rotation = data.xmat[body].reshape(3, 3)
        points = [np.asarray(sphere.center) for sphere in link_shapes.spheres]
        points += [np.asarray(end) for capsule in link_shapes.capsules for end in (capsule.a, capsule.b)]
        world_points = position + np.array(points) @ rotation.T
        center = world_points.mean(axis=0)
        reach = float(np.linalg.norm(world_points - center, axis=1).max()) + 0.03
        radii = [capsule.radius for capsule in link_shapes.capsules] + [sphere.radius for sphere in link_shapes.spheres]
        label = (
            f"{link}: {len(link_shapes.capsules)} capsules, {len(link_shapes.spheres)} spheres, "
            f"radii {min(radii) * 1000:.0f}-{max(radii) * 1000:.0f} mm, bound {bounding_capsule(link_shapes).radius * 1000:.0f} mm"
        )
        images = []
        for title, azimuth, elevation in LINK_VIEWS:
            model.geom_rgba[:] = original
            model.geom_rgba[~own, 3] = 0.0
            if title == "shapes only":
                model.geom_rgba[own & is_mesh, 3] = 0.0
                model.geom_rgba[own & is_shape, 3] = 0.8
            if title == "bounding capsule":
                model.geom_rgba[own & is_shape, 3] = 0.0
                model.geom_rgba[own & is_bound, 3] = 0.35
            camera = mujoco.MjvCamera()
            camera.type = mujoco.mjtCamera.mjCAMERA_FREE
            camera.lookat[:] = center
            camera.distance = 3.2 * reach
            camera.azimuth = azimuth
            camera.elevation = elevation
            renderer.update_scene(data, camera=camera)
            image = Image.fromarray(renderer.render())
            ImageDraw.Draw(image).text((8, 8), f"{label}\n{title}", fill=(0, 0, 0))
            images.append(np.asarray(image))
        rows.append(np.concatenate(images, axis=1))
    model.geom_rgba[:] = original
    return np.concatenate(rows, axis=0)


def save(image: np.ndarray, path: Path) -> None:
    """A 256-colour PNG: these flat renders lose nothing visible, at a fraction of the size."""
    Image.fromarray(image).quantize(colors=256).save(path, optimize=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--urdf", type=Path, default=STOCK_URDF)
    parser.add_argument("--shapes", type=Path, default=HERE / "collision_shapes.toml")
    parser.add_argument("--pose", action="append", help="extra pose: comma-separated radians (repeatable)")
    parser.add_argument("--out", type=Path, default=HERE / "cad" / "collision_shapes.png")
    parser.add_argument("--links-out", type=Path, default=HERE / "cad" / "collision_shapes_links.png")
    arguments = parser.parse_args()

    shapes = load_collision_shapes(arguments.shapes)
    adjacent = adjacent_links(arguments.urdf)
    pairs = [pair for pair in itertools.combinations(shapes, 2) if frozenset(pair) not in adjacent]
    model = build_model(arguments.urdf, shapes)
    data = mujoco.MjData(model)
    joints = [joint.name for joint in urdf_joints(arguments.urdf)]
    poses = dict(POSES)
    for index, text in enumerate(arguments.pose or []):
        poses[f"pose {index + 1}"] = tuple(float(value) for value in text.split(","))

    renderer = mujoco.Renderer(model, height=SIZE, width=SIZE)
    rows = []
    for name, pose in poses.items():
        if len(pose) != len(joints):
            raise SystemExit(f"pose {name!r}: need {len(joints)} values ({', '.join(joints)})")
        for joint, value in zip(joints, pose):
            data.qpos[model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint)]] = value
        mujoco.mj_forward(model, data)
        print(f"{name} {pose}\n{report(model, data, shapes, pairs)}")
        images = []
        for title, distance, azimuth, elevation in VIEWS:
            camera = mujoco.MjvCamera()
            camera.type = mujoco.mjtCamera.mjCAMERA_FREE
            camera.lookat[:] = [0.12, 0.0, 0.12]
            camera.distance = distance
            camera.azimuth = azimuth
            camera.elevation = elevation
            renderer.update_scene(data, camera=camera)
            image = Image.fromarray(renderer.render())
            ImageDraw.Draw(image).text((8, 8), f"{name}: {title}", fill=(0, 0, 0))
            images.append(np.asarray(image))
        rows.append(np.concatenate(images, axis=1))
    links = render_links(model, data, shapes, renderer)
    renderer.close()
    arguments.out.parent.mkdir(parents=True, exist_ok=True)
    save(np.concatenate(rows, axis=0), arguments.out)
    arguments.links_out.parent.mkdir(parents=True, exist_ok=True)
    save(links, arguments.links_out)
    print(arguments.out)
    print(arguments.links_out)


if __name__ == "__main__":
    main()
