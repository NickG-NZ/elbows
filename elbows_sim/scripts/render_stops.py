"""Render each joint at its CAD end stops, to check by eye that the sweep found the right contact.

For every joint in a stops file (default: the stock SO-101's hard_stops.toml), one image with a row per stop
it has:
the whole arm, and a close-up looking along the joint's axis at the joint. Parts that move with the joint
are orange, the rest grey. Other joints sit at the joint's `pose` (degrees, tree order) if its table has one,
else at 0, as in the sweep.

    uv run --with matplotlib python elbows_sim/scripts/render_stops.py                      # all, into so101/cad/
    uv run --with matplotlib python elbows_sim/scripts/render_stops.py --joint elbow_flex
"""

from __future__ import annotations

import argparse
import tomllib
from pathlib import Path

import matplotlib
import mujoco
import numpy as np
from elbows_sim.backends.mujoco_cpu import MujocoSim
from elbows_sim.core.spec import SceneSpec
from elbows_sim.formats import urdf_joints
from elbows_sim.robots.so101 import HERE, so101_robot
from elbows_sim.scenes import ARM_TABLETOP

matplotlib.use("Agg")
import matplotlib.pyplot as plt

MOVING, FIXED = (1.0, 0.55, 0.1, 1.0), (0.75, 0.75, 0.78, 1.0)


def _descends(m: mujoco.MjModel, body: int, root: int) -> bool:
    while body > 0:
        if body == root:
            return True
        body = m.body_parentid[body]
    return False


def render_joint(m, d, renderer, names, joint, stops, pose, out: Path) -> Path:
    jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, joint)
    if jid < 0:
        raise SystemExit(f"no joint {joint!r}; have {names}")
    for g in range(m.ngeom):
        if m.geom_bodyid[g] > 0:
            m.geom_rgba[g] = MOVING if _descends(m, m.geom_bodyid[g], m.jnt_bodyid[jid]) else FIXED
    base = np.zeros(m.nq)
    for name, angle in zip(names, pose, strict=True):
        base[m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, name)]] = np.radians(angle)

    rows = [(label, angle) for label, angle in zip(("lower", "upper"), stops, strict=True) if angle is not None]
    fig, axes = plt.subplots(len(rows), 2, figsize=(10, 5 * len(rows)), squeeze=False)
    for row, (label, angle) in enumerate(rows):
        d.qpos[:] = base
        d.qpos[m.jnt_qposadr[jid]] = np.radians(angle)
        mujoco.mj_forward(m, d)
        anchor, axis = d.xanchor[jid].copy(), d.xaxis[jid].copy()
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        # Whole arm, 3/4 view.
        cam.lookat[:] = [0.15, 0.0, 0.15]
        cam.distance, cam.azimuth, cam.elevation = 0.8, 135, -25
        renderer.update_scene(d, camera=cam)
        axes[row, 0].imshow(renderer.render())
        axes[row, 0].set_title(f"{joint} {label} stop: {angle:+.1f} deg")
        # Close-up at the joint: along its axis, from above (a camera under the base sees nothing). A vertical
        # axis is viewed at an angle instead, since straight down the arm hides the joint.
        cam.lookat[:] = anchor
        cam.distance = 0.22
        side = axis if axis[2] >= 0 else -axis
        if side[2] > 0.7:
            cam.azimuth, cam.elevation, title = 135, -35, "close-up at the joint (angled)"
        else:
            cam.azimuth = np.degrees(np.arctan2(-side[1], -side[0]))
            cam.elevation = np.clip(np.degrees(np.arcsin(-side[2])), -89, 89)
            title = "close-up along the joint axis"
        renderer.update_scene(d, camera=cam)
        axes[row, 1].imshow(renderer.render())
        axes[row, 1].set_title(title)
    for ax in axes.flat:
        ax.axis("off")
    fig.suptitle(f"{joint}: CAD end stops (orange moves with the joint); other joints at {list(pose)} deg")
    fig.tight_layout()
    path = out / f"{joint}_stops.png"
    fig.savefig(path, dpi=80)
    plt.close(fig)
    return path


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--out", type=Path, default=HERE / "cad", help="image directory (default: the robot's cad/)")
    p.add_argument("--stops", type=Path, default=HERE / "hard_stops.toml")
    p.add_argument("--urdf", default=None, help="default: stock SO-101")
    p.add_argument("--joint", action="append", help="only these joints (repeatable); default: all in --stops")
    a = p.parse_args()

    with a.stops.open("rb") as f:
        tables = {j: t for j, t in tomllib.load(f).items() if isinstance(t, dict)}
    robot = so101_robot(a.urdf, hard_stops=None, self_collision=False)
    names = [j.name for j in urdf_joints(robot.urdf)]
    sim = MujocoSim(SceneSpec("stops", {"mjcf": ARM_TABLETOP}, tuple(names), robot=robot), num_envs=1)
    m, d = sim.model, sim.datas[0]
    renderer = mujoco.Renderer(m, height=500, width=500)
    a.out.mkdir(parents=True, exist_ok=True)
    for joint in a.joint or list(tables):
        t = tables[joint]
        pose = t.get("pose", [0.0] * len(names))
        print(render_joint(m, d, renderer, names, joint, (t.get("lower"), t.get("upper")), pose, a.out))
    renderer.close()


if __name__ == "__main__":
    main()
