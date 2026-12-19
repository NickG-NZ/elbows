"""Synthetic training images for the object segmenter: randomised renders of a cylinder lying on the table.

Builds the catch-roll scene (table, arm, one cylinder `object`) and adds, before compiling: a pool of materials
(plain, checkered, gradient and noisy textures), a few distractor boxes and spheres, extra lights and a free camera.
Each sample then randomises, without recompiling: the cylinder's size, pose and material (sometimes partly
transparent, a rough stand-in for clear plastic); the table's and floor's materials; the distractors; the arm's joint
angles; the lights; and the camera's pose and field of view, around a camera opposite the arm looking down at the
table. The label is the cylinder's visible pixels, from MuJoCo's segmentation render. Some samples leave the cylinder
out of view, so the segmenter learns to find nothing.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass

import mujoco
import numpy as np
from elbows_sim.backends.mujoco_model import _attach_robot
from elbows_sim.tasks.so101_catch_roll import OBJECT, TABLE_X, TABLE_Y, So101CatchRoll
from jaxtyping import Bool, UInt8

CAMERA = "synthetic"
TEXTURES = 24  # materials with textures, plus as many plain ones
DISTRACTORS = 3


@dataclass(frozen=True)
class SyntheticConfig:
    width: int = 640
    height: int = 480
    radius: tuple[float, float] = (0.015, 0.05)
    half_length: tuple[float, float] = (0.02, 0.15)
    # The camera: opposite the arm (azimuth 0 looks along -x toward it), looking down at the table centre.
    azimuth_deg: tuple[float, float] = (-40.0, 40.0)
    elevation_deg: tuple[float, float] = (25.0, 60.0)
    distance: tuple[float, float] = (0.6, 1.1)
    fovy_deg: tuple[float, float] = (45.0, 75.0)
    out_of_view: float = 0.05  # fraction of samples with the cylinder off the table, out of view


class SyntheticScenes:
    def __init__(self, config: SyntheticConfig | None = None, seed: int = 0):
        self.config = config or SyntheticConfig()
        config = self.config
        self.rng = np.random.default_rng(seed)
        task = So101CatchRoll()
        spec = mujoco.MjSpec.from_file(str(task.scene.assets["mjcf"]))
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*empty prefix")
            _attach_robot(spec, task.scene.robot)
            self._add_randomisable(spec)
            self.model = spec.compile()
        self.data = mujoco.MjData(self.model)
        self.renderer = mujoco.Renderer(self.model, height=config.height, width=config.width)
        m = self.model
        self.object_geoms = [g for g in range(m.ngeom) if m.geom_bodyid[g] == m.body(OBJECT).id]
        self.object_qpos = int(m.jnt_qposadr[m.body(OBJECT).jntadr[0]])
        self.table_geom = m.geom("table").id
        self.floor_geom = m.geom("floor").id
        self.camera = m.camera(CAMERA).id
        self.materials = [m.material(f"synthetic_{k}").id for k in range(2 * TEXTURES)]
        self.distractor_qpos = [int(m.jnt_qposadr[m.body(f"distractor_{k}").jntadr[0]]) for k in range(DISTRACTORS)]
        self.distractor_geoms = [m.body(f"distractor_{k}").geomadr[0] for k in range(DISTRACTORS)]
        self.arm_joints = [m.joint(j).id for j in task.scene.actuated_joints]
        self.lights = list(range(m.nlight))

    def _add_randomisable(self, spec: mujoco.MjSpec) -> None:
        rng = np.random.default_rng(12345)  # the pool itself is fixed; samples pick from it
        builtins = [mujoco.mjtBuiltin.mjBUILTIN_CHECKER, mujoco.mjtBuiltin.mjBUILTIN_GRADIENT]
        for k in range(TEXTURES):
            texture = spec.add_texture(
                name=f"synthetic_texture_{k}",
                type=mujoco.mjtTexture.mjTEXTURE_2D,
                builtin=builtins[k % 2],
                rgb1=rng.uniform(0, 1, 3),
                rgb2=rng.uniform(0, 1, 3),
                width=64,
                height=64,
                random=float(rng.uniform(0, 0.3)) if k % 3 == 0 else 0.0,
                mark=mujoco.mjtMark.mjMARK_RANDOM if k % 3 == 0 else mujoco.mjtMark.mjMARK_NONE,
                markrgb=rng.uniform(0, 1, 3),
            )
            material = spec.add_material(name=f"synthetic_{k}", texrepeat=rng.uniform(1, 6, 2))
            material.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = texture.name
        for k in range(TEXTURES):
            spec.add_material(name=f"synthetic_{TEXTURES + k}", rgba=[*rng.uniform(0, 1, 3), 1.0])
        for k in range(DISTRACTORS):
            body = spec.worldbody.add_body(name=f"distractor_{k}", pos=[0.3, 0.3, -1.0])
            body.add_freejoint()
            kind = mujoco.mjtGeom.mjGEOM_BOX if k % 2 == 0 else mujoco.mjtGeom.mjGEOM_SPHERE
            body.add_geom(type=kind, size=[0.03, 0.03, 0.03], contype=0, conaffinity=0)
        for k in range(2):
            spec.worldbody.add_light(name=f"synthetic_light_{k}", pos=[0.2, 0, 1.0], dir=[0, 0, -1])
        spec.worldbody.add_camera(name=CAMERA, pos=[1.0, 0.0, 0.6])

    def _place_camera(self) -> None:
        c = self.config
        m = self.model
        azimuth = math.radians(self.rng.uniform(*c.azimuth_deg))
        elevation = math.radians(self.rng.uniform(*c.elevation_deg))
        distance = self.rng.uniform(*c.distance)
        target = np.array([self.rng.uniform(0.05, 0.25), self.rng.uniform(-0.12, 0.12), 0.0])
        position = target + distance * np.array(
            [math.cos(elevation) * math.cos(azimuth), math.cos(elevation) * math.sin(azimuth), math.sin(elevation)]
        )
        backward = (position - target) / np.linalg.norm(position - target)  # MuJoCo cameras look along -z
        right = np.cross([0.0, 0.0, 1.0], backward)
        right /= np.linalg.norm(right)
        up = np.cross(backward, right)
        quaternion = np.zeros(4)
        mujoco.mju_mat2Quat(quaternion, np.stack([right, up, backward], axis=1).flatten())
        m.cam_pos[self.camera] = position
        m.cam_quat[self.camera] = quaternion
        m.cam_fovy[self.camera] = self.rng.uniform(*c.fovy_deg)

    def _material(self) -> int:
        return int(self.rng.choice(self.materials))

    def sample(self) -> tuple[UInt8[np.ndarray, "height width 3"], Bool[np.ndarray, "height width"]]:
        """One randomised render and the cylinder's mask."""
        c = self.config
        m = self.model
        d = self.data
        rng = self.rng
        mujoco.mj_resetData(m, d)
        # The cylinder: size, pose and appearance.
        radius = rng.uniform(*c.radius)
        half_length = rng.uniform(*c.half_length)
        for g in self.object_geoms:
            m.geom_size[g, :2] = [radius, half_length]
            m.geom_matid[g] = self._material()
            m.geom_rgba[g] = [1.0, 1.0, 1.0, rng.uniform(0.35, 0.8) if rng.random() < 0.2 else 1.0]
        x = rng.uniform(TABLE_X[0] + 0.04, TABLE_X[1] - 0.03)
        y = rng.uniform(TABLE_Y[0] + 0.03, TABLE_Y[1] - 0.03)
        z = -5.0 if rng.random() < c.out_of_view else radius  # out of view: far below the floor
        yaw = rng.uniform(-math.pi, math.pi)
        axis = np.array([math.cos(yaw), math.sin(yaw), 0.0])
        quaternion = np.zeros(4)
        mujoco.mju_quatZ2Vec(quaternion, axis)  # the cylinder's axis is its z
        d.qpos[self.object_qpos : self.object_qpos + 7] = [x, y, z, *quaternion]
        # The arm: anywhere within its joint limits.
        for j in self.arm_joints:
            low, high = m.jnt_range[j]
            d.qpos[m.jnt_qposadr[j]] = rng.uniform(low, high)
        # Distractors on the table, or hidden below it.
        for qpos, g in zip(self.distractor_qpos, self.distractor_geoms):
            shown = rng.random() < 0.5
            size = rng.uniform(0.015, 0.05)
            m.geom_size[g] = [size, size, size]
            m.geom_matid[g] = self._material()
            position = [rng.uniform(*TABLE_X), rng.uniform(*TABLE_Y), size if shown else -1.0]
            d.qpos[qpos : qpos + 7] = [*position, 1.0, 0.0, 0.0, 0.0]
        # Surroundings and light.
        m.geom_matid[self.table_geom] = self._material() if rng.random() < 0.7 else -1
        m.geom_matid[self.floor_geom] = self._material()
        for light in self.lights:
            m.light_diffuse[light] = rng.uniform(0.1, 0.7, 3)
            m.light_pos[light] = [rng.uniform(-0.5, 0.8), rng.uniform(-0.8, 0.8), rng.uniform(0.6, 1.8)]
        m.vis.headlight.ambient = rng.uniform(0.1, 0.6, 3)
        m.vis.headlight.diffuse = rng.uniform(0.1, 0.6, 3)
        self._place_camera()
        mujoco.mj_forward(m, d)
        self.renderer.update_scene(d, camera=self.camera)
        image = self.renderer.render().copy()
        self.renderer.enable_segmentation_rendering()
        self.renderer.update_scene(d, camera=self.camera)
        ids = self.renderer.render()
        self.renderer.disable_segmentation_rendering()
        is_geom = ids[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM)
        mask = is_geom & np.isin(ids[..., 0], self.object_geoms)
        return image, mask
