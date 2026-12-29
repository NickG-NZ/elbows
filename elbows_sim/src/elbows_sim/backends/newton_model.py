"""Load a `SceneSpec` into a single-world Newton `ModelBuilder` template and extract name/index mappings.

Supports both native OpenUSD scenes (`"usd"` in `scene.assets`, with optional `newton:sdfMaxResolution` SDF
colliders) and MJCF scenes (`"mjcf"` in `scene.assets`, with or without a `RobotSpec` URDF attached).
"""

from __future__ import annotations

import math
import tempfile
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import newton
import numpy as np
import torch
import warp as wp

from ..core.actions import ActionMapping
from ..core.actuators import DCMotor, PositionServo
from ..core.setpoint import SetpointProfile
from ..core.spec import RobotSpec, SceneSpec
from ..formats.urdf import urdf_links

# Newton marks unlimited joints with ±1e10 instead of ±inf.
_NEWTON_INF_LIMIT = 1.0e9


@dataclass(frozen=True)
class FrameBinding:
    """How to evaluate a named frame in one world from `state.body_q`."""

    body_idx: int  # body index within world 0 (-1 for world-fixed site)
    local_pos: tuple[float, float, float] | None  # None for a body frame
    local_quat_xyzw: tuple[float, float, float, float] | None


@dataclass(frozen=True)
class FreeBodyBinding:
    """Per-world indices for a free body (`scene.bodies`)."""

    body_idx: int
    joint_idx: int
    q_start: int
    qd_start: int


@dataclass(frozen=True)
class CameraBinding:
    """Resolved camera metadata within world 0."""

    name: str
    label: str  # full Newton camera label (e.g. "arm2/worldbody/top")
    cam_idx: int
    body_idx: int  # -1 for world-fixed camera
    local_pos: tuple[float, float, float]
    local_quat_xyzw: tuple[float, float, float, float]
    fovy_deg: float


@dataclass
class LoadedNewtonScene:
    """Single-world Newton template and metadata shared across replicated worlds."""

    template: newton.ModelBuilder
    action_mapping: ActionMapping
    profile: SetpointProfile
    actuated_joint_ids: list[int]
    q_offsets: list[int]
    qd_offsets: list[int]
    actuator_ctrl_ids: list[int]
    use_mujoco_ctrl: bool
    use_joint_force: bool
    limits: torch.Tensor
    frames: dict[str, FrameBinding]
    markers: dict[str, int]  # marker name -> body_idx in world 0
    free_bodies: dict[str, FreeBodyBinding]
    cameras: dict[str, CameraBinding]
    robot_body_mask: np.ndarray  # bool[bodies_per_world]
    mj_xml: str | None = None  # assembled MJCF XML (for MJCF+URDF scenes)
    usd_path: Path | None = None


def resolve_label(labels: list[str], name: str, kind: str) -> int:
    """Match an exact label or a unique `/<name>` suffix within one world."""
    exact = [i for i, lbl in enumerate(labels) if lbl == name]
    if len(exact) == 1:
        return exact[0]
    suffix = f"/{name}"
    matches = [i for i, lbl in enumerate(labels) if lbl.endswith(suffix)]
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        raise ValueError(f"ambiguous {kind} {name!r}: {[labels[i] for i in matches]}")
    raise KeyError(f"{kind} {name!r} not found in labels {labels[:20]}")


def _servo_limits(actuators: list[Any], field: str, default: float = 0.0) -> np.ndarray:
    return np.array([getattr(a, field) if isinstance(a, PositionServo) else default for a in actuators], dtype=float)


def _assemble_mjcf_xml(scene: SceneSpec) -> str:
    """Build a self-contained MJCF XML string when a URDF `RobotSpec` is attached to an MJCF scene."""
    import mujoco

    from .mujoco_model import _attach_robot

    spec = mujoco.MjSpec.from_file(str(scene.assets["mjcf"]))
    assert scene.robot is not None
    _attach_robot(spec, scene.robot)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*empty prefix")
        return spec.to_xml()


def _attach_urdf_to_builder(builder: newton.ModelBuilder, robot: RobotSpec) -> None:
    """Attach a `RobotSpec` URDF directly onto a Newton `ModelBuilder` (used for USD + URDF scenes)."""
    mount_xform = wp.transform_identity()
    site_labels = [
        (i, lbl)
        for i, lbl in enumerate(builder.shape_label)
        if int(builder.shape_flags[i]) & int(newton.ShapeFlags.SITE)
    ]
    mount_matches = [i for i, lbl in site_labels if lbl == robot.mount or lbl.endswith(f"/{robot.mount}")]
    if mount_matches:
        sid = mount_matches[0]
        mount_xform = builder.shape_transform[sid]
    elif robot.mount:
        raise KeyError(f"scene has no mount site {robot.mount!r} for robot {robot.urdf.name}")

    builder.add_urdf(
        str(robot.urdf),
        xform=mount_xform,
        floating=False,
        enable_self_collisions=robot.self_collision,
        collapse_fixed_joints=False,
    )

    # Apply hard stops and actuator PD gains onto the imported joints.
    for j_name, actuator in robot.actuators.items():
        jid = resolve_label(builder.joint_label, j_name, "joint")
        dof_idx = builder.joint_qd_start[jid]
        if j_name in robot.hard_stops:
            lo, hi = robot.hard_stops[j_name]
            builder.joint_limit_lower[dof_idx] = lo
            builder.joint_limit_upper[dof_idx] = hi
        if isinstance(actuator, PositionServo):
            builder.joint_target_ke[dof_idx] = actuator.kp
            builder.joint_target_kd[dof_idx] = actuator.kv + actuator.back_emf_damping + actuator.damping
            builder.joint_armature[dof_idx] = actuator.armature
            builder.joint_effort_limit[dof_idx] = actuator.stall_torque
        elif isinstance(actuator, DCMotor):
            builder.joint_target_ke[dof_idx] = 0.0
            builder.joint_target_kd[dof_idx] = actuator.back_emf_damping + actuator.damping
            builder.joint_armature[dof_idx] = actuator.armature
            builder.joint_effort_limit[dof_idx] = actuator.stall_torque

    for cam in robot.cameras:
        bid = resolve_label(builder.body_label, cam.body, "body")
        # BodyCamera uses (w, x, y, z); Warp uses (x, y, z, w).
        qw, qx, qy, qz = cam.quat
        builder.add_camera(
            body=bid,
            xform=wp.transform(wp.vec3(*cam.pos), wp.quat(qx, qy, qz, qw)),
            fov=math.radians(cam.fovy),
            label=cam.name,
        )


def _camera_fovy_deg(builder: newton.ModelBuilder, cam_idx: int) -> float:
    """Compute vertical field of view in degrees from Newton's focal_length and aperture."""
    fl = float(builder.camera_focal_length[cam_idx])
    ap = builder.camera_aperture[cam_idx]
    v_ap = float(ap[1]) if float(ap[1]) > 0.0 else float(ap[0])
    if fl > 0.0 and v_ap > 0.0:
        return math.degrees(2.0 * math.atan(0.5 * v_ap / fl))
    return 45.0


def load_newton_scene(scene: SceneSpec, num_envs: int) -> LoadedNewtonScene:
    """Load `scene` into a single-world `ModelBuilder` and resolve every `SceneSpec` binding."""
    builder = newton.ModelBuilder()
    mj_xml: str | None = None
    usd_path: Path | None = None

    if "usd" in scene.assets:
        usd_path = Path(scene.assets["usd"])
        builder.add_usd(
            str(usd_path),
            load_sites=True,
            load_cameras=True,
            load_visual_shapes=True,
            load_static_visual_shapes=True,
            collapse_fixed_joints=False,
        )
        if scene.robot is not None:
            _attach_urdf_to_builder(builder, scene.robot)
    elif "mjcf" in scene.assets:
        if scene.robot is None:
            builder.add_mjcf(
                str(scene.assets["mjcf"]),
                parse_sites=True,
                parse_cameras=True,
                parse_visuals=True,
                collapse_fixed_joints=False,
            )
        else:
            mj_xml = _assemble_mjcf_xml(scene)
            with tempfile.NamedTemporaryFile(mode="w", suffix=".xml", delete=False) as tmp:
                tmp.write(mj_xml)
                tmp_path = Path(tmp.name)
            try:
                builder.add_mjcf(
                    str(tmp_path),
                    parse_sites=True,
                    parse_cameras=True,
                    parse_visuals=True,
                    collapse_fixed_joints=False,
                )
            finally:
                tmp_path.unlink(missing_ok=True)
    else:
        raise ValueError(f"scene {scene.name!r} has neither 'usd' nor 'mjcf' asset; Newton needs one")

    # Resolve actuated joints
    actuated_joint_ids: list[int] = []
    q_offsets: list[int] = []
    qd_offsets: list[int] = []
    for j_name in scene.actuated_joints:
        jid = resolve_label(builder.joint_label, j_name, "joint")
        jtype = int(builder.joint_type[jid])
        if jtype not in (int(newton.JointType.REVOLUTE), int(newton.JointType.PRISMATIC)):
            raise ValueError(f"actuated joint {j_name!r} must be revolute or prismatic (got type {jtype})")
        actuated_joint_ids.append(jid)
        q_offsets.append(int(builder.joint_q_start[jid]))
        qd_offsets.append(int(builder.joint_qd_start[jid]))

    # Joint limits: convert Newton's ±1e10 sentinel back to ±inf.
    lo_lim = np.array([float(builder.joint_limit_lower[d]) for d in qd_offsets], dtype=np.float32)
    hi_lim = np.array([float(builder.joint_limit_upper[d]) for d in qd_offsets], dtype=np.float32)
    lo_lim = np.where(lo_lim <= -_NEWTON_INF_LIMIT, -np.inf, lo_lim)
    hi_lim = np.where(hi_lim >= _NEWTON_INF_LIMIT, np.inf, hi_lim)
    limits = torch.tensor(np.stack([lo_lim, hi_lim], axis=-1), dtype=torch.float32)

    # Resolve actuator control ranges and mapping (MJCF mujoco:ctrl vs Newton native drives).
    acts = scene.robot.actuators if scene.robot else {}
    zero_origin = np.array([getattr(acts.get(n), "action_origin", "middle") == "zero" for n in scene.actuated_joints])

    mjc_attrs = builder.custom_attributes
    use_mujoco_ctrl = False
    use_joint_force = False
    actuator_ctrl_ids: list[int] = []

    if "mujoco:actuator_trnid" in mjc_attrs and len(mjc_attrs["mujoco:actuator_trnid"].values) > 0:
        trnids = mjc_attrs["mujoco:actuator_trnid"].values
        ctrlranges = mjc_attrs["mujoco:actuator_ctrlrange"].values
        ctrllimited = mjc_attrs["mujoco:actuator_ctrllimited"].values
        trntypes = mjc_attrs["mujoco:actuator_trntype"].values
        target_labels = (
            list(mjc_attrs["mujoco:actuator_target_label"].values)
            if "mujoco:actuator_target_label" in mjc_attrs
            else []
        )
        act_labels = list(mjc_attrs["mujoco:actuator_label"].values) if "mujoco:actuator_label" in mjc_attrs else []
        ctrl_lo: list[float] = []
        ctrl_hi: list[float] = []
        for jid, qd_off, j_name in zip(actuated_joint_ids, qd_offsets, scene.actuated_joints):
            # Prefer matching by actuator_target_label / actuator_label (immune to fixed/free joint index offsets).
            found: list[int] = []
            if target_labels:
                found = [i for i, lbl in enumerate(target_labels) if lbl == j_name or lbl.endswith(f"/{j_name}")]
            if not found and act_labels:
                found = [i for i, lbl in enumerate(act_labels) if lbl == j_name or lbl.endswith(f"/{j_name}")]
            if not found:
                # Fallback: trntype 0 == mjTRN_JOINT; trnid[0] may be DOF offset or Newton joint index.
                found = [
                    i
                    for i, (tt, tid) in enumerate(zip(trntypes, trnids))
                    if int(tt) == 0 and int(tid[0]) in (qd_off, jid)
                ]
            if len(found) != 1:
                raise ValueError(
                    f"joint {j_name!r} needs exactly one MJCF actuator, found {len(found)} "
                    f"(targets={target_labels[:12]}, labels={act_labels[:12]})"
                )
            aid = found[0]
            r0, r1 = float(ctrlranges[aid][0]), float(ctrlranges[aid][1])
            if int(ctrllimited[aid]) == 0 and r0 == 0.0 and r1 == 0.0:
                raise ValueError(f"actuator for joint {j_name!r} needs a ctrlrange")
            actuator_ctrl_ids.append(aid)
            ctrl_lo.append(r0)
            ctrl_hi.append(r1)
        use_mujoco_ctrl = True
        action_mapping = ActionMapping(
            torch.tensor(ctrl_lo, dtype=torch.float32),
            torch.tensor(ctrl_hi, dtype=torch.float32),
            torch.tensor(zero_origin),
        )
    else:
        # Native USD / Newton drives: map [-1, 1] onto command range (limits or effort_limit).
        actuator_ctrl_ids = list(qd_offsets)
        kes = [float(builder.joint_target_ke[d]) for d in qd_offsets]
        use_joint_force = all(k == 0.0 for k in kes)
        ctrl_lo = []
        ctrl_hi = []
        for idx, (j_name, d) in enumerate(zip(scene.actuated_joints, qd_offsets)):
            act = acts.get(j_name)
            if use_joint_force:
                eff = act.stall_torque if isinstance(act, DCMotor) else float(builder.joint_effort_limit[d])
                eff = 1.0 if not math.isfinite(eff) or eff <= 0.0 or eff >= _NEWTON_INF_LIMIT else eff
                ctrl_lo.append(-eff)
                ctrl_hi.append(eff)
            else:
                lo_v, hi_v = float(lo_lim[idx]), float(hi_lim[idx])
                if not (math.isfinite(lo_v) and math.isfinite(hi_v)):
                    lo_v, hi_v = -math.pi, math.pi
                ctrl_lo.append(lo_v)
                ctrl_hi.append(hi_v)
        action_mapping = ActionMapping(
            torch.tensor(ctrl_lo, dtype=torch.float32),
            torch.tensor(ctrl_hi, dtype=torch.float32),
            torch.tensor(zero_origin),
        )

    servos = [acts.get(n) for n in scene.actuated_joints]
    profile = SetpointProfile(
        num_envs,
        _servo_limits(servos, "max_speed"),
        _servo_limits(servos, "max_acceleration"),
        _servo_limits(servos, "response_frequency"),
        _servo_limits(servos, "response_damping", default=1.0),
    )

    # Named frames: prefer site shapes, fall back to bodies (matching MujocoSim).
    site_indices = [
        i for i in range(len(builder.shape_label)) if int(builder.shape_flags[i]) & int(newton.ShapeFlags.SITE)
    ]
    site_labels = [builder.shape_label[i] for i in site_indices]
    frames: dict[str, FrameBinding] = {}
    for name in scene.frames:
        try:
            pos_in_sites = resolve_label(site_labels, name, "site")
            sid = site_indices[pos_in_sites]
            xf = builder.shape_transform[sid]
            p = wp.transform_get_translation(xf)
            q = wp.transform_get_rotation(xf)
            frames[name] = FrameBinding(
                body_idx=int(builder.shape_body[sid]),
                local_pos=(float(p[0]), float(p[1]), float(p[2])),
                local_quat_xyzw=(float(q[0]), float(q[1]), float(q[2]), float(q[3])),
            )
        except KeyError:
            bid = resolve_label(builder.body_label, name, "frame")
            frames[name] = FrameBinding(body_idx=bid, local_pos=None, local_quat_xyzw=None)

    # Markers (kinematic / mocap bodies)
    markers = {name: resolve_label(builder.body_label, name, "marker") for name in scene.markers}

    # Free bodies
    free_bodies: dict[str, FreeBodyBinding] = {}
    for name in scene.bodies:
        bid = resolve_label(builder.body_label, name, "body")
        free_j = [
            jid
            for jid in range(len(builder.joint_type))
            if int(builder.joint_child[jid]) == bid and int(builder.joint_type[jid]) == int(newton.JointType.FREE)
        ]
        if len(free_j) != 1:
            raise ValueError(f"free body {name!r} must have exactly one FREE joint, found {len(free_j)}")
        jid = free_j[0]
        free_bodies[name] = FreeBodyBinding(
            body_idx=bid,
            joint_idx=jid,
            q_start=int(builder.joint_q_start[jid]),
            qd_start=int(builder.joint_qd_start[jid]),
        )

    # Cameras
    cameras: dict[str, CameraBinding] = {}
    for cam_name in scene.cameras:
        cid = resolve_label(builder.camera_label, cam_name, "camera")
        xf = builder.camera_transform[cid]
        p = wp.transform_get_translation(xf)
        q = wp.transform_get_rotation(xf)
        cameras[cam_name] = CameraBinding(
            name=cam_name,
            label=builder.camera_label[cid],
            cam_idx=cid,
            body_idx=int(builder.camera_body[cid]),
            local_pos=(float(p[0]), float(p[1]), float(p[2])),
            local_quat_xyzw=(float(q[0]), float(q[1]), float(q[2]), float(q[3])),
            fovy_deg=_camera_fovy_deg(builder, cid),
        )

    # Robot body mask (bodies originating from scene.robot.urdf)
    robot_body_mask = np.zeros(len(builder.body_label), dtype=bool)
    if scene.robot is not None:
        link_names = set(urdf_links(scene.robot.urdf))
        for i, lbl in enumerate(builder.body_label):
            short = lbl.rsplit("/", 1)[-1]
            if lbl in link_names or short in link_names:
                robot_body_mask[i] = True

    return LoadedNewtonScene(
        template=builder,
        action_mapping=action_mapping,
        profile=profile,
        actuated_joint_ids=actuated_joint_ids,
        q_offsets=q_offsets,
        qd_offsets=qd_offsets,
        actuator_ctrl_ids=actuator_ctrl_ids,
        use_mujoco_ctrl=use_mujoco_ctrl,
        use_joint_force=use_joint_force,
        limits=limits,
        frames=frames,
        markers=markers,
        free_bodies=free_bodies,
        cameras=cameras,
        robot_body_mask=robot_body_mask,
        mj_xml=mj_xml,
        usd_path=usd_path,
    )
