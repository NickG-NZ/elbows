"""URDF forward kinematics for task goal checks, independent of physics engines."""

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import torch
from jaxtyping import Float
from torch import Tensor


class UrdfKinematics:
    def __init__(self, path: str | Path, joint_names: tuple[str, ...]):
        root = ET.parse(path).getroot()
        self.joint_names = joint_names
        self.children: dict[str, list[tuple[str, str, int | None, torch.Tensor, torch.Tensor]]] = {}
        child_links = set()
        for joint in root.findall("joint"):
            kind = joint.get("type")
            if kind not in {"fixed", "revolute", "continuous", "prismatic"} or joint.find("mimic") is not None:
                raise ValueError(f"unsupported kinematic joint {joint.get('name')}: {kind} or mimic")
            parent, child = joint.find("parent").get("link"), joint.find("child").get("link")
            child_links.add(child)
            origin = joint.find("origin")
            xyz = [float(v) for v in origin.get("xyz", "0 0 0").split()] if origin is not None else [0.0, 0.0, 0.0]
            rpy = [float(v) for v in origin.get("rpy", "0 0 0").split()] if origin is not None else [0.0, 0.0, 0.0]
            r, p, y = rpy
            cr, cp, cy = np.cos([r, p, y])
            sr, sp, sy = np.sin([r, p, y])
            rotation = [
                [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                [-sp, cp * sr, cp * cr],
            ]
            transform = torch.eye(4)
            transform[:3, :3] = torch.tensor(rotation)
            transform[:3, 3] = torch.tensor(xyz)
            axis_element = joint.find("axis")
            axis = torch.tensor(
                [float(v) for v in axis_element.get("xyz", "1 0 0").split()]
                if axis_element is not None
                else [1.0, 0.0, 0.0]
            )
            if kind == "fixed":
                axis = torch.tensor([1.0, 0.0, 0.0])
            if axis.norm() == 0:
                raise ValueError(f"zero axis for {joint.get('name')}")
            axis /= axis.norm()
            index = None if kind == "fixed" else joint_names.index(joint.get("name"))
            self.children.setdefault(parent, []).append((child, kind, index, transform, axis))
        roots = [link.get("name") for link in root.findall("link") if link.get("name") not in child_links]
        if len(roots) != 1:
            raise ValueError("URDF must have one root link")
        self.root = roots[0]

    def positions(self, poses: Float[Tensor, "batch num_joints"]) -> dict[str, Float[Tensor, "batch 3"]]:
        """Link origins in the robot root frame for a batch of joint positions."""
        return {name: transform[:, :3, 3] for name, transform in self.transforms(poses).items()}

    def transforms(self, poses: Float[Tensor, "batch num_joints"]) -> dict[str, Float[Tensor, "batch 4 4"]]:
        """Homogeneous transforms from each link frame into the robot root frame."""
        identity = torch.eye(4, device=poses.device, dtype=poses.dtype).expand(len(poses), 4, 4)
        frames = {self.root: identity}
        pending = [self.root]
        while pending:
            parent = pending.pop()
            for child, kind, index, origin, axis in self.children.get(parent, []):
                transform = frames[parent] @ origin.to(poses)
                if index is not None:
                    motion = identity.clone()
                    axis = axis.to(poses)
                    q = poses[:, index]
                    if kind == "prismatic":
                        motion[:, :3, 3] = q[:, None] * axis
                    else:
                        x, y, z = axis.unbind()
                        zero = torch.zeros_like(x)
                        skew = torch.stack([zero, -z, y, z, zero, -x, -y, x, zero]).reshape(3, 3)
                        motion[:, :3, :3] += q.sin()[:, None, None] * skew + (1 - q.cos())[:, None, None] * (
                            skew @ skew
                        )
                    transform = transform @ motion
                frames[child] = transform
                pending.append(child)
        return frames
