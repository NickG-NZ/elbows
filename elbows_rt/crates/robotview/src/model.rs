//! A robot model from its URDF: link meshes, and forward kinematics from joint positions to each
//! link's pose in the model's base frame.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use glam::{Affine3A, EulerRot, Quat, Vec3};

pub struct Visual {
    pub link: String,
    pub mesh: PathBuf,
    /// Mesh pose in its link's frame, and its scale.
    pub origin: Affine3A,
    pub scale: Vec3,
    pub rgba: Option<[f32; 4]>,
}

enum Motion {
    Fixed,
    Revolute(Vec3),
    Prismatic(Vec3),
}

struct Joint {
    name: String,
    parent: String,
    child: String,
    origin: Affine3A,
    motion: Motion,
}

pub struct Model {
    root: String,
    /// Parents before children.
    joints: Vec<Joint>,
    pub visuals: Vec<Visual>,
}

impl Model {
    pub fn load(path: &Path) -> Result<Self, String> {
        let urdf = urdf_rs::read_file(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let dir = path.parent().unwrap_or(Path::new("."));
        Self::from_urdf(&urdf, dir).map_err(|e| format!("{}: {e}", path.display()))
    }

    fn from_urdf(urdf: &urdf_rs::Robot, dir: &Path) -> Result<Self, String> {
        let colors: HashMap<&str, [f32; 4]> = urdf
            .materials
            .iter()
            .filter_map(|m| Some((m.name.as_str(), rgba(m.color.as_ref()?))))
            .collect();
        let mut visuals = Vec::new();
        for link in &urdf.links {
            for v in &link.visual {
                let urdf_rs::Geometry::Mesh { filename, scale } = &v.geometry else {
                    continue; // primitives aren't drawn yet
                };
                let rgba = v.material.as_ref().and_then(|m| {
                    m.color
                        .as_ref()
                        .map(rgba)
                        .or_else(|| colors.get(m.name.as_str()).copied())
                });
                visuals.push(Visual {
                    link: link.name.clone(),
                    mesh: resolve(dir, filename),
                    origin: pose(&v.origin),
                    scale: scale.as_ref().map_or(Vec3::ONE, |s| vec3(&s.0)),
                    rgba,
                });
            }
        }

        let children: Vec<&str> = urdf.joints.iter().map(|j| j.child.link.as_str()).collect();
        let roots: Vec<&String> = urdf
            .links
            .iter()
            .map(|l| &l.name)
            .filter(|l| !children.contains(&l.as_str()))
            .collect();
        let [root] = roots[..] else {
            return Err(format!("expected one root link, found {roots:?}"));
        };
        // Order joints parents-first by walking out from the root.
        let mut joints = Vec::new();
        let mut frontier = vec![root.clone()];
        while let Some(link) = frontier.pop() {
            for j in urdf.joints.iter().filter(|j| j.parent.link == link) {
                let axis = vec3(&j.axis.xyz.0).normalize_or_zero();
                let motion = match j.joint_type {
                    urdf_rs::JointType::Revolute | urdf_rs::JointType::Continuous => {
                        Motion::Revolute(axis)
                    }
                    urdf_rs::JointType::Prismatic => Motion::Prismatic(axis),
                    _ => Motion::Fixed,
                };
                joints.push(Joint {
                    name: j.name.clone(),
                    parent: link.clone(),
                    child: j.child.link.clone(),
                    origin: pose(&j.origin),
                    motion,
                });
                frontier.push(j.child.link.clone());
            }
        }
        Ok(Self {
            root: root.clone(),
            joints,
            visuals,
        })
    }

    /// Names of the joints that move.
    pub fn movable_joints(&self) -> impl Iterator<Item = &str> {
        self.joints
            .iter()
            .filter(|j| !matches!(j.motion, Motion::Fixed))
            .map(|j| j.name.as_str())
    }

    /// Every link's pose in the base frame, given each joint's position (rad or m; 0 if unknown).
    pub fn link_poses(&self, q: impl Fn(&str) -> Option<f32>) -> HashMap<&str, Affine3A> {
        let mut poses = HashMap::from([(self.root.as_str(), Affine3A::IDENTITY)]);
        for j in &self.joints {
            let parent = poses
                .get(j.parent.as_str())
                .copied()
                .unwrap_or(Affine3A::IDENTITY);
            let x = q(&j.name).unwrap_or(0.0);
            let motion = match j.motion {
                Motion::Fixed => Affine3A::IDENTITY,
                Motion::Revolute(axis) => Affine3A::from_quat(Quat::from_axis_angle(axis, x)),
                Motion::Prismatic(axis) => Affine3A::from_translation(axis * x),
            };
            poses.insert(j.child.as_str(), parent * j.origin * motion);
        }
        poses
    }
}

/// URDF `rpy` is roll, pitch, yaw about fixed X, Y, Z: R = Rz(yaw) · Ry(pitch) · Rx(roll).
fn pose(p: &urdf_rs::Pose) -> Affine3A {
    let [r, pitch, y] = p.rpy.0.map(|v| v as f32);
    Affine3A::from_rotation_translation(
        Quat::from_euler(EulerRot::ZYX, y, pitch, r),
        vec3(&p.xyz.0),
    )
}

fn vec3(v: &[f64; 3]) -> Vec3 {
    Vec3::new(v[0] as f32, v[1] as f32, v[2] as f32)
}

fn rgba(c: &urdf_rs::Color) -> [f32; 4] {
    c.rgba.0.map(|v| v as f32)
}

/// Mesh paths are relative to the URDF; `package://<pkg>/` and `file://` prefixes are dropped.
fn resolve(dir: &Path, filename: &str) -> PathBuf {
    let rel = match filename.strip_prefix("package://") {
        Some(rest) => rest.split_once('/').map_or(rest, |(_, path)| path),
        None => filename.strip_prefix("file://").unwrap_or(filename),
    };
    dir.join(rel)
}

#[cfg(test)]
mod tests {
    use super::*;

    const ARM: &str = r#"<robot name="arm">
      <link name="base"/>
      <link name="upper"><visual><geometry><mesh filename="package://arm/meshes/u.stl"/></geometry>
        <material name="red"/></visual></link>
      <link name="tip"/>
      <material name="red"><color rgba="1 0 0 1"/></material>
      <joint name="shoulder" type="revolute">
        <parent link="base"/><child link="upper"/><origin xyz="0 0 1" rpy="0 0 0"/><axis xyz="0 0 1"/>
        <limit lower="-3" upper="3" effort="1" velocity="1"/>
      </joint>
      <joint name="tip_frame" type="fixed">
        <parent link="upper"/><child link="tip"/><origin xyz="1 0 0" rpy="0 0 0"/>
      </joint>
    </robot>"#;

    #[test]
    fn forward_kinematics_and_meshes() {
        let urdf = urdf_rs::read_from_string(ARM).unwrap();
        let model = Model::from_urdf(&urdf, Path::new("/m")).unwrap();
        assert_eq!(model.movable_joints().collect::<Vec<_>>(), ["shoulder"]);
        let poses = model.link_poses(|j| (j == "shoulder").then_some(std::f32::consts::FRAC_PI_2));
        let tip = poses["tip"].translation;
        assert!(
            (Vec3::from(tip) - Vec3::new(0.0, 1.0, 1.0)).length() < 1e-6,
            "{tip:?}"
        );
        let v = &model.visuals[0];
        assert_eq!(
            (v.link.as_str(), v.mesh.as_path()),
            ("upper", Path::new("/m/meshes/u.stl"))
        );
        assert_eq!(v.rgba, Some([1.0, 0.0, 0.0, 1.0]));
    }

    #[test]
    fn urdf_rpy_is_fixed_axis_xyz() {
        let p = urdf_rs::Pose {
            xyz: urdf_rs::Vec3([0.0; 3]),
            rpy: urdf_rs::Vec3([
                std::f64::consts::FRAC_PI_2,
                0.0,
                std::f64::consts::FRAC_PI_2,
            ]),
        };
        // Roll 90° then yaw 90°: X → Y, and Y → Z.
        let r = pose(&p);
        assert!((r.transform_vector3(Vec3::X) - Vec3::Y).length() < 1e-6);
        assert!((r.transform_vector3(Vec3::Y) - Vec3::Z).length() < 1e-6);
    }
}
