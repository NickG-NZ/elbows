# Datasets for training experiments

Public datasets to pretrain or fine-tune on. Stock SO-101 data is 6-D (5 joints + gripper); the custom arm's
extra forearm-roll joint would need padding or a separate action head. Only the LeRobot community mix and the
two SO-101 datasets below contain SO-100/SO-101 data; none of the large cross-embodiment datasets does.
Details are from dataset cards, papers and the Hugging Face API as of 2026-12-02 (SO-101 sets) and 2026-12-09
(the rest). Sizes are self-reported, and trajectory counts are not comparable across datasets: compare hours.
RoboAtom's recount (Table 1, arXiv 2610.40207) keeps the authors' hours but finds AgiBot World Beta's
"1M trajectories" are 1,001,552 sub-task segments in 141,563 full trajectories, and Galaxea's "100k" are
108,775 segments in 19,183 trajectories.

Data use for a FastWAM-style model: the video loss can use any manipulation video, including other robots and
humans, while the action loss needs consistent actions for our embodiment. FastWAM itself used no robot
pretraining: Wan2.2 was fine-tuned directly on LIBERO or RoboTwin demos.

## Summary

| Dataset | Source | Embodiments | Size | License | SO-101 |
| --- | --- | --- | --- | --- | --- |
| lerobot/community_dataset_v3 | real | 46 types, mostly SO-100/101 | 50.6k episodes, 251 h | Apache 2.0 | yes |
| Being-H-EDU_SO101 | real | SO-101 | 189 episodes (trimmed) | not stated | yes |
| so101_pick_place_unified_success_v3 | real | SO-101 | 128 episodes | Apache 2.0 | yes |
| Open X-Embodiment | real (60 pooled datasets) | 22, mostly single arms | 1M+ trajectories | CC-BY 4.0 | no |
| OXE-AugE | real video, robot repainted | 9 single arms | 4.4M+ trajectories, ~1 TB | CC BY 4.0 | no |
| AgiBot World Beta | real | AgiBot G1 mobile bimanual humanoid | 142k trajectories (1.0M segments), 2,976 h, ~44 TB | CC BY-NC-SA 4.0 | no |
| DROID | real | Franka Panda | 76k successes, 350 h, 564 scenes | CC-BY 4.0 | no |
| Galaxea Open-World | real | Galaxea R1 Lite mobile bimanual | 19k trajectories (109k segments), 500 h, ~13 TB | CC BY-NC-SA 4.0 | no |
| RoboAtom-Data | annotations over real + sim | 32 | 1.45M trajectories, 16.9k h | MIT | no |
| GR00T X-Embodiment-Sim | sim | GR1 humanoid, Panda, G1 | ~345k trajectories, ~1.9 TB | CC-BY 4.0 | no |
| GR00T-Teleop-G1 | real | Unitree G1 | 1,000 trajectories | CC-BY 4.0 | no |
| EgoSuite-Open100K | human egocentric video | humans (no robot actions) | 100k h claimed, 10k h released | commercial training, no resale | n/a |
| FORM-HOI (NVIDIA) | human multiview stereo video + 4D annotations | humans (no robot actions released yet) | paper 5,325 episodes, 43.6 h; released preview 4,135 episodes, 29.1 h, ~4.5 TB | CC BY 4.0 | n/a |
| LIBERO | sim, human teleop | Franka (unverified) | 130 tasks × 50 demos | not stated | no |
| RoboTwin 2.0 | sim, generated | 4 to 5 dual-arm setups | 100k+ trajectories | MIT | no |

## SO-101 data

### lerobot/community_dataset_v3
https://huggingface.co/datasets/lerobot/community_dataset_v3

- Real. Cross-embodiment pretraining mix (SmolVLA/VLAb, arXiv 2506.01844): 791 community sub-datasets, 46 robot
  types, mostly SO-100/SO-101 single arms (plus Koch, ARX5, bimanual, mobile, a few humanoids).
- 50.6k episodes, 26M frames, 251 h, 964 GB. Apache 2.0.
- 2 to 4+ camera views, varying FPS, 12 action-dimension layouts; not a unified schema (the card warns of
  collate errors out of the box) and not success-filtered. Filter to the SO-101 subsets for our arm.

### BeingBeyond/Being-H-EDU_SO101
https://huggingface.co/datasets/BeingBeyond/Being-H-EDU_SO101

- Real. SO-101 follower, single task "Pick the cube into the plate", 30 FPS, 727 MB. License not stated.
- Cameras: wrist 240x320, external 480x640. State and action 6-D joint positions.
- Variants: raw (210 episodes, v2.1), filtered (189), trimmed (189 episodes, 35k frames, idle frames removed;
  recommended), and a v3.0 copy of raw.
- Built for Being-H0.5 post-training, which uses delta actions for the five joints (gripper absolute).

### ddduk/so101_pick_place_unified_success_v3
https://huggingface.co/datasets/ddduk/so101_pick_place_unified_success_v3

- Real. SO-101, pick-and-place, 3 language tasks across three visual domains (toy bean, orange cube, banana on
  a black mat). 128 episodes, 67.6k frames, 661 MB. Apache 2.0.
- Cameras: top and wrist, both 480x640, AV1. State and action 6-D joint positions, 30 Hz. LeRobot v3.0.
- Success-only: 10 failed episodes removed from 138 by manual review; unified schema across six sessions.
  Ships a domain-stratified 103/25 train/val split. Mat color is confounded with object, lighting and session.

## Real robots, cross-embodiment and large single-robot

### Open X-Embodiment (OXE)
https://robotics-transformer-x.github.io/ · https://github.com/google-deepmind/open_x_embodiment · arXiv 2310.08864

- Real. 60 existing datasets pooled from 34 labs (the paper says 21 institutions). 22 embodiments: single arms
  (Franka, WidowX, Google Robot, UR5, xArm, Kuka, ...), bimanual and quadrupeds.
- 1M+ trajectories, 527 skills (160,266 tasks). Total storage not stated.
- RLDS via TFDS in `gs://gdm-robotics-open-x-embodiment/`. Cameras and action spaces vary per sub-dataset.
- CC-BY 4.0 data, Apache 2.0 code. 2023, updated to arXiv v9 in May 2025.

### OXE-AugE
https://oxe-auge.github.io/ · https://huggingface.co/oxe-auge · arXiv 2512.13100

- Real OXE episodes with the robot visually swapped ("cross-painting"); probably inpainted real backgrounds with
  a rendered target robot (inference from the paired `*_inpainting` repos). ICML 2026.
- Up to 9 single-arm embodiments per episode: Google Robot, Jaco, Kinova3, Kuka iiwa, Sawyer, UR5e, WidowX,
  xArm7, plus the source robot. Covers 16 OXE source datasets (about 60% of the Octo mixture).
- 4.4M+ trajectories, about 1 TB, 197 HF repos. 128x128 video per robot view; 7-D end-effector pose state.
- LeRobot v3.0, 20 fps (example card); RLDS export in code. CC BY 4.0.

### AgiBot World (Alpha, Beta, 2026)
https://huggingface.co/datasets/agibot-world/AgiBotWorld-Beta · https://github.com/OpenDriveLab/AgiBot-World ·
arXiv 2503.06669

- Real teleoperation in replicated real-life scenes. Gated on HF (auto-approve).
- AgiBot G1 mobile dual-arm humanoid: two 7-DoF arms, waist, mobile base; gripper, 6-DoF dexterous hand or
  visuo-tactile gripper. 100 robots.
- Beta: 1,001,552 claimed trajectories (RoboAtom: 141,563 trajectories, 1,001,552 segments), 2,976 h, 217 tasks, 106 scenes in 5 domains, 3,000+ objects; ~44 TB
  (GitHub), ~50 TB on HF. Alpha: curated subset, 92k trajectories, 236 h, 36 tasks, ~8.5 TB.
- 8 cameras (front RGB-D, fisheye, per-end-effector, rear). Joint and end-effector state; 30 Hz action chunks.
  Convertible to LeRobot v2.1. CC BY-NC-SA 4.0. Alpha Dec 2024, Beta Mar 2025.
- AgiBot World 2026: real free-form collection on AgiBot G2, ~17.9 TB, LeRobot v2.1, CC BY-NC-SA 4.0
  (RoboAtom counts 28k trajectories, 592 h). Matching sim data is in GenieSim.

### DROID
https://droid-dataset.github.io/ · https://huggingface.co/datasets/lerobot/droid_1.0.1 · arXiv 2403.12945

- Real teleoperation (Oculus Quest 2) on single-arm Franka Panda. 76k successful trajectories, 350 h, 564
  scenes, 52 buildings, 86 tasks, 13 institutions. The broadest scene diversity here.
- 2 exterior ZED 2 stereo cameras + 1 wrist ZED Mini; 1,417 viewpoints, calibration and depth. Joint and
  Cartesian actions; 3 language annotations for 95% of successes.
- RLDS 1.7 TB (180x320 images); raw stereo HD 8.7 TB. LeRobot v3.0 port: 95,658 episodes (includes failures),
  27.6M frames, 15 fps, ~415 GB. CC-BY 4.0. RSS 2024.

### Galaxea Open-World Dataset
https://huggingface.co/datasets/OpenGalaxea/Galaxea-Open-World-Dataset · arXiv 2509.00576

- Real mobile manipulation by teleoperation, one embodiment: Galaxea R1 Lite (two 6-DoF arms, 3-DoF torso,
  omnidirectional base). The Fast-WAM real-robot experiment used this robot.
- 500+ h, 100k claimed trajectories (RoboAtom: 19,183 trajectories, 108,775 segments), 150 task categories, 50 scenes, 1,600+ objects.
  ~13 TB on HF in 227 task archives. Gated.
- Stereo head camera + 2 RealSense D405 wrist cameras; subtask language in Chinese and English.
  LeRobot v2.1 (also RLDS). CC BY-NC-SA 4.0. Sep 2025.

### RoboAtom-Data
https://huggingface.co/datasets/InternRobotics/RoboAtom · arXiv 2610.40207

- Annotation layer only: time-aligned atomic-action segments (skill, text, start/end frame) over existing
  datasets, whose video and sensor data you download separately.
- 1,446,974 trajectories, 6.88M segments, 16,882 h (about 9,375 h real, 7,508 h sim), 3,334 tasks, 32
  embodiments. Sources include AgiBot World Beta and 2026, Galaxea, RoboMIND (1.0, 2.0), RH20T, RoboCOIN, LIBERO,
  RoboCasa and RoboTwin 2.0.
- JSONL, ~16.7 GB. MIT. Oct 2026.
- Released annotations may cover only part of a source: the appendix reportedly lists AgiBot World Beta at
  2,227 of 2,976 h and AgiBot World 2026 at 24 of 592 h (unverified, from a summary of Appendix A.2; the
  paper does not explain the gap with Table 1).

## Simulated and synthetic

### NVIDIA GR00T datasets
https://huggingface.co/datasets/nvidia/PhysicalAI-Robotics-GR00T-X-Embodiment-Sim

- **GR00T-X-Embodiment-Sim:** simulated GR00T N1 post-training data. About 345k trajectories, ~1.87 TB:
  240k GR1 humanoid tabletop (24 tasks), 24k downsampled GR1, 72k Panda on a mobile base in kitchens (24 tasks),
  9k bimanual Panda/GR1, 102 Unitree G1 loco-manipulation. GR00T-flavoured LeRobot v2.0, 20 fps. CC-BY 4.0.
  Mar 2025.
- **GR00T-Teleop-G1:** real teleop on Unitree G1 with tri-finger hands, 4 fruit pick-and-place tasks, 1,000
  trajectories, ~400 MB, 640x480 at 20 fps. CC-BY 4.0.
- **GR00T-Teleop-Sim:** sim teleop on GR1 with Fourier hands, 24 tasks × 1,000, 256x256 at 20 fps, ~91 GB repo.
  CC-BY-NC 4.0.
- **PhysicalAI-GR00T-Tuned-Tasks:** synthetic (Isaac Lab, MimicGen from 5 Apple Vision Pro demos), GR1, 2 tasks
  × 1,000, 26.5 GB. CC-BY 4.0.
- **GR00T-GR1:** 92 real GR1 videos without actions (DreamGen). The `GR00T-Teleop-GR1` card actually describes
  DreamDojo, a world model pretrained on 44k h of human egocentric video.

### LIBERO
https://libero-project.github.io/datasets · https://huggingface.co/datasets/yuanty/LIBERO-fastwam ·
arXiv 2306.03310

- Simulated (robosuite) with human-teleoperated demos; Franka (unverified). 130 tasks in 4 suites (Spatial 10,
  Object 10, Goal 10, LIBERO-100 = LIBERO-90 + LIBERO-10/Long), 50 demos per task. Workspace and wrist RGB,
  proprioception, language. NeurIPS 2023.
- `yuanty/LIBERO-fastwam`: the FastWAM training set. The 4 suites as "no_noops", regenerated with MuJoCo 3.3.2
  (version-sensitive): 1,712 episodes, 277,713 frames, ~9.4 GB, 2 cameras. LeRobot v2.1 and v3.0. CC BY 4.0.

### RoboTwin 2.0
https://robotwin-platform.github.io/ · https://huggingface.co/datasets/TianxingChen/RoboTwin2.0 ·
arXiv 2506.18088

- Simulated and automatically generated (MLLM code generation) with heavy domain randomization (clutter,
  lighting, background, table height, language). 50 dual-arm tasks, 731 objects.
- Embodiments: 5 per the paper; HF has aloha-agilex, ARX-X5, Franka and UR5 pairs. Each task has 50 clean +
  500 randomized demos per embodiment, 100k+ trajectories. HDF5, with LeRobot conversions. MIT. Jun 2025.
- `yuanty/robotwin2.0-fastwam`: the FastWAM training set. aloha-agilex only (inference), 27,500 episodes
  (50 tasks × 550), 6.08M frames, 50 fps, ~84 GB, LeRobot v2.1. MIT.

## Human video

### EgoSuite-Open100K (Lightwheel / Guanglun Intelligence)
https://huggingface.co/collections/LightwheelAI/egosuite-open100k ·
https://huggingface.co/blog/LightwheelAI/egosuite-open100k

- Human egocentric video, no robot actions. 100k h, 15,000+ tasks and scenes claimed; the first 10k h were
  released in Aug 2026, the rest staged.
- Splits: EgoStand (head view + hand pose, 80k h planned), EgoProStandard (wrist + head view, 8k h),
  full-body-pose variants, and EgoDemo (50 h sample, ~1.5 TB). 21 keypoints per hand, 22 full-body keypoints.
- LeRobot v3.0 and MCAP. Gated with manual review. License allows commercial training, not redistribution.
- Candidate for video-only co-training and for learning from human hand demonstrations.

### FORM-HOI (NVIDIA, Dec 2026)
https://huggingface.co/datasets/nvidia/form-hoi · https://arxiv.org/abs/2612.15683 ·
https://nvidia-isaac.github.io/FORM-HOI/

- Exocentric, markerless 4D capture of people handling everyday objects: four synchronized stereo pairs at the
  corners of a 3–4 m square. Paper: 50 subjects, 96 objects in 77 categories, 5,325 episodes, 43.6 h.
- Released v0.1.0 is a preview without the held-out objects: 4,135 episodes, 29.1 h, 22 subjects, 61 objects,
  ~4.5 TB. CC BY 4.0, commercial use allowed. More is promised.
- Per episode: 4 RGB streams (1536×1152, MP4), 4 depth streams (768×576), human and object masks, camera
  calibration, whole-body motion (SOMA and MHR parameters, not SMPL-X or MANO), per-frame metric 6-DoF object
  pose, a textured metric object mesh, symmetry axes and quality-flag intervals. Against Vicon: about 1 cm
  body and 0.25–0.6 cm object error.
- Tasks are whole-body loco-manipulation with one rigid object per episode and a short text description:
  carrying jugs, baskets and boxes, dragging chairs, sitting on stools. Tabletop one-hand pick-and-place is a
  small subset, and many objects are too large for the SO-101 gripper.
- Robot use in the paper: body motion retargeted to a Unitree G1 with Dex3 hands, then a simulation policy
  (CHORD) trained to track the retarget and object trajectory. Object-tracking success rose from 10.7% without
  the human reference to 78.3% with it. The retargets, contact labels (palm within 2 cm of the object) and
  simulation-ready objects are not released yet.
- For us: metric object trajectories plus hand trajectories suit the human-demonstration hypothesis and
  video co-training of a WAM, and the object meshes could seed simulated scenes. A parallel-gripper mapping
  (grasp width, approach pose) would be our own work.
