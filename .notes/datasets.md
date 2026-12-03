# Datasets for training experiments

Public LeRobot-format datasets to pretrain or fine-tune on. Stock SO-101 data is 6-D (5 joints + gripper);
the custom arm's extra forearm-roll joint would need padding or a separate action head. Details are from the
dataset cards as of 2026-12-02.

## lerobot/community_dataset_v3
https://huggingface.co/datasets/lerobot/community_dataset_v3

- Cross-embodiment pretraining mix (SmolVLA/VLAb, arXiv 2506.01844): 791 community sub-datasets, 46 robot
  types, mostly SO-100/SO-101 single arms (plus Koch, ARX5, bimanual, mobile, a few humanoids).
- 50.6k episodes, 26M frames, 251 h, 964 GB. Apache 2.0.
- 2 to 4+ camera views, varying FPS, 12 action-dimension layouts; not a unified schema (the card warns of
  collate errors out of the box) and not success-filtered. Filter to the SO-101 subsets for our arm.

## BeingBeyond/Being-H-EDU_SO101
https://huggingface.co/datasets/BeingBeyond/Being-H-EDU_SO101

- SO-101 follower, single task "Pick the cube into the plate", 30 FPS, 727 MB. License not stated.
- Cameras: wrist 240x320, external 480x640. State and action 6-D joint positions.
- Variants: raw (210 episodes, v2.1), filtered (189), trimmed (189 episodes, 35k frames, idle frames removed;
  recommended), and a v3.0 copy of raw.
- Built for Being-H0.5 post-training, which uses delta actions for the five joints (gripper absolute).

## ddduk/so101_pick_place_unified_success_v3
https://huggingface.co/datasets/ddduk/so101_pick_place_unified_success_v3

- SO-101, pick-and-place, 3 language tasks across three visual domains (toy bean, orange cube, banana on a
  black mat). 128 episodes, 67.6k frames, 661 MB. Apache 2.0.
- Cameras: top and wrist, both 480x640, AV1. State and action 6-D joint positions, 30 Hz. LeRobot v3.0.
- Success-only: 10 failed episodes removed from 138 by manual review; unified schema across six sessions.
  Ships a domain-stratified 103/25 train/val split. Mat color is confounded with object, lighting and session.
