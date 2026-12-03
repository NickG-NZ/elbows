# Fine-tuning pretrained models

This reference covers pretrained models and their upstream adaptation workflows for `elbows_learn`.
Its scope includes vision-language-action models (VLAs), world-action models (WAMs), general
vision-language models (VLMs), vision models, and other trainable components. The initial entries
cover SO-101 manipulation; they are upstream options, not a declaration that each model is
integrated or validated in this repository.

Availability and links below were checked on 2026-12-01. Upstream packages, checkpoints, access
requirements, and licenses can change; pin their revisions when building a reproducible recipe.

## SO-101 action models

A robot-specific checkpoint can be evaluated without first collecting a new training dataset, but
successful transfer to a new scene is not guaranteed. A supported fine-tuning workflow means the
model can be adapted to SO-101 demonstrations; it does not make its generic base checkpoint a
ready-to-use controller.

| Model | Family | Available artifacts and workflow | Adaptation considerations |
| --- | --- | --- | --- |
| **Galaxea G0.5** | VLA | Official `g05-so101` checkpoint and SO-100/101 zero-shot deployment entrypoint, with a GPU policy server and LeRobot robot client. [Repository](https://github.com/OpenGalaxea/GalaxeaVLA) | A direct starting point for evaluating existing SO-101 weights. Match camera slots and robot conventions before inference. |
| **MolmoAct2** | VLA | Official `allenai/MolmoAct2-SO100_101`, trained on an SO-100/101 mixture with absolute joint-pose control. [Checkpoint](https://huggingface.co/allenai/MolmoAct2-SO100_101), [LeRobot integration](https://huggingface.co/docs/lerobot/molmoact2) | Supports inference and further fine-tuning. The upstream checkpoint uses normalization metadata tagged `so100_so101_molmoact2`; continuous action prediction is the recommended mode. |
| **SmolVLA** | VLA, 450M | `lerobot/smolvla_base`, SO-101 fine-tuning workflows, and community task checkpoints. [Model and workflow](https://huggingface.co/lerobot/smolvla_base) | A compact baseline for adapting to a particular task and camera setup. Plan on task-specific fine-tuning rather than assuming general manipulation from the base weights. |
| **π₀ / π₀.₅** | VLA | LeRobot training and deployment support, including SO-101 workflows. [SO-101 guide](https://wiki.seeedstudio.com/lerobot_so100m_new/), [π₀.₅ documentation](https://huggingface.co/docs/lerobot/pi05) | Treat generic base weights as adaptation starting points. Use an SO-101 dataset or a compatible task checkpoint, with matching state/action processing. |
| **GR00T N1.7** | VLA, 3B | Official base weights and adaptation stack, plus community SO-101 fine-tunes. [Official repository](https://github.com/NVIDIA/Isaac-GR00T), [community 11-task checkpoint](https://huggingface.co/ducido/GR00T-N1.7-SO101-11tasks) | Distinguish NVIDIA's general base from community task-specific weights. Check the latter's arm configuration, cameras, data coverage, and evaluation evidence. |
| **X-VLA** | VLA, 0.9B | LeRobot integration with explicit bimanual SO-101 action handling and community single-arm fine-tunes. [Documentation](https://huggingface.co/docs/lerobot/xvla), [single-arm example](https://huggingface.co/gpudad/xvla-so101-phase2-checkpoints) | Supports adaptation to different action dimensions. Bimanual and single-arm checkpoints require different mappings; do not simply truncate model outputs. |
| **FLUX 3 Action** | WAM | Official `black-forest-labs/flux-3-action-so101`, with LeRobot inference and LoRA adaptation. Models future video latents and action chunks; inference returns actions. [SO-101 workflow](https://huggingface.co/docs/lerobot/flux3) | The SO-101 package uses scene/wrist cameras and observation history. Preserve checkpoint processing and history settings during task adaptation. Check model access and the documented CUDA, PyTorch, and NATTEN compatibility requirements. |
| **DreamZero-SO101** | WAM, 14B backbone | Vizuara community LoRA release, SO-101 code, predicted actions, and generated future video. [Project](https://vizuara-ai-lab.github.io/dreamzero-so101/), [code](https://github.com/Vizuara-AI-Lab/dreamzero-so101), [adapter](https://huggingface.co/Vizuara/dreamzero-so101-lora) | An experimental adaptation option. The small adapter still requires the large backbone. Imagined rollouts and offline action errors do not establish physical task success. |

### WAM implementations requiring further SO-101 adaptation

These implementations expose training or fine-tuning interfaces, but the documented released
checkpoints reviewed here are primarily LIBERO-oriented. Their availability does not establish
ready-to-run SO-101 behavior.

| Model | Available integration | SO-101 implication |
| --- | --- | --- |
| **FastWAM** | LeRobot policy and training APIs; retains video modeling during training and predicts actions directly at inference. [Documentation](https://huggingface.co/docs/lerobot/fastwam) | The documentation includes an SO-101 rollout command using a user-provided checkpoint; adaptation and compatible weights are still required. |
| **LaWAM** | Native pretrained and LIBERO fine-tuned checkpoints, with a latent world/action model and flow-matching action head. [Documentation](https://huggingface.co/docs/lerobot/lawam) | Requires an SO-101 adaptation recipe and matching camera roles, state/action representation, and normalization. |
| **Long-WAM** | LeRobot fine-tuning and inference for inverse-dynamics and joint video/action variants; released examples use LIBERO. [Documentation](https://huggingface.co/docs/lerobot/longwam) | Requires SO-101 adaptation and a compatible observation-history pipeline. |

## Dataset and deployment contracts

For action-model adaptation, retain the following information with each dataset and checkpoint:

- **Observations:** camera roles and ordering, image preprocessing, observation history, measured
  robot state, timestamps, and language instructions.
- **Actions:** joint order, units, signs, calibration offsets, gripper convention, and whether
  commands are absolute positions, relative positions, or end-effector targets.
- **Timing:** recording frequency, prediction horizon, executed chunk length, replanning cadence,
  and inference latency.
- **Processing:** normalization statistics and the exact pre/post-processing configuration used
  during training. Robot type and matching tensor dimensions alone are insufficient.
- **Evaluation:** held-out data and physical task success where available. Keep offline prediction
  error, generated-video quality, simulation success, and real-robot success distinct.

In `elbows`, a hardware deployment must route commands through `robotd`; upstream LeRobot clients
are references for the model interface, not replacements for that runtime boundary. Record
commanded and measured state on hardware runs. Account for deployment limits and actuator response
when evaluating a learned controller; see the [recorded deployment lesson](../../.notes/lessons.md).

Use Python 3.11 or newer and `uv` for local dependencies; the repository's optional LeRobot extra
requires Python 3.12 or newer. GPU work goes through Modal, and interactive training runs require
user approval. Hardware motion requires the user to be present and request it.

## General VLM, vision, and other models

This reference also accommodates models that produce text, embeddings, detections, depth, or other
representations rather than robot actions. For each additional model, document:

- Upstream code, checkpoint identifier/revision, license, and access requirements.
- Inputs, outputs, preprocessing, and the downstream consumer of those outputs.
- Dataset format, labels or supervision, and train/validation separation.
- Supported adaptation method, such as full fine-tuning, LoRA, or a trained task head.
- Compute requirements, evaluation metrics, and any repository recipe or integration that exists.

Keep upstream capabilities separate from functionality implemented and validated in `elbows_learn`.
