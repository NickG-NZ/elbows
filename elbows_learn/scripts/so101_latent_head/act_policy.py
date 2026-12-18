"""Mask-conditioned SO-101 adapter for LeRobot ACT. Commands are absolute joint targets in radians."""

from pathlib import Path

import numpy as np
import torch
from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.utils.constants import ACTION, OBS_ENV_STATE, OBS_STATE
from varied_bc import goal_features

FRONT = "observation.images.front"
WRIST = "observation.images.wrist"
IMAGE_SHAPE = (3, 96, 128)


def target_cue(front: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Describe the requested block once, while its mask and RGB are registered."""
    mask = np.asarray(mask, dtype=bool)
    spatial = goal_features(mask, "mask")
    color = front[mask].mean(axis=0) / 255
    return np.concatenate((spatial, color)).astype(np.float32)


def config_for(chunk_size: int, ensemble: float | None, *, device: str, pretrained: bool) -> ACTConfig:
    if chunk_size < 1 or (ensemble is not None and not np.isfinite(ensemble)):
        raise ValueError("Expected a positive chunk length and a finite ensemble coefficient")
    return ACTConfig(
        chunk_size=chunk_size,
        n_action_steps=1,
        temporal_ensemble_coeff=ensemble,
        device=device,
        pretrained_backbone_weights="ResNet18_Weights.IMAGENET1K_V1" if pretrained else None,
        input_features={
            FRONT: PolicyFeature(FeatureType.VISUAL, IMAGE_SHAPE),
            WRIST: PolicyFeature(FeatureType.VISUAL, IMAGE_SHAPE),
            OBS_STATE: PolicyFeature(FeatureType.STATE, (6,)),
            OBS_ENV_STATE: PolicyFeature(FeatureType.ENV, (197,)),
        },
        output_features={ACTION: PolicyFeature(FeatureType.ACTION, (6,))},
    )


class Processing:
    """One observation and action convention for expert windows and autonomous rollouts."""

    def __init__(self, stats: dict[str, torch.Tensor], device: str):
        self.stats = {k: v.to(device) for k, v in stats.items()}
        self.device = device
        self.rgb_mean = torch.tensor([0.485, 0.456, 0.406], device=device)[None, :, None, None]
        self.rgb_std = torch.tensor([0.229, 0.224, 0.225], device=device)[None, :, None, None]

    def image(self, rgb: torch.Tensor) -> torch.Tensor:
        x = rgb.to(self.device).permute(0, 3, 1, 2).float().div_(255)
        return (x - self.rgb_mean) / self.rgb_std

    def observation(self, front, wrist, q, cue):
        return {
            FRONT: self.image(front),
            WRIST: self.image(wrist),
            OBS_STATE: (q.to(self.device) - self.stats["q_mean"]) / self.stats["q_std"],
            OBS_ENV_STATE: cue.to(self.device),
        }

    def encode_action(self, command):
        return (command.to(self.device) - self.stats["command_mean"]) / self.stats["command_std"]

    def decode_action(self, normalized):
        return normalized * self.stats["command_std"] + self.stats["command_mean"]


class ACTController:
    wrist = True
    goal_cue = "mask"

    def __init__(self, checkpoint: Path, ensemble: float | None, device="cpu"):
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        cfg = config_for(saved["chunk_size"], ensemble, device=device, pretrained=False)
        self.policy = ACTPolicy(cfg)
        self.policy.load_state_dict(saved["state"])
        self.policy.to(device).eval()
        self.processing = Processing(saved["stats"], device)
        self.cue = None

    def begin_episode(self, front, mask):
        self.policy.reset()
        self.cue = torch.from_numpy(target_cue(front, mask))[None]

    @torch.inference_mode()
    def select_command(self, dual_rgb, q):
        if self.cue is None:
            raise RuntimeError("Initialize the target from the reset frame before selecting actions")
        images = torch.from_numpy(dual_rgb)
        obs = self.processing.observation(
            images[None, ..., :3], images[None, ..., 3:], torch.from_numpy(q)[None], self.cue
        )
        return self.processing.decode_action(self.policy.select_action(obs))[0].cpu().numpy()
