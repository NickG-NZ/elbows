"""The object segmenter: a per-pixel "rolling object" mask from one camera frame.

torchvision's LR-ASPP MobileNetV3 (BSD-3) with one output class, fine-tuned from ImageNet weights. It is fast where
it runs: converted to CoreML, ~3.4 ms per 640x480 frame on an M-series Neural Engine (`.notes/research/rl-policies.md`).
Training augments for what synthetic renders lack: scale and crop, colour, blur along a random direction (motion),
noise, and blanked patches that hide part of the object (occlusion; the hidden pixels leave the mask too).
Validation reports the mask's intersection over union, the centroid error (what the tracker uses) and how often an
empty frame yields a mask.
"""

from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass
from pathlib import Path

import cv2
import imageio.v2 as imageio
import numpy as np
import torch
import torch.nn.functional as F
from jaxtyping import Float, UInt8
from torch import Tensor, nn
from torchvision.models import MobileNet_V3_Large_Weights
from torchvision.models.segmentation import lraspp_mobilenet_v3_large

from .measurement import Detection

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


class SegmenterNet(nn.Module):
    """LR-ASPP MobileNetV3 returning one logit map at the input's resolution."""

    def __init__(self, pretrained: bool = True):
        super().__init__()
        weights = MobileNet_V3_Large_Weights.IMAGENET1K_V1 if pretrained else None
        self.net = lraspp_mobilenet_v3_large(weights=None, weights_backbone=weights, num_classes=1)

    def forward(self, x: Float[Tensor, "batch 3 height width"]) -> Float[Tensor, "batch 1 height width"]:
        return self.net(x)["out"]


def to_input(image: UInt8[np.ndarray, "height width 3"]) -> Float[Tensor, "3 height width"]:
    return (torch.from_numpy(image).permute(2, 0, 1).float() / 255 - MEAN) / STD


class SegmentationDataset(torch.utils.data.Dataset):
    def __init__(self, root: str | Path, split: str, crop: int = 320, augment: bool = True):
        self.root = Path(root)
        self.indices = json.loads((self.root / "split.json").read_text())[split]
        self.crop = crop
        self.augment = augment

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, k: int) -> tuple[Tensor, Tensor]:
        index = self.indices[k]
        image = imageio.imread(self.root / "images" / f"{index:06d}.jpg")
        mask = imageio.imread(self.root / "masks" / f"{index:06d}.png") > 127
        x = to_input(image)
        y = torch.from_numpy(mask).float()[None]
        if self.augment:
            x, y = augment(x, y, self.crop)
        return x, y


def augment(x: Tensor, y: Tensor, crop: int) -> tuple[Tensor, Tensor]:
    """Scale and crop, flip, colour, motion blur, noise and occluding patches, on a normalised image and its mask."""
    scale = random.uniform(0.6, 1.4)
    size = (max(crop, int(x.shape[1] * scale)), max(crop, int(x.shape[2] * scale)))
    x = F.interpolate(x[None], size=size, mode="bilinear", align_corners=False)[0]
    y = F.interpolate(y[None], size=size, mode="nearest")[0]
    top = random.randint(0, size[0] - crop)
    left = random.randint(0, size[1] - crop)
    x = x[:, top : top + crop, left : left + crop]
    y = y[:, top : top + crop, left : left + crop]
    if random.random() < 0.5:
        x = x.flip(-1)
        y = y.flip(-1)
    # Colour: brightness, contrast and a per-channel gain, in normalised units.
    x = x * random.uniform(0.7, 1.3) + random.uniform(-0.4, 0.4) + torch.empty(3, 1, 1).uniform_(-0.2, 0.2)
    if random.random() < 0.4:  # motion blur along a random direction
        length = random.randint(3, 11)
        angle = random.uniform(0, math.pi)
        kernel = torch.zeros(length, length)
        for t in torch.linspace(-1, 1, 2 * length):
            row = round((length - 1) / 2 * (1 + t.item() * math.sin(angle)))
            col = round((length - 1) / 2 * (1 + t.item() * math.cos(angle)))
            kernel[row, col] = 1.0
        kernel = (kernel / kernel.sum()).expand(3, 1, length, length)
        x = F.conv2d(x[None], kernel, padding=length // 2, groups=3)[0][:, :crop, :crop]
    x = x + torch.randn_like(x) * random.uniform(0.0, 0.15)
    for _ in range(random.randint(0, 2)):  # occluding patches: hidden pixels aren't visible object either
        h = random.randint(crop // 10, crop // 3)
        w = random.randint(crop // 10, crop // 3)
        r = random.randint(0, crop - h)
        c = random.randint(0, crop - w)
        x[:, r : r + h, c : c + w] = torch.randn(3, 1, 1)
        y[:, r : r + h, c : c + w] = 0.0
    return x, y


def segmentation_loss(logits: Tensor, target: Tensor) -> Tensor:
    probability = logits.sigmoid()
    overlap = (probability * target).sum((1, 2, 3))
    dice = 1 - (2 * overlap + 1) / (probability.sum((1, 2, 3)) + target.sum((1, 2, 3)) + 1)
    return F.binary_cross_entropy_with_logits(logits, target) + dice.mean()


@dataclass
class Validation:
    iou: float  # mean over frames with an object
    centroid_error_px: float  # median, frames with an object found
    found: float  # fraction of frames with an object where the mask is nonempty
    false_positive: float  # fraction of empty frames where the mask is nonempty


@torch.no_grad()
def validate(model: nn.Module, dataset: SegmentationDataset, device: torch.device, min_pixels: int = 30) -> Validation:
    model.eval()
    ious, errors, found, false_positives, empty = [], [], [], 0, 0
    for k in range(len(dataset)):
        x, y = dataset[k]
        mask = (model(x[None].to(device))[0, 0] > 0).cpu()
        truth = y[0] > 0.5
        if truth.sum() < min_pixels:
            empty += 1
            false_positives += int(mask.sum() >= min_pixels)
            continue
        ious.append(float((mask & truth).sum() / (mask | truth).sum()))
        found.append(bool(mask.sum() >= min_pixels))
        if mask.sum() >= min_pixels:
            rows, cols = torch.nonzero(mask, as_tuple=True)
            true_rows, true_cols = torch.nonzero(truth, as_tuple=True)
            error = math.hypot(
                rows.float().mean() - true_rows.float().mean(), cols.float().mean() - true_cols.float().mean()
            )
            errors.append(error)
    model.train()
    return Validation(
        iou=float(np.mean(ious)),
        centroid_error_px=float(np.median(errors)) if errors else math.nan,
        found=float(np.mean(found)),
        false_positive=false_positives / max(empty, 1),
    )


class Segmenter:
    """A trained segmenter for inference on full frames (PyTorch; CoreML export is a separate step)."""

    def __init__(self, checkpoint: str | Path, device: str | torch.device | None = None):
        self.device = torch.device(device or ("mps" if torch.backends.mps.is_available() else "cpu"))
        self.model = SegmenterNet(pretrained=False)
        self.model.load_state_dict(torch.load(checkpoint, map_location="cpu"))
        self.model.to(self.device).eval()

    @torch.no_grad()
    def probability(self, image: UInt8[np.ndarray, "height width 3"]) -> Float[np.ndarray, "height width"]:
        return self.model(to_input(image)[None].to(self.device))[0, 0].sigmoid().cpu().numpy()


class CoreMLSegmenter:
    """The exported segmenter (`segmenter.mlpackage`, from scripts/perception/export_coreml.py) on CoreML, which
    runs it on the Neural Engine. Takes RGB frames at the size it was exported for (640x480 by default)."""

    def __init__(self, path: str | Path):
        import coremltools as ct  # macOS only

        self.model = ct.models.MLModel(str(path), compute_units=ct.ComputeUnit.ALL)

    def probability(self, image: UInt8[np.ndarray, "height width 3"]) -> Float[np.ndarray, "height width"]:
        rgb = np.ascontiguousarray(image.transpose(2, 0, 1)[None], dtype=np.float32)
        return self.model.predict({"rgb": rgb})["probability"][0, 0]


def detect(
    probability: Float[np.ndarray, "height width"], threshold: float = 0.5, min_pixels: int = 30
) -> Detection | None:
    """The object as the largest connected blob above `threshold`, or None if it's smaller than `min_pixels`."""
    mask = (probability > threshold).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if count <= 1:
        return None
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    if stats[largest, cv2.CC_STAT_AREA] < min_pixels:
        return None
    blob = labels == largest
    x = stats[largest, cv2.CC_STAT_LEFT]
    y = stats[largest, cv2.CC_STAT_TOP]
    box = np.array([x, y, x + stats[largest, cv2.CC_STAT_WIDTH], y + stats[largest, cv2.CC_STAT_HEIGHT]], float)
    return Detection(box, float(probability[blob].mean()), blob)
