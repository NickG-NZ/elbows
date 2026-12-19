"""Convert a trained segmenter (segmenter.pt) to CoreML, for the Neural Engine, and check it against PyTorch.

coremltools is tested with PyTorch up to 2.7, so this runs in its own pinned environment, not the project's:

    uv run --no-project --python 3.12 --with coremltools --with torch==2.7.0 --with torchvision==0.22.0 \\
        --with "numpy<2.3" --with imageio python elbows_learn/scripts/perception/export_coreml.py \\
        runs/perception/segmenter_v1/segmenter.pt runs/perception/synthetic_v1

The model takes raw RGB in 0-255, shaped (1, 3, 480, 640), and returns the object probability per pixel, (1, 1, 480,
640): normalisation and the sigmoid are built in. Writes segmenter.mlpackage next to the checkpoint.
"""

import argparse
import json
import time
from pathlib import Path

import coremltools as ct
import imageio.v2 as imageio
import numpy as np
import torch
from torchvision.models.segmentation import lraspp_mobilenet_v3_large

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1) * 255
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1) * 255


class Deployable(torch.nn.Module):
    """Same layers as elbows_learn.perception.segmenter.SegmenterNet (its `net`), plus normalisation and sigmoid."""

    def __init__(self):
        super().__init__()
        self.net = lraspp_mobilenet_v3_large(weights=None, weights_backbone=None, num_classes=1)

    def forward(self, rgb):
        return self.net((rgb - MEAN) / STD)["out"].sigmoid()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("dataset", type=Path, help="to check the conversion on validation images")
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--width", type=int, default=640)
    args = parser.parse_args()
    model = Deployable().eval()
    model.load_state_dict(torch.load(args.checkpoint, map_location="cpu"))
    example = torch.rand(1, 3, args.height, args.width) * 255
    traced = torch.jit.trace(model, example)
    mlmodel = ct.convert(
        traced,
        inputs=[ct.TensorType(name="rgb", shape=example.shape)],
        outputs=[ct.TensorType(name="probability")],
        compute_units=ct.ComputeUnit.ALL,
        minimum_deployment_target=ct.target.macOS13,
    )
    out = args.checkpoint.with_name("segmenter.mlpackage")
    mlmodel.save(str(out))
    # Check against PyTorch on validation images, and time it.
    indices = json.loads((args.dataset / "split.json").read_text())["val"][:20]
    differences, agreements = [], []
    for index in indices:
        image = imageio.imread(args.dataset / "images" / f"{index:06d}.jpg")
        rgb = torch.from_numpy(image).permute(2, 0, 1)[None].float()
        reference = model(rgb).detach().numpy()
        converted = mlmodel.predict({"rgb": rgb.numpy()})["probability"]
        differences.append(np.abs(reference - converted).max())
        agreements.append(((reference > 0.5) == (converted > 0.5)).mean())
    rgb = {"rgb": example.numpy()}
    for _ in range(5):
        mlmodel.predict(rgb)
    start = time.perf_counter()
    for _ in range(50):
        mlmodel.predict(rgb)
    print(f"wrote {out}")
    print(
        f"vs PyTorch on {len(indices)} validation images: max probability difference {max(differences):.3f}, "
        f"mask agreement {np.mean(agreements):.4%}"
    )
    print(
        f"{(time.perf_counter() - start) / 50 * 1000:.1f} ms per {args.width}x{args.height} frame (CoreML, all compute units)"
    )


if __name__ == "__main__":
    main()
