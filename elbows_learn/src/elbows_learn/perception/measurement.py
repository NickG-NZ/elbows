"""From a detection in the image to the cylinder's position (and footprint) on the table.

A cylinder lying on the table has its axis at height = its radius, so a single calibrated camera fixes its position:
the ray through the mask's centroid meets the plane z = radius near the axis's midpoint. Casting all the mask's
pixels onto that plane gives a footprint: its long direction estimates the axis when the cylinder is longer than it
is wide, and its extents the size (roughly: the footprint is stretched along the viewing direction).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from jaxtyping import Bool, Float

from .camera import CameraModel


@dataclass(frozen=True)
class Detection:
    box: Float[np.ndarray, " 4"]  # x0, y0, x1, y1 in pixels
    score: float = 1.0
    mask: Bool[np.ndarray, "height width"] | None = None


@dataclass(frozen=True)
class CylinderMeasurement:
    position: Float[np.ndarray, " 2"]  # the axis's midpoint on the table plane (m, base frame)
    axis: Float[np.ndarray, " 2"] | None  # unit horizontal axis direction from the footprint, if it is elongated
    length_estimate: float | None  # m, along the axis, from the footprint
    width_estimate: float | None  # m, across it


def locate_cylinder(detection: Detection, camera: CameraModel, radius: float) -> CylinderMeasurement:
    if detection.mask is not None and detection.mask.any():
        rows, cols = np.nonzero(detection.mask)
        pixels = np.column_stack([cols + 0.5, rows + 0.5])
        centre = pixels.mean(axis=0)
    else:
        x0, y0, x1, y1 = detection.box
        pixels = None
        centre = np.array([(x0 + x1) / 2, (y0 + y1) / 2])
    position = camera.pixel_to_plane(centre[None], radius)[0, :2]
    axis = None
    length = None
    width = None
    if pixels is not None and len(pixels) >= 20:
        footprint = camera.pixel_to_plane(pixels, radius)[:, :2]
        footprint = footprint[np.isfinite(footprint).all(axis=1)]
        offsets = footprint - footprint.mean(axis=0)
        eigenvalues, eigenvectors = np.linalg.eigh(np.cov(offsets.T))
        main = eigenvectors[:, 1]
        along = offsets @ main
        across = offsets @ eigenvectors[:, 0]
        length = float(np.percentile(along, 98) - np.percentile(along, 2))
        width = float(np.percentile(across, 98) - np.percentile(across, 2))
        if eigenvalues[1] > 1.5 * eigenvalues[0]:  # elongated enough for its long direction to mean something
            axis = main / np.linalg.norm(main)
    return CylinderMeasurement(position, axis, length, width)
