"""Extract deterministic lane/curb pixel detections from WoodScape semantic masks."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import cv2
import numpy as np
import numpy.typing as npt


@dataclass(frozen=True)
class MaskExtractionResult:
    """Landmark pixel coordinates extracted from a 2D semantic label mask."""

    pixels: npt.NDArray[np.float64]
    total_landmark_pixels: int
    extracted_count: int
    class_counts: dict[int, int]


def extract_landmark_pixels(
    mask: npt.ArrayLike,
    *,
    class_ids: Sequence[int] = (2, 3),
    max_pixels: int = 400,
    min_row_fraction: float = 0.35,
    edge_only: bool = True,
) -> MaskExtractionResult:
    """Extract ``(u, v)`` pixel coordinates of painted road markings / curbs from a semantic mask.

    Args:
        mask: 2D integer semantic label image of shape ``(H, W)`` (WoodScape IDs:
            ``2=lanemarks``, ``3=curb``).
        class_ids: Semantic class IDs treated as ground map landmarks.
        max_pixels: Deterministic upper bound on returned pixel coordinates.
        min_row_fraction: Ignore pixels above ``min_row_fraction * H`` (sky / horizon).
        edge_only: When True, extract morphological boundary pixels so wide painted
            stripes do not flood the solver with redundant interior pixels.
    """
    arr = np.asarray(mask)
    if arr.ndim != 2 or arr.dtype.kind not in "iu":
        raise ValueError(
            f"mask must be a 2D integer array, got shape={arr.shape}, dtype={arr.dtype}"
        )
    if not class_ids:
        raise ValueError("class_ids must not be empty")
    if max_pixels < 1:
        raise ValueError("max_pixels must be positive")
    if not 0.0 <= min_row_fraction < 1.0:
        raise ValueError("min_row_fraction must be in [0, 1)")

    height = arr.shape[0]
    min_row = int(round(height * min_row_fraction))
    roi = arr[min_row:, :]

    binary = np.zeros(roi.shape, dtype=np.uint8)
    class_counts: dict[int, int] = {}
    for cid in class_ids:
        matched = roi == int(cid)
        count = int(np.count_nonzero(matched))
        class_counts[int(cid)] = count
        if count > 0:
            binary[matched] = 255

    total_landmark_pixels = int(np.count_nonzero(binary))
    if total_landmark_pixels == 0:
        return MaskExtractionResult(
            pixels=np.empty((0, 2), dtype=np.float64),
            total_landmark_pixels=0,
            extracted_count=0,
            class_counts=class_counts,
        )

    if edge_only:
        kernel = np.ones((3, 3), dtype=np.uint8)
        eroded = cv2.erode(binary, kernel, iterations=1)
        candidates = cv2.subtract(binary, eroded)
        if np.count_nonzero(candidates) == 0:
            candidates = binary
    else:
        candidates = binary

    rows, cols = np.nonzero(candidates)
    # Convert to (u, v) = (col, row + min_row)
    coords = np.column_stack([cols.astype(np.float64), (rows + min_row).astype(np.float64)])
    if len(coords) > max_pixels:
        indices = np.linspace(0, len(coords) - 1, num=max_pixels, dtype=np.intp)
        coords = coords[indices]

    return MaskExtractionResult(
        pixels=coords,
        total_landmark_pixels=total_landmark_pixels,
        extracted_count=int(len(coords)),
        class_counts=class_counts,
    )
