"""Extract deterministic lane/curb pixel detections from WoodScape semantic masks."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import pairwise

import cv2
import numpy as np
import numpy.typing as npt

from nearfield360.geometry.camera import CalibratedCamera
from nearfield360.selfcal.models import RotationDelta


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
    centerline_only: bool = True,
) -> MaskExtractionResult:
    """Extract ``(u, v)`` pixel coordinates of painted road markings / curbs from a semantic mask.

    Args:
        mask: 2D integer semantic label image of shape ``(H, W)`` (WoodScape IDs:
            ``2=lanemarks``, ``3=curb``).
        class_ids: Semantic class IDs treated as ground map landmarks.
        max_pixels: Deterministic upper bound on returned pixel coordinates.
        min_row_fraction: Ignore pixels above ``min_row_fraction * H`` (sky / horizon).
        centerline_only: When True, extract distance-transform medial-axis (ridge)
            pixels so wide painted stripes yield unbiased centerline coordinates.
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
    min_row = round(height * min_row_fraction)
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

    if centerline_only:
        dist = cv2.distanceTransform(binary, cv2.DIST_L2, 3)
        kernel = np.ones((3, 3), dtype=np.uint8)
        local_max = cv2.dilate(dist, kernel)
        candidates = np.where((binary > 0) & (dist >= local_max - 1e-6), np.uint8(255), np.uint8(0))
        if np.count_nonzero(candidates) == 0:  # pragma: no cover - positive dist always has a max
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
        extracted_count=len(coords),
        class_counts=class_counts,
    )


def render_synthetic_semantic_mask(
    camera: CalibratedCamera,
    polylines: Sequence[Sequence[tuple[float, float]]],
    true_delta: RotationDelta,
    *,
    class_id: int = 2,
    line_thickness_px: int = 3,
    clutter_blobs: int = 0,
    ground_z: float = 0.0,
    seed: int = 0,
) -> npt.NDArray[np.uint8]:
    """Render a WoodScape-format ``uint8`` semantic mask of drifted HD-map markings.

    Paints the lower ground region as class ``1`` (road) and projects every
    polyline segment through ``camera`` rotated by ``true_delta`` into class
    ``class_id`` (default ``2=lanemarks``). Optional random clutter blobs simulate
    false semantic detections on the road surface.
    """
    if line_thickness_px < 1:
        raise ValueError("line_thickness_px must be positive")
    if clutter_blobs < 0:
        raise ValueError("clutter_blobs must be non-negative")

    width = camera.model.intrinsics.width
    height = camera.model.intrinsics.height
    mask = np.zeros((height, width), dtype=np.uint8)
    mask[height // 2 :, :] = 1  # WoodScape road class in ground half

    origin = camera.camera_to_vehicle.translation
    rot_t = true_delta.matrix()
    for polyline in polylines:
        for start, end in pairwise(polyline):
            t = np.linspace(0.0, 1.0, num=64, dtype=np.float64)
            pts_3d = np.column_stack(
                [
                    start[0] + t * (end[0] - start[0]),
                    start[1] + t * (end[1] - start[1]),
                    np.full_like(t, ground_z),
                ]
            )
            nominal_rays = (pts_3d - origin) @ rot_t
            proj = camera.project_vehicle(origin + nominal_rays, check_image_bounds=True)
            valid_px = proj.pixels[proj.valid]
            if len(valid_px) >= 2:
                poly_int = np.round(valid_px).astype(np.int32).reshape(-1, 1, 2)
                cv2.polylines(mask, [poly_int], False, int(class_id), line_thickness_px)

    if clutter_blobs > 0:
        rng = np.random.default_rng(seed)
        for _ in range(clutter_blobs):
            cx = int(rng.integers(20, max(21, width - 20)))
            cy = int(rng.integers(height // 2 + 20, max(height // 2 + 21, height - 20)))
            radius = int(rng.integers(3, 10))
            cv2.circle(mask, (cx, cy), radius, int(class_id), -1)

    return mask
