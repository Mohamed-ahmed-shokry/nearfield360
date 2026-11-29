"""Tests for WoodScape semantic mask landmark extraction and mask-to-ICP recovery."""

from __future__ import annotations

import numpy as np
import pytest

from nearfield360.selfcal.icp import ImageLandmarkCalibrator
from nearfield360.selfcal.mask_extractor import (
    extract_landmark_pixels,
    render_synthetic_semantic_mask,
)
from nearfield360.selfcal.models import RotationDelta
from nearfield360.selfcal.scene import (
    demo_fisheye_camera,
    demo_parking_aisle_map,
    demo_parking_aisle_polylines,
)


def test_extract_landmark_pixels_filters_classes_roi_and_caps_count() -> None:
    mask = np.zeros((100, 120), dtype=np.uint8)
    mask[10:20, 10:50] = 2  # above min_row_fraction=0.35 -> ignored
    mask[60:65, 20:100] = 2  # lanemarks (5 x 80 = 400 px)
    mask[80:82, 10:60] = 3  # curb (2 x 50 = 100 px)

    result = extract_landmark_pixels(
        mask, class_ids=(2, 3), max_pixels=50, min_row_fraction=0.35, centerline_only=False
    )

    assert result.total_landmark_pixels == 500
    assert result.extracted_count == 50
    assert result.pixels.shape == (50, 2)
    assert result.class_counts == {2: 400, 3: 100}
    assert float(result.pixels[:, 1].min()) >= 35.0


def test_extract_landmark_pixels_returns_empty_when_no_classes_present() -> None:
    mask = np.ones((60, 80), dtype=np.uint8)  # road only

    result = extract_landmark_pixels(mask, class_ids=(2, 3))

    assert result.total_landmark_pixels == 0
    assert result.extracted_count == 0
    assert result.pixels.shape == (0, 2)
    assert result.class_counts == {2: 0, 3: 0}


def test_extract_and_render_validate_inputs() -> None:
    with pytest.raises(ValueError, match="2D integer"):
        extract_landmark_pixels(np.zeros((10, 10, 3), dtype=np.uint8))
    with pytest.raises(ValueError, match="2D integer"):
        extract_landmark_pixels(np.zeros((10, 10), dtype=np.float32))
    with pytest.raises(ValueError, match="class_ids"):
        extract_landmark_pixels(np.zeros((10, 10), dtype=np.uint8), class_ids=())
    with pytest.raises(ValueError, match="max_pixels"):
        extract_landmark_pixels(np.zeros((10, 10), dtype=np.uint8), max_pixels=0)
    with pytest.raises(ValueError, match="min_row_fraction"):
        extract_landmark_pixels(np.zeros((10, 10), dtype=np.uint8), min_row_fraction=1.0)

    cam = demo_fisheye_camera()
    polylines = demo_parking_aisle_polylines()
    with pytest.raises(ValueError, match="line_thickness_px"):
        render_synthetic_semantic_mask(cam, polylines, RotationDelta(), line_thickness_px=0)
    with pytest.raises(ValueError, match="clutter_blobs"):
        render_synthetic_semantic_mask(cam, polylines, RotationDelta(), clutter_blobs=-1)


@pytest.mark.parametrize("thickness", [1, 3, 5])
def test_mask_to_icp_recovers_rotation_across_stripe_thicknesses(thickness: int) -> None:
    camera = demo_fisheye_camera()
    truth = RotationDelta.from_degrees(roll=0.5, pitch=-0.3, yaw=0.4)
    mask = render_synthetic_semantic_mask(
        camera,
        demo_parking_aisle_polylines(),
        truth,
        line_thickness_px=thickness,
        clutter_blobs=6,
        seed=0,
    )

    extracted = extract_landmark_pixels(mask, class_ids=(2, 3), max_pixels=400)
    result = ImageLandmarkCalibrator().calibrate(camera, extracted.pixels, demo_parking_aisle_map())

    error_deg = float(
        np.degrees(np.max(np.abs(result.estimate.delta.as_vector() - truth.as_vector())))
    )
    assert result.converged and result.estimate.observable
    assert error_deg < 0.05
