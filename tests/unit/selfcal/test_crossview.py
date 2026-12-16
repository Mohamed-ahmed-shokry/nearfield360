"""Unit tests for multi-camera cross-view extrinsic consistency checking."""

from __future__ import annotations

import math

import pytest

from nearfield360.data.woodscape import CameraId
from nearfield360.geometry.rig import SurroundRig
from nearfield360.selfcal.compensation import apply_rotation_delta
from nearfield360.selfcal.crossview import (
    ADJACENT_CAMERA_PAIRS,
    CrossViewConsistencyReport,
    check_crossview_consistency,
    demo_four_camera_rig,
    identify_inconsistent_cameras,
    synthesize_crossview_correspondences,
)
from nearfield360.selfcal.models import RotationDelta


def test_calibrated_four_camera_rig_is_consistent_zero_noise() -> None:
    rig = demo_four_camera_rig()
    corr = synthesize_crossview_correspondences(rig, points_per_pair=16, pixel_noise_px=0.0, seed=0)
    report = check_crossview_consistency(rig, corr, threshold_m=0.15)

    assert report.overall_consistent is True
    assert len(report.pairs) == len(ADJACENT_CAMERA_PAIRS)
    assert report.worst_rms_m == pytest.approx(0.0, abs=1e-6)
    assert all(p.consistent and p.num_correspondences == 16 for p in report.pairs)


def test_drift_on_front_camera_flags_only_front_pairs_and_compensation_recovers() -> None:
    rig = demo_four_camera_rig()
    drift = RotationDelta.from_degrees(pitch=1.5)
    corr = synthesize_crossview_correspondences(
        rig,
        drifted_deltas={CameraId.FRONT: drift},
        points_per_pair=16,
        pixel_noise_px=0.5,
        seed=42,
    )

    before = check_crossview_consistency(rig, corr, threshold_m=0.15)
    assert before.overall_consistent is False
    assert before.worst_rms_m > 0.3

    by_pair = {(p.camera_a, p.camera_b): p for p in before.pairs}
    assert by_pair[(CameraId.FRONT, CameraId.MIRROR_LEFT)].consistent is False
    assert by_pair[(CameraId.FRONT, CameraId.MIRROR_RIGHT)].consistent is False
    assert by_pair[(CameraId.REAR, CameraId.MIRROR_LEFT)].consistent is True
    assert by_pair[(CameraId.REAR, CameraId.MIRROR_RIGHT)].consistent is True

    compensated_rig = SurroundRig(
        [apply_rotation_delta(cam, drift) if cam.name == CameraId.FRONT else cam for cam in rig]
    )
    after = check_crossview_consistency(compensated_rig, corr, threshold_m=0.15)
    assert after.overall_consistent is True
    assert after.worst_rms_m < 0.15
    assert after.worst_rms_m < before.worst_rms_m


def test_empty_and_out_of_bounds_correspondences_mark_inconsistent() -> None:
    rig = demo_four_camera_rig()
    report = check_crossview_consistency(
        rig,
        {
            (CameraId.FRONT, CameraId.MIRROR_LEFT): [],
            (CameraId.REAR, CameraId.MIRROR_RIGHT): [((-50.0, -50.0), (5000.0, 5000.0))],
        },
        threshold_m=0.15,
    )

    assert report.overall_consistent is False
    assert len(report.pairs) == 2
    assert all(not p.consistent and p.num_correspondences == 0 for p in report.pairs)


def test_empty_pair_mapping_is_not_consistent() -> None:
    rig = demo_four_camera_rig()
    report = check_crossview_consistency(rig, {}, threshold_m=0.15)

    assert report.overall_consistent is False
    assert report.pairs == []
    assert report.worst_rms_m == 0.0


def test_validation_errors_on_bad_threshold_and_points() -> None:
    rig = demo_four_camera_rig()
    with pytest.raises(ValueError, match="threshold_m"):
        check_crossview_consistency(rig, {}, threshold_m=0.0)
    with pytest.raises(ValueError, match="threshold_m"):
        check_crossview_consistency(rig, {}, threshold_m=math.nan)
    with pytest.raises(ValueError, match="points_per_pair"):
        synthesize_crossview_correspondences(rig, points_per_pair=0)


def test_crossview_report_json_round_trip() -> None:
    rig = demo_four_camera_rig()
    corr = synthesize_crossview_correspondences(rig, points_per_pair=8, pixel_noise_px=0.2, seed=7)
    report = check_crossview_consistency(rig, corr, threshold_m=0.2)

    restored = CrossViewConsistencyReport.model_validate_json(report.model_dump_json())
    assert restored == report


def test_identify_inconsistent_cameras_isolates_single_multi_and_nominal() -> None:
    rig = demo_four_camera_rig()

    # Nominal rig -> empty list
    clean_corr = synthesize_crossview_correspondences(rig, points_per_pair=12, pixel_noise_px=0.0)
    clean_report = check_crossview_consistency(rig, clean_corr, threshold_m=0.15)
    assert identify_inconsistent_cameras(clean_report) == []

    # Empty report -> empty list
    empty_report = check_crossview_consistency(rig, {}, threshold_m=0.15)
    assert identify_inconsistent_cameras(empty_report) == []

    # Single drifted camera (FV) -> isolated uniquely
    fv_corr = synthesize_crossview_correspondences(
        rig,
        drifted_deltas={CameraId.FRONT: RotationDelta.from_degrees(pitch=1.5)},
        points_per_pair=12,
        pixel_noise_px=0.2,
        seed=1,
    )
    fv_report = check_crossview_consistency(rig, fv_corr, threshold_m=0.15)
    assert identify_inconsistent_cameras(fv_report) == [CameraId.FRONT]

    # Single failed pair -> both participating cameras returned sorted
    single_pair = check_crossview_consistency(
        rig, {(CameraId.REAR, CameraId.MIRROR_LEFT): []}, threshold_m=0.15
    )
    assert identify_inconsistent_cameras(single_pair) == [CameraId.MIRROR_LEFT, CameraId.REAR]
