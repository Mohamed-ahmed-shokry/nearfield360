"""Tests for DriftDiscountPolicy and SurroundSelfCalStage multi-camera orchestration."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from nearfield360.config import SelfCalConfig
from nearfield360.data.woodscape import CameraId
from nearfield360.geometry.bev import BevGrid
from nearfield360.geometry.rig import SurroundRig
from nearfield360.occupancy.evidence import OccupancyEvidence
from nearfield360.selfcal.compensation import CompensationDecision
from nearfield360.selfcal.crossview import (
    demo_four_camera_rig,
    synthesize_crossview_correspondences,
)
from nearfield360.selfcal.mask_extractor import render_synthetic_semantic_mask
from nearfield360.selfcal.models import DriftStatus, RotationDelta
from nearfield360.selfcal.persistence import (
    OverrideKeyring,
    sign_calibration_override,
    verify_calibration_override,
)
from nearfield360.selfcal.pipeline_stage import (
    DriftDiscountPolicy,
    PipelineSelfCalReport,
    SurroundSelfCalStage,
    apply_drift_discount,
)
from nearfield360.selfcal.scene import (
    demo_fisheye_camera,
    demo_parking_aisle_map,
    demo_parking_aisle_polylines,
)


def test_drift_discount_policy_weights_and_fault_quarantine() -> None:
    policy = DriftDiscountPolicy()

    assert policy.weight_for(DriftStatus.NOMINAL) == 1.0
    assert policy.weight_for(DriftStatus.WARNING) == 0.75
    assert policy.weight_for(DriftStatus.RECALIBRATE) == 0.25
    assert policy.weight_for(DriftStatus.UNOBSERVABLE) == 0.5
    assert policy.weight_for(DriftStatus.FAULT) == 0.0
    # Compensated restores RECALIBRATE/WARNING to 1.0, but FAULT stays quarantined at 0.0
    assert policy.weight_for(DriftStatus.RECALIBRATE, compensated=True) == 1.0
    assert policy.weight_for(DriftStatus.FAULT, compensated=True) == 0.0


def test_stage_compensates_drifted_camera_and_restores_evidence_weight(tmp_path: Path) -> None:
    cfg = SelfCalConfig(min_updates_to_apply=3)
    front_cam = demo_fisheye_camera(CameraId.FRONT)
    rig = SurroundRig([front_cam])
    polylines = demo_parking_aisle_polylines()
    stage = SurroundSelfCalStage(demo_parking_aisle_map(), cfg)

    assert stage.active_rig is None
    assert stage.evidence_weight(CameraId.FRONT) == 1.0

    drift = RotationDelta.from_degrees(pitch=1.4)
    mask = render_synthetic_semantic_mask(front_cam, polylines, drift, line_thickness_px=3, seed=0)

    # First 2 frames: below min_updates_to_apply -> discounted to RECALIBRATE weight (0.25)
    for _ in range(2):
        weights = stage.process_frame(rig, {CameraId.FRONT: mask})
        assert weights[CameraId.FRONT] == pytest.approx(0.25)

    # Frame 3: reaches min_updates_to_apply -> APPLIED and weight restored to 1.0
    weights_3 = stage.process_frame(rig, {CameraId.FRONT: mask})
    assert weights_3[CameraId.FRONT] == pytest.approx(1.0)
    assert stage.active_rig is not None

    report = stage.summary()
    assert report.frames_processed == 3
    assert report.compensated_cameras == ["FV"]
    assert report.quarantined_cameras == []
    assert report.cameras["FV"].last_decision is CompensationDecision.APPLIED
    assert PipelineSelfCalReport.model_validate_json(report.model_dump_json()) == report

    dash = tmp_path / "stage_hud.png"
    stage.render_dashboard(dash)
    img = cv2.imread(str(dash))
    assert img is not None and img.shape == (720, 1280, 3)


def test_stage_handles_unobservable_and_fault_quarantine() -> None:
    cfg = SelfCalConfig(
        association_gate_start_m=2.5,
        recalibrate_deg=0.8,
        max_compensation_deg=2.5,
        fault_deg=3.0,
    )
    front_cam = demo_fisheye_camera(CameraId.FRONT)
    rear_cam = demo_fisheye_camera(CameraId.REAR)
    rig = SurroundRig([front_cam, rear_cam])
    stage = SurroundSelfCalStage(demo_parking_aisle_map(), cfg)

    # Road-only blank mask for FRONT -> UNOBSERVABLE (weight 0.5)
    blank = np.ones((966, 1280), dtype=np.uint8)
    # Severe 3.5 deg yaw knock for REAR -> FAULT (quarantined, weight 0.0)
    severe_mask = render_synthetic_semantic_mask(
        rear_cam,
        demo_parking_aisle_polylines(),
        RotationDelta.from_degrees(yaw=3.5),
        line_thickness_px=3,
        seed=0,
    )

    weights = stage.process_frame(rig, {CameraId.FRONT: blank, CameraId.REAR: severe_mask})

    assert weights[CameraId.FRONT] == pytest.approx(0.5)
    assert weights[CameraId.REAR] == pytest.approx(0.0)
    summary = stage.summary()
    assert summary.cameras["FV"].status is DriftStatus.UNOBSERVABLE
    assert summary.quarantined_cameras == ["RV"]
    assert summary.quarantined_camera_frames == 1
    assert summary.cameras["RV"].last_decision is CompensationDecision.REJECTED_UNTRUSTED_OR_FAULT
    assert stage.active_camera(CameraId.FRONT) is not None
    assert stage.active_camera(CameraId.MIRROR_LEFT) is None


def test_apply_drift_discount_scales_occupancy_evidence_and_validates_bounds() -> None:
    grid = BevGrid(x_min=0.0, x_max=2.0, y_min=-1.0, y_max=1.0, resolution=1.0)
    raw = OccupancyEvidence(
        grid=grid,
        free=np.full(grid.shape, 4.0, dtype=np.float64),
        occupied=np.full(grid.shape, 2.0, dtype=np.float64),
        observed=np.full(grid.shape, 6, dtype=np.int64),
    )

    half = apply_drift_discount(raw, 0.5)
    zero = apply_drift_discount(raw, 0.0)

    np.testing.assert_allclose(half.free, 2.0)
    np.testing.assert_allclose(half.occupied, 1.0)
    np.testing.assert_allclose(zero.free, 0.0)
    np.testing.assert_allclose(zero.occupied, 0.0)

    with pytest.raises(ValueError, match="drift discount weight"):
        apply_drift_discount(raw, -0.1)
    with pytest.raises(ValueError, match="drift discount weight"):
        apply_drift_discount(raw, 1.1)
    with pytest.raises(ValueError, match="drift discount weight"):
        apply_drift_discount(raw, float("nan"))


def test_stage_override_warm_start_and_export_signed_override() -> None:
    cfg = SelfCalConfig(min_updates_to_apply=3)
    front_cam = demo_fisheye_camera(CameraId.FRONT)
    rig = SurroundRig([front_cam])
    polylines = demo_parking_aisle_polylines()
    drift = RotationDelta.from_degrees(pitch=1.4)
    hmac_key = "unit-test-hmac-material"
    initial = sign_calibration_override(
        {CameraId.FRONT: drift},
        vehicle_id="VEH-POWERCYCLE-01",
        secret_key=hmac_key,
        created_utc="2026-12-15T10:00:00Z",
    )

    stage = SurroundSelfCalStage(demo_parking_aisle_map(), cfg, initial_override=initial)
    # Before frame 1, export_signed_override returns empty deltas
    empty_export = stage.export_signed_override(secret_key=hmac_key)
    assert empty_export.deltas == {}
    assert empty_export.vehicle_id == cfg.default_vehicle_id
    assert verify_calibration_override(empty_export, secret_key=hmac_key)

    # Frame 1 immediately uses preloaded compensated extrinsics (weight 1.0, not 0.25)
    mask = render_synthetic_semantic_mask(front_cam, polylines, drift, line_thickness_px=3, seed=0)
    weights = stage.process_frame(rig, {CameraId.FRONT: mask})
    assert weights[CameraId.FRONT] == pytest.approx(1.0)

    summary = stage.summary(closed_loop_feedback=True, override_saved_path="out/override.json")
    assert summary.override_loaded is True
    assert summary.override_vehicle_id == "VEH-POWERCYCLE-01"
    assert summary.override_applied_cameras == ["FV"]
    assert summary.override_saved_path == "out/override.json"
    assert summary.compensated_cameras == ["FV"]

    exported = stage.export_signed_override(secret_key=hmac_key, vehicle_id="VEH-POWERCYCLE-01")
    assert "FV" in exported.deltas
    assert exported.deltas["FV"] == drift
    assert verify_calibration_override(exported, secret_key=hmac_key)


def test_stage_audit_crossview_detects_drift_and_recovers_after_compensation() -> None:
    cfg = SelfCalConfig(min_updates_to_apply=3)
    rig = demo_four_camera_rig()
    polylines = demo_parking_aisle_polylines()
    stage = SurroundSelfCalStage(demo_parking_aisle_map(), cfg)

    with pytest.raises(RuntimeError, match="at least one processed surround frame"):
        stage.audit_crossview()

    drift_fv = RotationDelta.from_degrees(pitch=1.4)
    masks = {
        cam.name: render_synthetic_semantic_mask(
            cam,
            polylines,
            drift_fv if cam.name is CameraId.FRONT else RotationDelta(),
            line_thickness_px=3,
            seed=0,
        )
        for cam in rig
    }

    # Frame 1: FV is drifted but not yet compensated -> crossview audit flags inconsistency
    stage.process_frame(rig, masks)
    before = stage.audit_crossview()
    assert before.overall_consistent is False
    assert before.worst_rms_m > cfg.crossview_threshold_m

    # Frames 2..3: FV reaches min_updates_to_apply and is compensated -> crossview recovers
    stage.process_frame(rig, masks)
    stage.process_frame(rig, masks)
    after = stage.audit_crossview()
    assert after.overall_consistent is True
    assert after.worst_rms_m <= cfg.crossview_threshold_m

    # Explicit pair_correspondences path works identically
    explicit_corrs = synthesize_crossview_correspondences(
        rig, drifted_deltas={CameraId.FRONT: drift_fv}, pixel_noise_px=0.0, seed=1
    )
    explicit_report = stage.audit_crossview(explicit_corrs, threshold_m=0.20)
    assert explicit_report.overall_consistent is True
    assert stage.summary().crossview_report == explicit_report

    # Partial 1-camera rig gracefully yields empty pairs (overall_consistent=False)
    single_stage = SurroundSelfCalStage(demo_parking_aisle_map(), cfg)
    single_stage.process_frame(
        SurroundRig([rig.get(CameraId.FRONT)]), {CameraId.FRONT: masks[CameraId.FRONT]}
    )
    partial_report = single_stage.audit_crossview()
    assert partial_report.pairs == []
    assert partial_report.overall_consistent is False


def test_stage_keyring_export_and_lifecycle_summary() -> None:
    cfg = SelfCalConfig(min_updates_to_apply=3)
    rig = demo_four_camera_rig()
    polylines = demo_parking_aisle_polylines()
    drift = RotationDelta.from_degrees(pitch=1.2)

    ring_v1 = OverrideKeyring(active_key_id="k1", keys={"k1": "stage-key-material-v1"})
    ring_v2 = OverrideKeyring(
        active_key_id="k2",
        keys={"k1": "stage-key-material-v1", "k2": "stage-key-material-v2"},
    )
    initial = sign_calibration_override(
        {CameraId.FRONT: drift},
        vehicle_id="VEH-KEYRING-01",
        keyring=ring_v1,
        created_utc="2026-12-16T00:00:00Z",
        ttl_hours=24.0,
    )
    stage = SurroundSelfCalStage(demo_parking_aisle_map(), cfg, initial_override=initial)
    masks = {
        cam.name: render_synthetic_semantic_mask(
            cam,
            polylines,
            drift if cam.name is CameraId.FRONT else RotationDelta(),
            line_thickness_px=3,
            seed=0,
        )
        for cam in rig
    }
    stage.process_frame(rig, masks)

    summary = stage.summary()
    assert summary.override_key_id == "k1"
    assert summary.override_expires_utc == "2026-12-17T00:00:00Z"

    exported = stage.export_signed_override(
        keyring=ring_v2,
        vehicle_id="VEH-KEYRING-01",
        created_utc="2026-12-16T01:00:00Z",
        ttl_hours=48.0,
    )
    assert exported.key_id == "k2"
    assert exported.expires_utc == "2026-12-18T01:00:00Z"
    assert verify_calibration_override(exported, keyring=ring_v2, check_expiry=False)


def test_stage_guard_crossview_or_rollback_restores_consistency_on_bad_override() -> None:
    cfg = SelfCalConfig(min_updates_to_apply=3, crossview_rollback_enabled=True)
    rig = demo_four_camera_rig()
    polylines = demo_parking_aisle_polylines()
    rollback_material = "stage-rollback-test-material"
    bad_override = sign_calibration_override(
        {CameraId.FRONT: RotationDelta.from_degrees(pitch=1.5)},
        vehicle_id="VEH-ROLLBACK-01",
        secret_key=rollback_material,
    )
    stage = SurroundSelfCalStage(demo_parking_aisle_map(), cfg, initial_override=bad_override)
    # True cameras have zero drift, so the bad FV override creates cross-view inconsistency
    clean_masks = {
        cam.name: render_synthetic_semantic_mask(
            cam, polylines, RotationDelta(), line_thickness_px=3, seed=0
        )
        for cam in rig
    }
    stage.process_frame(rig, clean_masks)

    result = stage.guard_crossview_or_rollback()
    assert result.triggered is True
    assert result.suspect_cameras == ["FV"]
    assert result.rolled_back_cameras == ["FV"]
    assert result.before_report.overall_consistent is False
    assert result.after_report.overall_consistent is True
    assert result.restored_consistency is True

    summary = stage.summary()
    assert summary.crossview_rollback == result
    assert summary.compensated_cameras == []
    assert summary.cameras["FV"].last_decision is CompensationDecision.ROLLED_BACK

    # Calling again when already consistent is a no-op
    noop = stage.guard_crossview_or_rollback()
    assert noop.triggered is False
    assert noop.restored_consistency is True

    # Disabled rollback guard reports inconsistency without rolling back
    disabled_cfg = SelfCalConfig(min_updates_to_apply=3, crossview_rollback_enabled=False)
    disabled_stage = SurroundSelfCalStage(
        demo_parking_aisle_map(), disabled_cfg, initial_override=bad_override
    )
    disabled_stage.process_frame(rig, clean_masks)
    disabled_res = disabled_stage.guard_crossview_or_rollback()
    assert disabled_res.triggered is False
    assert disabled_res.rolled_back_cameras == []
    assert disabled_res.restored_consistency is False
