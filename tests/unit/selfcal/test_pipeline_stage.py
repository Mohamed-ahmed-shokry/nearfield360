"""Tests for DriftDiscountPolicy and SurroundSelfCalStage multi-camera orchestration."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from nearfield360.config import SelfCalConfig
from nearfield360.data.woodscape import CameraId
from nearfield360.geometry.rig import SurroundRig
from nearfield360.selfcal.compensation import CompensationDecision
from nearfield360.selfcal.mask_extractor import render_synthetic_semantic_mask
from nearfield360.selfcal.models import DriftStatus, RotationDelta
from nearfield360.selfcal.pipeline_stage import (
    DriftDiscountPolicy,
    PipelineSelfCalReport,
    SurroundSelfCalStage,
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
    assert summary.cameras["RV"].last_decision is CompensationDecision.REJECTED_UNTRUSTED_OR_FAULT
