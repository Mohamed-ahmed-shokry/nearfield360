"""Map-anchored online extrinsic self-calibration and camera drift monitoring."""

from __future__ import annotations

from nearfield360.selfcal.association import (
    NearestResult,
    PolylineMap,
    associate_pixel_detections,
)
from nearfield360.selfcal.compensation import (
    CompensationDecision,
    CompensationRecord,
    ExtrinsicCompensationManager,
    apply_rotation_delta,
)
from nearfield360.selfcal.estimator import ExtrinsicSelfCalibrator
from nearfield360.selfcal.icp import (
    AssociationRound,
    ImageCalibrationResult,
    ImageLandmarkCalibrator,
)
from nearfield360.selfcal.mask_extractor import (
    MaskExtractionResult,
    extract_landmark_pixels,
    render_synthetic_semantic_mask,
)
from nearfield360.selfcal.models import (
    CalibrationEstimate,
    DriftReport,
    DriftStatus,
    GroundObservation,
    RotationDelta,
    rotation_matrix,
)
from nearfield360.selfcal.monitor import TRUSTED_STATUSES, DriftMonitor
from nearfield360.selfcal.pipeline_stage import (
    CameraSelfCalSnapshot,
    DriftDiscountPolicy,
    PipelineSelfCalReport,
    SurroundSelfCalStage,
    apply_drift_discount,
)
from nearfield360.selfcal.scene import (
    demo_fisheye_camera,
    demo_parking_aisle_map,
    demo_parking_aisle_polylines,
    synthesize_pixel_detections,
)
from nearfield360.selfcal.synthetic import DEFAULT_CAMERA_ORIGIN, synthesize_observations
from nearfield360.selfcal.viz import render_selfcal_dashboard

__all__ = [
    "DEFAULT_CAMERA_ORIGIN",
    "TRUSTED_STATUSES",
    "AssociationRound",
    "CalibrationEstimate",
    "CameraSelfCalSnapshot",
    "CompensationDecision",
    "CompensationRecord",
    "DriftDiscountPolicy",
    "DriftMonitor",
    "DriftReport",
    "DriftStatus",
    "ExtrinsicCompensationManager",
    "ExtrinsicSelfCalibrator",
    "GroundObservation",
    "ImageCalibrationResult",
    "ImageLandmarkCalibrator",
    "MaskExtractionResult",
    "NearestResult",
    "PipelineSelfCalReport",
    "PolylineMap",
    "RotationDelta",
    "SurroundSelfCalStage",
    "apply_drift_discount",
    "apply_rotation_delta",
    "associate_pixel_detections",
    "demo_fisheye_camera",
    "demo_parking_aisle_map",
    "demo_parking_aisle_polylines",
    "extract_landmark_pixels",
    "render_selfcal_dashboard",
    "render_synthetic_semantic_mask",
    "rotation_matrix",
    "synthesize_observations",
    "synthesize_pixel_detections",
]
