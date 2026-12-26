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
from nearfield360.selfcal.crossview import (
    ADJACENT_CAMERA_PAIRS,
    CrossViewConsistencyReport,
    CrossViewPairResult,
    check_crossview_consistency,
    demo_four_camera_rig,
    identify_inconsistent_cameras,
    synthesize_crossview_correspondences,
)
from nearfield360.selfcal.estimator import ExtrinsicSelfCalibrator
from nearfield360.selfcal.icp import (
    AssociationRound,
    ImageCalibrationResult,
    ImageLandmarkCalibrator,
)
from nearfield360.selfcal.ledger import (
    GENESIS_HASH,
    LEDGER_SCHEMA_VERSION,
    CalibrationAuditLedger,
    CalibrationLedgerEntry,
    LedgerEventType,
    LedgerVerificationResult,
    verify_ledger_entries,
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
from nearfield360.selfcal.persistence import (
    OVERRIDE_SCHEMA_VERSION,
    OverrideKeyring,
    SignedCalibrationOverride,
    apply_signed_override_to_rig,
    is_override_expired,
    load_signed_override,
    rotate_signed_override,
    save_signed_override,
    sign_calibration_override,
    verify_calibration_override,
)
from nearfield360.selfcal.pipeline_stage import (
    CameraSelfCalSnapshot,
    CrossViewRollbackResult,
    DriftDiscountPolicy,
    PipelineSelfCalReport,
    SurroundSelfCalStage,
    apply_drift_discount,
)
from nearfield360.selfcal.revocation import (
    REVOCATION_SCHEMA_VERSION,
    RevocationEntry,
    RevocationTargetType,
    SignedRevocationList,
    append_revocation_entry,
    is_override_revoked,
    load_revocation_list,
    save_revocation_list,
    sign_revocation_list,
    verify_revocation_list,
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
    "ADJACENT_CAMERA_PAIRS",
    "DEFAULT_CAMERA_ORIGIN",
    "GENESIS_HASH",
    "LEDGER_SCHEMA_VERSION",
    "OVERRIDE_SCHEMA_VERSION",
    "REVOCATION_SCHEMA_VERSION",
    "TRUSTED_STATUSES",
    "AssociationRound",
    "CalibrationAuditLedger",
    "CalibrationEstimate",
    "CalibrationLedgerEntry",
    "CameraSelfCalSnapshot",
    "CompensationDecision",
    "CompensationRecord",
    "CrossViewConsistencyReport",
    "CrossViewPairResult",
    "CrossViewRollbackResult",
    "DriftDiscountPolicy",
    "DriftMonitor",
    "DriftReport",
    "DriftStatus",
    "ExtrinsicCompensationManager",
    "ExtrinsicSelfCalibrator",
    "GroundObservation",
    "ImageCalibrationResult",
    "ImageLandmarkCalibrator",
    "LedgerEventType",
    "LedgerVerificationResult",
    "MaskExtractionResult",
    "NearestResult",
    "OverrideKeyring",
    "PipelineSelfCalReport",
    "PolylineMap",
    "RevocationEntry",
    "RevocationTargetType",
    "RotationDelta",
    "SignedCalibrationOverride",
    "SignedRevocationList",
    "SurroundSelfCalStage",
    "append_revocation_entry",
    "apply_drift_discount",
    "apply_rotation_delta",
    "apply_signed_override_to_rig",
    "associate_pixel_detections",
    "check_crossview_consistency",
    "demo_fisheye_camera",
    "demo_four_camera_rig",
    "demo_parking_aisle_map",
    "demo_parking_aisle_polylines",
    "extract_landmark_pixels",
    "identify_inconsistent_cameras",
    "is_override_expired",
    "is_override_revoked",
    "load_revocation_list",
    "load_signed_override",
    "render_selfcal_dashboard",
    "render_synthetic_semantic_mask",
    "rotate_signed_override",
    "rotation_matrix",
    "save_revocation_list",
    "save_signed_override",
    "sign_calibration_override",
    "sign_revocation_list",
    "synthesize_crossview_correspondences",
    "synthesize_observations",
    "synthesize_pixel_detections",
    "verify_calibration_override",
    "verify_ledger_entries",
    "verify_revocation_list",
]
