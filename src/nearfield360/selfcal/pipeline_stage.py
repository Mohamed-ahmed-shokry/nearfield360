"""Surround-view pipeline stage for online self-calibration and drift-aware evidence gating."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, ConfigDict, Field

from nearfield360.config import SelfCalConfig
from nearfield360.data.woodscape import CameraId
from nearfield360.geometry.camera import CalibratedCamera
from nearfield360.geometry.rig import SurroundRig
from nearfield360.occupancy.evidence import OccupancyEvidence
from nearfield360.selfcal.association import PolylineMap
from nearfield360.selfcal.compensation import (
    CompensationDecision,
    CompensationRecord,
    ExtrinsicCompensationManager,
)
from nearfield360.selfcal.crossview import (
    ADJACENT_CAMERA_PAIRS,
    CrossViewConsistencyReport,
    check_crossview_consistency,
    identify_inconsistent_cameras,
    synthesize_crossview_correspondences,
)
from nearfield360.selfcal.icp import ImageLandmarkCalibrator
from nearfield360.selfcal.mask_extractor import extract_landmark_pixels
from nearfield360.selfcal.models import CalibrationEstimate, DriftStatus, RotationDelta
from nearfield360.selfcal.monitor import DriftMonitor
from nearfield360.selfcal.persistence import (
    OverrideKeyring,
    SignedCalibrationOverride,
    sign_calibration_override,
)
from nearfield360.selfcal.viz import render_selfcal_dashboard


class DriftDiscountPolicy(BaseModel):
    """Maps a camera's drift status (and compensation state) to a Bayesian evidence weight."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    nominal_weight: float = Field(default=1.0, ge=0.0, le=1.0, allow_inf_nan=False)
    warning_weight: float = Field(default=0.75, ge=0.0, le=1.0, allow_inf_nan=False)
    recalibrate_weight: float = Field(default=0.25, ge=0.0, le=1.0, allow_inf_nan=False)
    fault_weight: float = Field(default=0.0, ge=0.0, le=1.0, allow_inf_nan=False)
    unobservable_weight: float = Field(default=0.5, ge=0.0, le=1.0, allow_inf_nan=False)
    compensated_weight: float = Field(default=1.0, ge=0.0, le=1.0, allow_inf_nan=False)

    def weight_for(self, status: DriftStatus, *, compensated: bool = False) -> float:
        """Return the Bayesian evidence weight in ``[0, 1]`` for a camera."""
        if status is DriftStatus.FAULT:
            return self.fault_weight
        if compensated and status in {
            DriftStatus.NOMINAL,
            DriftStatus.WARNING,
            DriftStatus.RECALIBRATE,
        }:
            return self.compensated_weight
        mapping = {
            DriftStatus.NOMINAL: self.nominal_weight,
            DriftStatus.WARNING: self.warning_weight,
            DriftStatus.RECALIBRATE: self.recalibrate_weight,
            DriftStatus.FAULT: self.fault_weight,
            DriftStatus.UNOBSERVABLE: self.unobservable_weight,
        }
        return mapping[status]


def apply_drift_discount(evidence: OccupancyEvidence, weight: float) -> OccupancyEvidence:
    """Scale Bayesian occupancy evidence by a camera's drift discount weight in ``[0, 1]``."""
    if not math.isfinite(weight) or not 0.0 <= weight <= 1.0:
        raise ValueError(f"drift discount weight must be in [0.0, 1.0], got {weight}")
    return evidence.scale(weight)


class CameraSelfCalSnapshot(BaseModel):
    """Latest per-camera self-calibration state captured by the surround pipeline stage."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    camera_id: CameraId
    status: DriftStatus
    smoothed_drift_deg: float = Field(..., ge=0.0, allow_inf_nan=False)
    evidence_weight: float = Field(..., ge=0.0, le=1.0, allow_inf_nan=False)
    compensated: bool
    last_decision: CompensationDecision
    extracted_pixels: int = Field(..., ge=0)
    icp_converged: bool


class CrossViewRollbackResult(BaseModel):
    """Audit record of a cross-view-guided automatic factory rollback check."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    triggered: bool
    suspect_cameras: list[str]
    rolled_back_cameras: list[str]
    before_report: CrossViewConsistencyReport
    after_report: CrossViewConsistencyReport
    restored_consistency: bool


class PipelineSelfCalReport(BaseModel):
    """Aggregate self-calibration telemetry emitted by ``nearfield360 pipeline run --selfcal``."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    status: str = "COMPLETED"
    frames_processed: int = Field(..., ge=0)
    cameras: dict[str, CameraSelfCalSnapshot]
    evidence_weights: dict[str, float]
    compensated_cameras: list[str]
    quarantined_cameras: list[str]
    closed_loop_feedback: bool = False
    compensated_camera_frames: int = Field(default=0, ge=0)
    quarantined_camera_frames: int = Field(default=0, ge=0)
    override_loaded: bool = False
    override_vehicle_id: str | None = None
    override_key_id: str | None = None
    override_expires_utc: str | None = None
    override_applied_cameras: list[str] = Field(default_factory=list)
    override_saved_path: str | None = None
    crossview_report: CrossViewConsistencyReport | None = None
    crossview_rollback: CrossViewRollbackResult | None = None
    revocation_checked: bool = False
    ledger_entries_appended: int = Field(default=0, ge=0)
    ledger_tip_hash: str | None = None
    ledger_checkpoint_verified: bool = False
    ledger_checkpoint_saved: bool = False
    history_deg: dict[str, list[float]]
    compensation_records: list[CompensationRecord]


class SurroundSelfCalStage:
    """Multi-camera online self-calibration stage for live surround perception pipelines.

    On each frame, extracts WoodScape landmark pixels from every camera's semantic
    mask, runs point-to-line ICP against the HD polyline map, updates the per-camera
    ``DriftMonitor``, evaluates atomic compensation via ``ExtrinsicCompensationManager``,
    and computes drift-aware Bayesian occupancy evidence weights.
    """

    def __init__(
        self,
        polyline_map: PolylineMap,
        config: SelfCalConfig | None = None,
        *,
        discount_policy: DriftDiscountPolicy | None = None,
        ground_z: float = 0.0,
        initial_override: SignedCalibrationOverride | None = None,
    ) -> None:
        self.polyline_map = polyline_map
        self.config = config or SelfCalConfig()
        self.discount_policy = discount_policy or DriftDiscountPolicy()
        self.ground_z = ground_z
        self._initial_override = initial_override
        self._calibrator = ImageLandmarkCalibrator(self.config, ground_z=ground_z)
        self._monitor = DriftMonitor(self.config)
        self._factory_rig: SurroundRig | None = None
        self._manager: ExtrinsicCompensationManager | None = None
        self._override_applied_cameras: list[str] = []
        self._frames_processed = 0
        self._compensated_camera_frames = 0
        self._quarantined_camera_frames = 0
        self._latest_estimates: dict[CameraId, CalibrationEstimate] = {}
        self._latest_snapshots: dict[CameraId, CameraSelfCalSnapshot] = {}
        self._last_crossview_report: CrossViewConsistencyReport | None = None
        self._last_rollback_result: CrossViewRollbackResult | None = None

    @property
    def active_rig(self) -> SurroundRig | None:
        """Return the currently active (compensated) SurroundRig, or None before frame 1."""
        return None if self._manager is None else self._manager.active_rig

    def active_camera(self, camera_id: CameraId) -> CalibratedCamera | None:
        """Return the currently active (compensated) CalibratedCamera, or None if unseen."""
        if self._manager is None:
            return None
        try:
            return self._manager.active_camera(camera_id)
        except KeyError:
            return None

    def process_frame(
        self,
        rig: SurroundRig,
        masks: Mapping[CameraId, npt.NDArray[np.uint8]],
    ) -> dict[CameraId, float]:
        """Process one synchronized surround frame and return per-camera evidence weights."""
        if self._manager is None:
            self._factory_rig = rig
            self._manager = ExtrinsicCompensationManager(rig, self.config)
            if self._initial_override is not None:
                parsed: dict[CameraId, RotationDelta] = {
                    CameraId(cam_key): delta
                    for cam_key, delta in self._initial_override.deltas.items()
                }
                preloaded = self._manager.preload_deltas(
                    parsed,
                    reason=(
                        f"preloaded signed override for vehicle {self._initial_override.vehicle_id}"
                    ),
                )
                self._override_applied_cameras = sorted(rec.camera_id.value for rec in preloaded)

        weights: dict[CameraId, float] = {}
        for factory_cam in rig:
            cid = factory_cam.name
            mask = masks.get(cid)
            if mask is None:
                continue
            extracted = extract_landmark_pixels(
                mask,
                class_ids=self.config.landmark_class_ids,
                max_pixels=self.config.max_extracted_pixels,
            )
            icp_result = self._calibrator.calibrate(
                factory_cam, extracted.pixels, self.polyline_map
            )
            report = self._monitor.update(icp_result.estimate)
            record = self._manager.evaluate_and_apply(report)
            compensated = self._manager.applied_delta(cid) != RotationDelta()
            weight = self.discount_policy.weight_for(report.status, compensated=compensated)
            if compensated:
                self._compensated_camera_frames += 1
            if report.status is DriftStatus.FAULT:
                self._quarantined_camera_frames += 1

            self._latest_estimates[cid] = icp_result.estimate
            self._latest_snapshots[cid] = CameraSelfCalSnapshot(
                camera_id=cid,
                status=report.status,
                smoothed_drift_deg=report.magnitude_deg,
                evidence_weight=weight,
                compensated=compensated,
                last_decision=record.decision,
                extracted_pixels=extracted.extracted_count,
                icp_converged=icp_result.converged,
            )
            weights[cid] = weight

        self._frames_processed += 1
        return weights

    def evidence_weight(self, camera_id: CameraId) -> float:
        """Return the latest evidence weight for ``camera_id`` (defaults to nominal 1.0)."""
        snapshot = self._latest_snapshots.get(camera_id)
        return self.discount_policy.nominal_weight if snapshot is None else snapshot.evidence_weight

    def export_signed_override(
        self,
        *,
        secret_key: str | None = None,
        keyring: OverrideKeyring | None = None,
        key_id: str | None = None,
        vehicle_id: str | None = None,
        created_utc: str | None = None,
        expires_utc: str | None = None,
        ttl_hours: float | None = None,
    ) -> SignedCalibrationOverride:
        """Sign currently active non-zero per-camera compensation deltas with HMAC-SHA256."""
        deltas: dict[CameraId, RotationDelta] = {}
        if self._manager is not None:
            deltas = {
                cid: delta
                for cid, delta in self._manager.applied_deltas().items()
                if delta != RotationDelta()
            }
        return sign_calibration_override(
            deltas,
            vehicle_id=vehicle_id or self.config.default_vehicle_id,
            secret_key=secret_key,
            keyring=keyring,
            key_id=key_id,
            created_utc=created_utc,
            expires_utc=expires_utc,
            ttl_hours=ttl_hours,
        )

    def audit_crossview(
        self,
        pair_correspondences: Mapping[
            tuple[CameraId, CameraId],
            Sequence[tuple[tuple[float, float], tuple[float, float]]],
        ]
        | None = None,
        *,
        threshold_m: float | None = None,
    ) -> CrossViewConsistencyReport:
        """Audit ground-plane consistency across overlapping cameras on the active rig.

        When ``pair_correspondences`` is omitted, synthesizes diagonal overlap
        correspondences on the factory rig perturbed by each camera's latest
        estimated drift so uncompensated drift is surfaced while applied
        compensation restores cross-view consistency.
        """
        if self._manager is None or self._factory_rig is None:
            raise RuntimeError("audit_crossview requires at least one processed surround frame")
        rig = self._manager.active_rig
        if pair_correspondences is None:
            present = {cam.name for cam in rig}
            estimated_deltas = {
                cid: est.delta
                for cid, est in self._latest_estimates.items()
                if est.converged and est.observable
            }
            if all(cid in present for pair in ADJACENT_CAMERA_PAIRS for cid in pair):
                corrs: Mapping[
                    tuple[CameraId, CameraId],
                    Sequence[tuple[tuple[float, float], tuple[float, float]]],
                ] = synthesize_crossview_correspondences(
                    self._factory_rig,
                    drifted_deltas=estimated_deltas,
                    pixel_noise_px=0.0,
                    ground_z=self.ground_z,
                    seed=0,
                )
            else:
                corrs = {}
        else:
            corrs = pair_correspondences

        report = check_crossview_consistency(
            rig,
            corrs,
            threshold_m=self.config.crossview_threshold_m if threshold_m is None else threshold_m,
            ground_z=self.ground_z,
        )
        self._last_crossview_report = report
        return report

    def guard_crossview_or_rollback(
        self,
        pair_correspondences: Mapping[
            tuple[CameraId, CameraId],
            Sequence[tuple[tuple[float, float], tuple[float, float]]],
        ]
        | None = None,
        *,
        threshold_m: float | None = None,
    ) -> CrossViewRollbackResult:
        """Audit cross-view consistency and roll back suspect compensated cameras on failure."""
        before_report = self.audit_crossview(pair_correspondences, threshold_m=threshold_m)
        if before_report.overall_consistent or not self.config.crossview_rollback_enabled:
            result = CrossViewRollbackResult(
                triggered=False,
                suspect_cameras=[],
                rolled_back_cameras=[],
                before_report=before_report,
                after_report=before_report,
                restored_consistency=before_report.overall_consistent,
            )
            self._last_rollback_result = result
            return result

        if self._manager is None:  # pragma: no cover - guarded by audit_crossview
            raise RuntimeError("guard_crossview_or_rollback requires a processed frame")
        suspects = identify_inconsistent_cameras(before_report)
        targets = [cid for cid in suspects if self._manager.applied_delta(cid) != RotationDelta()]
        if not targets:
            failed_cams = sorted(
                {
                    cid
                    for pair in before_report.pairs
                    if not pair.consistent
                    for cid in (pair.camera_a, pair.camera_b)
                },
                key=lambda c: c.value,
            )
            targets = [
                cid for cid in failed_cams if self._manager.applied_delta(cid) != RotationDelta()
            ]

        reason = (
            f"cross-view consistency rollback (worst_rms={before_report.worst_rms_m:.3f}m"
            f" > {before_report.threshold_m:.3f}m)"
        )
        for cid in targets:
            self._manager.rollback(cid, reason=reason)
            snap = self._latest_snapshots.get(cid)
            if snap is not None:
                self._latest_snapshots[cid] = snap.model_copy(
                    update={
                        "compensated": False,
                        "last_decision": CompensationDecision.ROLLED_BACK,
                        "evidence_weight": self.discount_policy.weight_for(
                            snap.status, compensated=False
                        ),
                    }
                )

        after_report = (
            self.audit_crossview(pair_correspondences, threshold_m=threshold_m)
            if targets
            else before_report
        )
        result = CrossViewRollbackResult(
            triggered=bool(targets),
            suspect_cameras=[cid.value for cid in suspects],
            rolled_back_cameras=[cid.value for cid in targets],
            before_report=before_report,
            after_report=after_report,
            restored_consistency=after_report.overall_consistent,
        )
        self._last_rollback_result = result
        return result

    def summary(
        self,
        *,
        closed_loop_feedback: bool = False,
        override_saved_path: str | None = None,
        revocation_checked: bool = False,
        ledger_entries_appended: int = 0,
        ledger_tip_hash: str | None = None,
        ledger_checkpoint_verified: bool = False,
        ledger_checkpoint_saved: bool = False,
    ) -> PipelineSelfCalReport:
        """Build a JSON-serializable summary of all monitored cameras and compensation events."""
        cameras = {cid.value: snap for cid, snap in self._latest_snapshots.items()}
        evidence_weights = {
            cid.value: snap.evidence_weight for cid, snap in self._latest_snapshots.items()
        }
        compensated = sorted(
            cid.value for cid, snap in self._latest_snapshots.items() if snap.compensated
        )
        quarantined = sorted(
            cid.value
            for cid, snap in self._latest_snapshots.items()
            if snap.status is DriftStatus.FAULT
        )
        history = {cid.value: self._monitor.history_deg(cid) for cid in self._latest_snapshots}
        records = list(self._manager.history) if self._manager is not None else []
        return PipelineSelfCalReport(
            frames_processed=self._frames_processed,
            cameras=cameras,
            evidence_weights=evidence_weights,
            compensated_cameras=compensated,
            quarantined_cameras=quarantined,
            closed_loop_feedback=closed_loop_feedback,
            compensated_camera_frames=self._compensated_camera_frames,
            quarantined_camera_frames=self._quarantined_camera_frames,
            override_loaded=self._initial_override is not None,
            override_vehicle_id=(
                None if self._initial_override is None else self._initial_override.vehicle_id
            ),
            override_key_id=(
                None if self._initial_override is None else self._initial_override.key_id
            ),
            override_expires_utc=(
                None if self._initial_override is None else self._initial_override.expires_utc
            ),
            override_applied_cameras=list(self._override_applied_cameras),
            override_saved_path=override_saved_path,
            crossview_report=self._last_crossview_report,
            crossview_rollback=self._last_rollback_result,
            revocation_checked=revocation_checked,
            ledger_entries_appended=ledger_entries_appended,
            ledger_tip_hash=ledger_tip_hash,
            ledger_checkpoint_verified=ledger_checkpoint_verified,
            ledger_checkpoint_saved=ledger_checkpoint_saved,
            history_deg=history,
            compensation_records=records,
        )

    def render_dashboard(self, output_path: Path | str) -> npt.NDArray[np.uint8]:
        """Render the 1280x720 self-calibration HUD dashboard for the current stage state."""
        return render_selfcal_dashboard(
            list(self._latest_estimates.values()),
            self._monitor.reports(),
            {cid: self._monitor.history_deg(cid) for cid in self._latest_estimates},
            self.config,
            output_path=output_path,
        )
