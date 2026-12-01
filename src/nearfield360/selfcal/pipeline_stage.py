"""Surround-view pipeline stage for online self-calibration and drift-aware evidence gating."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from nearfield360.data.woodscape import CameraId
from nearfield360.selfcal.compensation import CompensationDecision, CompensationRecord
from nearfield360.selfcal.models import DriftStatus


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


class PipelineSelfCalReport(BaseModel):
    """Aggregate self-calibration telemetry emitted by ``nearfield360 pipeline run --selfcal``."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    status: str = "COMPLETED"
    frames_processed: int = Field(..., ge=0)
    cameras: dict[str, CameraSelfCalSnapshot]
    evidence_weights: dict[str, float]
    compensated_cameras: list[str]
    quarantined_cameras: list[str]
    history_deg: dict[str, list[float]]
    compensation_records: list[CompensationRecord]
